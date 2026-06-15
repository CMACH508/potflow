import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import copy
import math
from tqdm.auto import tqdm
import functools
from torch.utils.data import DataLoader
import os
import argparse

import pandas as pd

from models_con.edge import EdgeEmbedder
from models_con.node import NodeEmbedder
from potflow.modules.common.layers import sample_from, clampped_one_hot
from models_con.foldx_encoder import FOLDXEncoder
from potflow.modules.protein.constants import AA, BBHeavyAtom, max_num_heavyatoms
from potflow.modules.common.geometry import construct_3d_basis
from potflow.utils.data import mask_select_data, find_longest_true_segment, PaddingCollate
from potflow.utils.misc import seed_all
from potflow.utils.train import sum_weighted_losses
from torch.nn.utils import clip_grad_norm_

from potflow.modules.so3.dist import centered_gaussian,uniform_so3
from potflow.modules.common.geometry import batch_align, align

from tqdm import tqdm

import wandb

from data import so3_utils
from data import all_atom

from models_con.pep_dataloader import PepDataset

from potflow.utils.misc import load_config
from potflow.utils.train import recursive_to
from easydict import EasyDict

from models_con.utils import process_dic
from models_con.torsion import get_torsion_angle, torsions_mask
import models_con.torus as torus

import gc
from torch_scatter import scatter_mean
from copy import deepcopy
from potflow.utils.data import PaddingCollate
collate_fn = PaddingCollate(eight=False)
from potflow.utils.train import recursive_to

resolution_to_num_atoms = {
    'backbone+CB': 5,
    'full': max_num_heavyatoms
}

class FOLDXFlow(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self._model_cfg = cfg.encoder
        self._interpolant_cfg = cfg.interpolant

        self.node_embedder = NodeEmbedder(cfg.encoder.node_embed_size,max_num_heavyatoms)
        self.edge_embedder = EdgeEmbedder(cfg.encoder.edge_embed_size,max_num_heavyatoms)
        self.ga_encoder = FOLDXEncoder(cfg.encoder.ipa)

        self.sample_structure = self._interpolant_cfg.sample_structure
        self.sample_sequence = self._interpolant_cfg.sample_sequence
        self.sample_trans_prior = self._interpolant_cfg.sample_trans_prior
        
        self.K = self._interpolant_cfg.seqs.num_classes
        self.k = self._interpolant_cfg.seqs.simplex_value
    
    def encode(self, batch):
        rotmats_1 =  construct_3d_basis(batch['pos_heavyatom'][:, :, BBHeavyAtom.CA],batch['pos_heavyatom'][:, :, BBHeavyAtom.C],batch['pos_heavyatom'][:, :, BBHeavyAtom.N] )
        trans_1 = batch['pos_heavyatom'][:, :, BBHeavyAtom.CA]
        seqs_1 = batch['aa']

        # ignore psi
        # batch['torsion_angle'] = batch['torsion_angle'][:,:,1:]
        # batch['torsion_angle_mask'] = batch['torsion_angle_mask'][:,:,1:]
        angles_1 = batch['torsion_angle']

        context_mask = torch.logical_and(batch['mask_heavyatom'][:, :, BBHeavyAtom.CA], ~batch['generate_mask'])
        structure_mask = context_mask if self.sample_structure else None
        sequence_mask = context_mask if self.sample_sequence else None
        node_embed = self.node_embedder(batch['aa'], batch['res_nb'], batch['chain_nb'], batch['pos_heavyatom'], 
                                        batch['mask_heavyatom'], structure_mask=structure_mask, sequence_mask=sequence_mask)
        edge_embed = self.edge_embedder(batch['aa'], batch['res_nb'], batch['chain_nb'], batch['pos_heavyatom'], 
                                        batch['mask_heavyatom'], structure_mask=structure_mask, sequence_mask=sequence_mask)
        
        return rotmats_1, trans_1, angles_1, seqs_1, node_embed, edge_embed
    
    def zero_center_part(self,pos,gen_mask,res_mask):
        """
        move pos by center of gen_mask
        pos: (B,N,3)
        gen_mask, res_mask: (B,N)
        """
        center = torch.sum(pos * gen_mask[...,None], dim=1) / (torch.sum(gen_mask,dim=-1,keepdim=True) + 1e-8) # (B,N,3)*(B,N,1)->(B,3)/(B,1)->(B,3)
        center = center.unsqueeze(1) # (B,1,3)
        # center = 0. it seems not center didnt influence the result, but its good for training stabilty
        pos = pos - center
        pos = pos * res_mask[...,None]
        return pos,center
    
    def prior_zero_center_part(self,pos,ss_seg,gt_pos,gen_mask):
        """
        move pos by center of gen_mask with prior distribution
        pos: (B,N,3)
        gen_mask, res_mask: (B,N)
        """
        ss_seg_center = scatter_mean(gt_pos, ss_seg[...,None], dim=1) # (B,K,3) k=0 protein+padding center; k>1 pep ss center
        pos_seg_center = scatter_mean(pos, ss_seg[...,None], dim=1) # (B,K,3) k=0 protein+padding center; k>1 pep ss center
        
        ss_seg_center_ = torch.gather(ss_seg_center, 1, ss_seg[...,None].repeat_interleave(3, dim=-1))  
        pos_seg_center_ = torch.gather(pos_seg_center, 1, ss_seg[...,None].repeat_interleave(3, dim=-1))  
        
        pos = pos - pos_seg_center_ + ss_seg_center_
        pos = pos * gen_mask[...,None]
        return pos, ss_seg_center_
    
    def seq_to_simplex(self,seqs):
        return clampped_one_hot(seqs, self.K).float() * self.k * 2 - self.k # (B,L,K)
    
    def forward(self, batch, t=None):

        num_batch, num_res = batch['aa'].shape
        gen_mask,res_mask,angle_mask = batch['generate_mask'].long(),batch['res_mask'].long(),batch['torsion_angle_mask'].long()

        #encode
        rotmats_1, trans_1, angles_1, seqs_1, node_embed, edge_embed = self.encode(batch) # no generate mask

        # prepare for denoise
        trans_1_c,_ = self.zero_center_part(trans_1,gen_mask,res_mask)
        trans_1_c = trans_1 # already centered when constructing dataset
        seqs_1_simplex = self.seq_to_simplex(seqs_1)
        seqs_1_prob = F.softmax(seqs_1_simplex,dim=-1)

        with torch.no_grad():
            if t is None:
                t = torch.rand((num_batch,1), device=batch['aa'].device) 
                # DEBUG:
                # t = torch.arange(0.0,1.1,0.33,device=batch['aa'].device)[:,None]
                t = t*(1-2 * self._interpolant_cfg.min_t) + self._interpolant_cfg.min_t # avoid 0
            if self.sample_structure:
                # corrupt trans
                # TODO: move randn sample to transform compose
                # BUG: check ot sample with zero center condition
                if 'trans_0' in batch:
                    trans_0_c = batch['trans_0']  # already centered in transform
                else:   
                    trans_0 = torch.randn((num_batch,num_res,3), device=batch['aa'].device) * self._interpolant_cfg.trans.sigma # scale with sigma?
                    
                    if self.sample_trans_prior:
                        trans_0_c,_ = self.prior_zero_center_part(trans_0,batch['ss_seg'],batch['pos_heavyatom'][:, :, BBHeavyAtom.CA],gen_mask)
                    else:
                        trans_0_c,_ = self.zero_center_part(trans_0,gen_mask,res_mask)
                
                # phi_shift = self.phi_t(batch['esm_embed'])
                trans_t = (1-t[...,None])*trans_0_c + t[...,None]*trans_1_c
                trans_t_c = torch.where(batch['generate_mask'][...,None],trans_t,trans_1_c)
                # corrupt rotmats
                rotmats_0 = uniform_so3(num_batch,num_res,device=batch['aa'].device)
                rotmats_t = so3_utils.geodesic_t(t[..., None], rotmats_1, rotmats_0)
                rotmats_t = torch.where(batch['generate_mask'][...,None,None],rotmats_t,rotmats_1)
                # corrup angles
                angles_0 = torus.tor_random_uniform(angles_1.shape, device=batch['aa'].device, dtype=angles_1.dtype) # (B,L,5)
                angles_t = torus.tor_geodesic_t(t[..., None], angles_1, angles_0)
                angles_t = torch.where(batch['generate_mask'][...,None],angles_t,angles_1)
            else:
                trans_t_c = trans_1_c.detach().clone()
                rotmats_t = rotmats_1.detach().clone()
                angles_t = angles_1.detach().clone()
            if self.sample_sequence:
                # corrupt seqs
                seqs_0_simplex = self.k * torch.randn_like(seqs_1_simplex) # (B,L,K)
                seqs_0_prob = F.softmax(seqs_0_simplex,dim=-1) # (B,L,K)
                seqs_t_simplex = ((1 - t[..., None]) * seqs_0_simplex) + (t[..., None] * seqs_1_simplex) # (B,L,K)
                seqs_t_simplex = torch.where(batch['generate_mask'][...,None],seqs_t_simplex,seqs_1_simplex)
                seqs_t_prob = F.softmax(seqs_t_simplex,dim=-1) # (B,L,K)
                seqs_t = sample_from(seqs_t_prob) # (B,L)
                seqs_t = torch.where(batch['generate_mask'],seqs_t,seqs_1)
            else:
                seqs_t = seqs_1.detach().clone()
                seqs_t_simplex = seqs_1_simplex.detach().clone()
                seqs_t_prob = seqs_1_prob.detach().clone()
        
        # denoise
        pred_aff  = self.ga_encoder(t, rotmats_t, trans_t_c, angles_t, seqs_t, node_embed, edge_embed, gen_mask, res_mask)
        pred_aff = pred_aff.squeeze().sum(dim=-1)/gen_mask.sum(dim=-1)
        norm_scale = 1 / (1 - torch.min(t.squeeze(), torch.tensor(self._interpolant_cfg.t_normalization_clip))) # yim etal.trick, 1/1-t

        # aff loss
        # foldx_loss = torch.mean(((pred_aff - batch['foldx']) * norm_scale)**2)  # (B,)
        foldx_loss = torch.mean((pred_aff - batch['foldx'])**2)  # (B,)

        return {"foldx_loss": foldx_loss}, {"aff_pred": pred_aff, "aff_gt": batch['foldx']}
    
    def sample_forward(self, batch, t, rotmats_t, trans_t_c, angles_t, seqs_t):
        gen_mask,res_mask,angle_mask = batch['generate_mask'].long(),batch['res_mask'].long(),batch['torsion_angle_mask'].long()

        #encode
        _, _, _, _, node_embed, edge_embed = self.encode(batch) # no generate mask

        # denoise
        pred_aff  = self.ga_encoder(t, rotmats_t, trans_t_c, angles_t, seqs_t, node_embed, edge_embed, gen_mask, res_mask)
        pred_aff = pred_aff.squeeze().sum(dim=-1)/gen_mask.sum(dim=-1)
        return pred_aff