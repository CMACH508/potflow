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
from models_con.gmm_encoder import GMMEncoder
from potflow.modules.protein.constants import AA, BBHeavyAtom, max_num_heavyatoms
from potflow.modules.common.geometry import construct_3d_basis
from potflow.utils.data import mask_select_data, find_longest_true_segment, PaddingCollate
from potflow.utils.misc import seed_all
from potflow.utils.train import sum_weighted_losses, js_divergence, get_mdn_probability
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

class GMM(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self._model_cfg = cfg.encoder
        self.node_embedder = NodeEmbedder(cfg.encoder.node_embed_size,max_num_heavyatoms)
        self.edge_embedder = EdgeEmbedder(cfg.encoder.edge_embed_size,max_num_heavyatoms)
        self.gmm_encoder = GMMEncoder(cfg.encoder.ipa)

    def encode(self, batch):
        rotmats_1 =  construct_3d_basis(batch['pos_heavyatom'][:, :, BBHeavyAtom.CA],batch['pos_heavyatom'][:, :, BBHeavyAtom.C],batch['pos_heavyatom'][:, :, BBHeavyAtom.N] )
        trans_1 = batch['pos_heavyatom'][:, :, BBHeavyAtom.CA]
        seqs_1 = batch['aa']
        angles_1 = batch['torsion_angle']

        structure_mask = sequence_mask = batch['res_mask'] 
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
        # mask = (ss_seg[1]==2).bool()
        # c = torch.mean(gt_pos[1][mask],dim=-2, keepdim=True)
        # d = torch.mean(pos[1][mask],dim=-2, keepdim=True)
        # e = pos[1] - d + c
        
        ss_seg_center = scatter_mean(gt_pos, ss_seg[...,None], dim=1) # (B,K,3) k=0 protein+padding center; k>1 pep ss center
        pos_seg_center = scatter_mean(pos, ss_seg[...,None], dim=1) # (B,K,3) k=0 protein+padding center; k>1 pep ss center
        
        ss_seg_center_ = torch.gather(ss_seg_center, 1, ss_seg[...,None].repeat_interleave(3, dim=-1))  
        pos_seg_center_ = torch.gather(pos_seg_center, 1, ss_seg[...,None].repeat_interleave(3, dim=-1))  
        
        pos = pos - pos_seg_center_ + ss_seg_center_
        pos = pos * gen_mask[...,None]
        return pos, ss_seg_center_
    
    def seq_to_simplex(self,seqs):
        return clampped_one_hot(seqs, self.K).float() * self.k * 2 - self.k # (B,L,K)
    
    def forward(self, batch):

        res_mask = batch['res_mask'].long()

        #encode
        rotmats, trans, angles, seqs, node_embed, edge_embed = self.encode(batch) # no generate mask

        k_logit, pi_logit, mu  = self.gmm_encoder(rotmats, trans, angles, seqs, node_embed, edge_embed, res_mask)
        
        k_loss = F.cross_entropy(k_logit, batch['gmm_k'])
        pi_normalized = torch.where(batch['gmm_mask'], pi_logit, -1.e10)
        pi_prob = F.softmax(pi_normalized, dim=-1)
        
        pi_loss = js_divergence(batch['gmm_pi'], pi_prob)
        
        # mu_loss = get_mdn_probability(mu, pi_prob, batch['gmm_seg_center'])
        mask = torch.stack([torch.cat([
            torch.ones([l+1], dtype=torch.bool),
            torch.zeros([8-l], dtype=torch.bool)
        ], dim=0) for l in batch['gmm_k']],dim=0).to(res_mask.device)
        mu_loss = ((mu - batch['gmm_seg_center'])**2)[mask].sum()/mask.sum()
        # F.mse_loss(mu, batch['gmm_seg_center'])
        return {
            'k_loss': k_loss,
            'pi_loss': pi_loss.mean(),
            'mu_loss': mu_loss.mean()
        }
    
    @torch.no_grad()
    def sample(self, batch):
        (N, L) = batch['aa'].shape
        res_mask = batch['res_mask'].long()

        #encode
        rotmats, trans, angles, seqs, node_embed, edge_embed = self.encode(batch) # no generate mask

        k_logit, pi_logit, mu  = self.gmm_encoder(rotmats, trans, angles, seqs, node_embed, edge_embed, res_mask)
        
        k = torch.argmax(k_logit, dim=-1)
        mask = torch.cat([
            torch.ones([k[0]+1], dtype=torch.bool),
            torch.zeros([9-k[0]-1], dtype=torch.bool)
        ], dim=0).repeat(N,1).to(pi_logit.device)
        pi_normalized = torch.where(mask, pi_logit, -1.e10)
        pi_prob = F.softmax(pi_normalized, dim=-1)
        return k, pi_prob, mu
