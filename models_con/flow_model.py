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
from models_con.ga import GAEncoder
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

class Pro_Prior(nn.Module):
    def __init__(self,pro_context_embed_size):
        super().__init__()
        self.cond_gate_net = nn.Sequential(
                nn.Linear(pro_context_embed_size, 512),
                nn.ReLU(),
                nn.Linear(512, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Tanh()
            )
    
    def forward(self,batch):
        # BUG: check pro mask
        pro_mask = batch['res_mask'] & (~batch['generate_mask'])
        pro_mu = self.cond_gate_net(batch['esm_embed']) * batch['pos_heavyatom'][:, :, BBHeavyAtom.CA]
        pro_mu = (pro_mu*pro_mask.unsqueeze(-1)).sum(dim=-2) / pro_mask.sum(dim=-1,keepdim=True)
        # pro_mu = (pro_mu*pro_mask.unsqueeze(-1)).sum(dim=-2) / pro_mask.sum(dim=-1,keepdim=True).sqrt()
        return pro_mu.unsqueeze(1)

class FlowModel(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self._model_cfg = cfg.encoder
        self._interpolant_cfg = cfg.interpolant

        self.node_embedder = NodeEmbedder(cfg.encoder.node_embed_size,max_num_heavyatoms)
        self.edge_embedder = EdgeEmbedder(cfg.encoder.edge_embed_size,max_num_heavyatoms)
        self.ga_encoder = GAEncoder(cfg.encoder.ipa)

        self.sample_structure = self._interpolant_cfg.sample_structure
        self.sample_sequence = self._interpolant_cfg.sample_sequence
        self.sample_trans_prior = self._interpolant_cfg.sample_trans_prior
        self.pro_context_cond = self._interpolant_cfg.pro_context_cond
        
        if self.pro_context_cond:
            self.pro_prior_net = Pro_Prior(self._interpolant_cfg.pro_context_embed_size)
        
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

        # with torch.no_grad():
        if t is None:
            t = torch.rand((num_batch,1), device=batch['aa'].device) 
            # DEBUG:
            # t = torch.arange(0.0,1.1,0.33,device=batch['aa'].device)[:,None]
            t = t*(1-2 * self._interpolant_cfg.min_t) + self._interpolant_cfg.min_t # avoid 0
        if self.sample_structure:
            # corrupt trans
            if 'trans_0' in batch: # using ot or ss_seg
                trans_0_c = batch['trans_0']  # already centered in transform
            else:   
                trans_0 = torch.randn((num_batch,num_res,3), device=batch['aa'].device) * self._interpolant_cfg.trans.sigma # scale with sigma?
                trans_0_c,_ = self.zero_center_part(trans_0,gen_mask,res_mask)
            
            if self.pro_context_cond:
                pro_mu = self.pro_prior_net(batch)
            else:
                pro_mu = torch.zeros(num_batch, num_res, 3)
            # phi_shift = self.phi_t(batch['esm_embed'])
            trans_t = (1-t[...,None])*trans_0_c + t[...,None]*trans_1_c + pro_mu.to(batch['aa'].device)
            trans_t_c = torch.where(batch['generate_mask'][...,None],trans_t,trans_1_c)
            # corrupt rotmats
            if 'rotmats_0' in batch:
                rotmats_0 = batch['rotmats_0']
            else:
                rotmats_0 = uniform_so3(num_batch,num_res,device=batch['aa'].device)
            rotmats_t = so3_utils.geodesic_t(t[..., None], rotmats_1, rotmats_0)
            rotmats_t = torch.where(batch['generate_mask'][...,None,None],rotmats_t,rotmats_1)
            # corrup angles
            if 'angles_0' in batch:
                angles_0 = batch['angles_0']
            else:
                angles_0 = torus.tor_random_uniform(angles_1.shape, device=batch['aa'].device, dtype=angles_1.dtype) # (B,L,5)
            angles_t = torus.tor_geodesic_t(t[..., None], angles_1, angles_0)
            angles_t = torch.where(batch['generate_mask'][...,None],angles_t,angles_1)
        else:
            trans_t_c = trans_1_c.detach().clone()
            rotmats_t = rotmats_1.detach().clone()
            angles_t = angles_1.detach().clone()
        if self.sample_sequence:
            # corrupt seqs
            if 'seqs_0_simplex' in batch:
                seqs_0_simplex = batch['seqs_0_simplex']
            else:
                seqs_0_simplex = self.k * torch.randn_like(seqs_1_simplex) # (B,L,K)
            seqs_t_simplex = ((1 - t[..., None]) * seqs_0_simplex) + (t[..., None] * seqs_1_simplex) # (B,L,K)
            seqs_t_simplex = torch.where(batch['generate_mask'][...,None],seqs_t_simplex,seqs_1_simplex)
            seqs_t_prob = F.softmax(seqs_t_simplex,dim=-1) # (B,L,K)
            seqs_t = sample_from(seqs_t_prob) # (B,L)
            seqs_t = torch.where(batch['generate_mask'],seqs_t,seqs_1)
        else:
            seqs_t = seqs_1.detach().clone()
            seqs_t_simplex = seqs_1_simplex.detach().clone()
            seqs_t_prob = seqs_1_prob.detach().clone()
    
        # DEBUG:
        # NOTE: visualize corrupted data
        # from models_con.sample import visualize
        # visualize({
        #     'rotmats':rotmats_1.cpu(),
        #     'trans':trans_1_c.cpu(),
        #     'angles':angles_1.cpu(),
        #     'seqs':seqs_1.cpu(),
        #     'batch': batch,
        #     't': torch.tensor([1.0],),
        #     }, save_dir='./vis_res')
        # if torch.max(batch['ss_seg'])>1:
        #     try:
        #         visualize({
        #             'rotmats':rotmats_t.cpu(),
        #             'trans':trans_t_c.cpu(),
        #             'angles':angles_t.cpu(),
        #             'seqs':seqs_t.cpu(),
        #             'batch': batch,
        #             't': t.cpu(),
        #             }, save_dir='./vis_res')
        #     except:
        #         pass
        # denoise
        pred_rotmats_1, pred_trans_1, pred_angles_1, pred_seqs_1_prob  = self.ga_encoder(t, rotmats_t, trans_t_c, angles_t, seqs_t, node_embed, edge_embed, gen_mask, res_mask)
        pred_seqs_1 = sample_from(F.softmax(pred_seqs_1_prob,dim=-1))
        pred_seqs_1 = torch.where(batch['generate_mask'],pred_seqs_1,torch.clamp(seqs_1,0,19))
        pred_trans_1_c = pred_trans_1 # implicitly enforce zero center in gen_mask, in this way, we dont need to move receptor when sampling

        norm_scale = 1 / (1 - torch.min(t[...,None], torch.tensor(self._interpolant_cfg.t_normalization_clip))) # yim etal.trick, 1/1-t

        # trans vf loss
        trans_loss = torch.sum((pred_trans_1_c - trans_1_c)**2*gen_mask[...,None],dim=(-1,-2)) / (torch.sum(gen_mask,dim=-1) + 1e-8) # (B,)
        trans_loss = torch.mean(trans_loss)

        # rots vf loss
        gt_rot_vf = so3_utils.calc_rot_vf(rotmats_t, rotmats_1)
        pred_rot_vf = so3_utils.calc_rot_vf(rotmats_t, pred_rotmats_1)
        rot_loss = torch.sum(((gt_rot_vf - pred_rot_vf) * norm_scale)**2*gen_mask[...,None],dim=(-1,-2)) / (torch.sum(gen_mask,dim=-1) + 1e-8) # (B,)
        rot_loss = torch.mean(rot_loss)

        # bb aux loss
        gt_bb_atoms = all_atom.to_atom37(trans_1_c, rotmats_1)[:, :, :3] 
        pred_bb_atoms = all_atom.to_atom37(pred_trans_1_c, pred_rotmats_1)[:, :, :3]
        # gt_bb_atoms = all_atom.to_bb_atoms(trans_1_c, rotmats_1, angles_1[:,:,0]) # N,CA,C,O,CB
        # pred_bb_atoms = all_atom.to_bb_atoms(pred_trans_1_c, pred_rotmats_1, pred_angles_1[:,:,0])
        # print(gt_bb_atoms.shape)
        bb_atom_loss = torch.sum(
            (gt_bb_atoms - pred_bb_atoms) ** 2 * gen_mask[..., None, None],
            dim=(-1, -2, -3)
        ) / (torch.sum(gen_mask,dim=-1) + 1e-8) # (B,)
        bb_atom_loss = torch.mean(bb_atom_loss)
        # bb_atom_loss = torch.mean(torch.where(t[:,0]>=0.75,bb_atom_loss,torch.zeros_like(bb_atom_loss))) # penalty for near gt point

        # seqs vf loss
        seqs_loss = F.cross_entropy(pred_seqs_1_prob.view(-1,pred_seqs_1_prob.shape[-1]),torch.clamp(seqs_1,0,19).view(-1), reduction='none').view(pred_seqs_1_prob.shape[:-1]) # (N,L), not softmax
        seqs_loss = torch.sum(seqs_loss * gen_mask, dim=-1) / (torch.sum(gen_mask,dim=-1) + 1e-8)
        seqs_loss = torch.mean(seqs_loss)

        # we should not use angle mask, as you dont know aa type when generating
        # angle_mask_loss = torch.cat([angle_mask,angle_mask],dim=-1) # (B,L,10)
        # angle vf loss
        angle_mask_loss = torsions_mask.to(batch['aa'].device)
        angle_mask_loss = angle_mask_loss[pred_seqs_1.reshape(-1)].reshape(num_batch,num_res,-1) # (B,L,5)
        angle_mask_loss = torch.cat([angle_mask_loss,angle_mask_loss],dim=-1) # (B,L,10)
        angle_mask_loss = torch.logical_and(batch['generate_mask'][...,None].bool(),angle_mask_loss)
        gt_angle_vf = torus.tor_logmap(angles_t, angles_1)
        gt_angle_vf_vec = torch.cat([torch.sin(gt_angle_vf),torch.cos(gt_angle_vf)],dim=-1)
        pred_angle_vf = torus.tor_logmap(angles_t, pred_angles_1)
        pred_angle_vf_vec = torch.cat([torch.sin(pred_angle_vf),torch.cos(pred_angle_vf)],dim=-1)
        # angle_loss = torch.sum(((gt_angle_vf_vec - pred_angle_vf_vec) * norm_scale)**2*gen_mask[...,None],dim=(-1,-2)) / ((torch.sum(gen_mask,dim=-1)) + 1e-8) # (B,)
        angle_loss = torch.sum(((gt_angle_vf_vec - pred_angle_vf_vec) * norm_scale)**2*angle_mask_loss,dim=(-1,-2)) / (torch.sum(angle_mask_loss,dim=(-1,-2)) + 1e-8) # (B,)
        angle_loss = torch.mean(angle_loss)


        # angle aux loss
        angles_1_vec = torch.cat([torch.sin(angles_1),torch.cos(angles_1)],dim=-1)
        pred_angles_1_vec = torch.cat([torch.sin(pred_angles_1),torch.cos(pred_angles_1)],dim=-1)
        # torsion_loss = torch.sum((pred_angles_1_vec - angles_1_vec)**2*gen_mask[...,None],dim=(-1,-2)) / (torch.sum(gen_mask,dim=-1) + 1e-8) # (B,)
        torsion_loss = torch.sum((pred_angles_1_vec - angles_1_vec)**2*angle_mask_loss,dim=(-1,-2)) / (torch.sum(angle_mask_loss,dim=(-1,-2)) + 1e-8) # (B,)
        torsion_loss = torch.mean(torsion_loss)

        # pro prior loss
        pro_mu_loss = (pro_mu**2).mean()
        return {
            "trans_loss": trans_loss,
            'rot_loss': rot_loss,
            'bb_atom_loss': bb_atom_loss,
            'seqs_loss': seqs_loss,
            'angle_loss': angle_loss,
            'torsion_loss': torsion_loss,
            'pro_mu_loss': pro_mu_loss
        }
    
    @torch.no_grad()
    def sample(self, batch, num_steps = 100, sample_bb=True, sample_ang=True, sample_seq=True, trans_0_c_prior=None, foldx_classifier=None,t_mode='linear'):

        num_batch, num_res = batch['aa'].shape
        gen_mask,res_mask = batch['generate_mask'],batch['res_mask']
        K = self._interpolant_cfg.seqs.num_classes
        k = self._interpolant_cfg.seqs.simplex_value
        angle_mask_loss = torsions_mask.to(batch['aa'].device)

        #encode
        rotmats_1, trans_1, angles_1, seqs_1, node_embed, edge_embed = self.encode(batch)
        # trans_1_c,center = self.zero_center_part(trans_1,gen_mask,res_mask)
        trans_1_c = trans_1
        seqs_1_simplex = self.seq_to_simplex(seqs_1)
        seqs_1_prob = F.softmax(seqs_1_simplex,dim=-1)

        # # # only sample bb, angle and seq with noise
        # angles_1 = torch.where(batch['generate_mask'][...,None],angles_1,torus.tor_random_uniform(angles_1.shape, device=batch['aa'].device, dtype=angles_1.dtype))
        # seqs_1 = torch.where(batch['generate_mask'],seqs_1,torch.randint_like(seqs_1,0,20))
        # seqs_1_simplex = self.seq_to_simplex(seqs_1)
        # seqs_1_prob = F.softmax(seqs_1_simplex,dim=-1)

        #initial noise
        if sample_bb:
            if 'trans_0' in batch:
                trans_0_c = batch['trans_0']  # already centered in transform
            else:
                trans_0 = torch.randn((num_batch,num_res,3), device=batch['aa'].device)  
                trans_0_c,_ = self.zero_center_part(trans_0,gen_mask,res_mask)
                
            trans_0_c = torch.where(batch['generate_mask'][...,None],trans_0_c,trans_1_c)
            
            if 'rotmats_0' in batch:
                rotmats_0 = batch['rotmats_0']
            else:
                rotmats_0 = uniform_so3(num_batch,num_res,device=batch['aa'].device)
                
            rotmats_0 = torch.where(batch['generate_mask'][...,None,None],rotmats_0,rotmats_1)
        else:
            rotmats_0 = rotmats_1.detach().clone()
            trans_0_c = trans_1_c.detach().clone()
        if sample_ang:
            # angle noise
            if 'angles_0' in batch:
                angles_0 = batch['angles_0']
            else:
                angles_0 = torus.tor_random_uniform(angles_1.shape, device=batch['aa'].device, dtype=angles_1.dtype) # (B,L,5)
            angles_0 = torch.where(batch['generate_mask'][...,None],angles_0,angles_1)
        else:
            angles_0 = angles_1.detach().clone()
        if sample_seq:
            if 'seqs_0_simplex' in batch:
                seqs_0_simplex = batch['seqs_0_simplex']
            else:
                seqs_0_simplex = k * torch.randn((num_batch,num_res,K), device=batch['aa'].device)
                
            seqs_0_prob = F.softmax(seqs_0_simplex,dim=-1)
            seqs_0 = sample_from(seqs_0_prob)
            seqs_0 = torch.where(batch['generate_mask'],seqs_0,seqs_1)
            seqs_0_simplex = torch.where(batch['generate_mask'][...,None],seqs_0_simplex,seqs_1_simplex)
        else:
            seqs_0 = seqs_1.detach().clone()
            seqs_0_prob = seqs_1_prob.detach().clone()
            seqs_0_simplex = seqs_1_simplex.detach().clone()
        
        # Set-up time
        ts = torch.linspace(1.e-2, 1.0, num_steps)
        if t_mode == 'square':
            ts = ts**2
            print('*****************square t*****************')
        t_1 = ts[0]
        # prot_traj = [{'rotmats':rotmats_0,'trans':trans_0_c,'seqs':seqs_0,'seqs_simplex':seqs_0_simplex,'rotmats_1':rotmats_1,'trans_1':trans_1-center,'seqs_1':seqs_1}]
        clean_traj = []
        rotmats_t_1, trans_t_1_c, angles_t_1, seqs_t_1, seqs_t_1_simplex = rotmats_0.detach().clone(), trans_0_c.detach().clone(), angles_0.detach().clone(), seqs_0.detach().clone(), seqs_0_simplex.detach().clone()
        
        # denoise loop
        for idx,t_2 in enumerate(ts[1:]):
            t = torch.ones((num_batch, 1), device=batch['aa'].device) * t_1
            
            # if idx in [0, 50, 100, 150, 198]:
            #     from models_con.sample import visualize
            #     try:
            #         visualize({
            #             'rotmats':rotmats_t_1.cpu(),
            #             'trans':trans_t_1_c.cpu(),
            #             'angles':angles_t_1.cpu(),
            #             'seqs':seqs_t_1.cpu(),
            #             'batch': batch,
            #             't': t.cpu(),
            #             })
            #     except:
            #         pass
            # rots
            pred_rotmats_1, pred_trans_1, pred_angles_1, pred_seqs_1_prob = self.ga_encoder(t, rotmats_t_1, trans_t_1_c, angles_t_1, seqs_t_1, node_embed, edge_embed, batch['generate_mask'].long(), batch['res_mask'].long())
            pred_rotmats_1 = torch.where(batch['generate_mask'][...,None,None],pred_rotmats_1,rotmats_1)
            # trans, move center
            # pred_trans_1_c,center = self.zero_center_part(pred_trans_1,gen_mask,res_mask)
            pred_trans_1_c = torch.where(batch['generate_mask'][...,None],pred_trans_1,trans_1_c) # move receptor also
            # angles
            pred_angles_1 = torch.where(batch['generate_mask'][...,None],pred_angles_1,angles_1)
            # seqs
            pred_seqs_1 = sample_from(F.softmax(pred_seqs_1_prob,dim=-1))
            pred_seqs_1 = torch.where(batch['generate_mask'],pred_seqs_1,seqs_1)
            pred_seqs_1_simplex = self.seq_to_simplex(pred_seqs_1)
            # seq-angle
            torsion_mask = angle_mask_loss[pred_seqs_1.reshape(-1)].reshape(num_batch,num_res,-1) # (B,L,5)
            pred_angles_1 = torch.where(torsion_mask.bool(),pred_angles_1,torch.zeros_like(pred_angles_1))
            if not sample_bb:
                pred_trans_1_c = trans_1_c.detach().clone()
                # _,center = self.zero_center_part(trans_1,gen_mask,res_mask)
                pred_rotmats_1 = rotmats_1.detach().clone()
            if not sample_ang:
                pred_angles_1 = angles_1.detach().clone()
            if not sample_seq:
                pred_seqs_1 = seqs_1.detach().clone()
                pred_seqs_1_simplex = seqs_1_simplex.detach().clone()
            clean_traj.append({'rotmats':pred_rotmats_1.cpu(),'trans':pred_trans_1_c.cpu(),'angles':pred_angles_1.cpu(),'seqs':pred_seqs_1.cpu(),'seqs_simplex':pred_seqs_1_simplex.cpu(),
                                    'rotmats_1':rotmats_1.cpu(),'trans_1':trans_1_c.cpu(),'angles_1':angles_1.cpu(),'seqs_1':seqs_1.cpu(),
                                    'rotmats_t_1':rotmats_t_1.cpu(),'trans_t_1_c':trans_t_1_c.cpu(),'angles_t_1':angles_t_1.cpu(),'seqs_t_1':seqs_t_1.cpu(),'seqs_t_1_simplex':seqs_t_1_simplex.cpu()})
            # reverse step, also only for gen mask region
            d_t = (t_2-t_1) * torch.ones((num_batch, 1), device=batch['aa'].device)
            # Euler step
            trans_t_2 = trans_t_1_c + (pred_trans_1_c-trans_0_c)*d_t[...,None]
            # trans_t_2_c,center = self.zero_center_part(trans_t_2,gen_mask,res_mask)
            trans_t_2_c = torch.where(batch['generate_mask'][...,None],trans_t_2,trans_1_c) # move receptor also
            # rotmats_t_2 = so3_utils.geodesic_t(d_t[...,None] / (1-t[...,None]), pred_rotmats_1, rotmats_t_1)
            rotmats_t_2 = so3_utils.geodesic_t(d_t[...,None] * 10, pred_rotmats_1, rotmats_t_1)
            rotmats_t_2 = torch.where(batch['generate_mask'][...,None,None],rotmats_t_2,rotmats_1)
            # angles
            angles_t_2 = torus.tor_geodesic_t(d_t[...,None],pred_angles_1, angles_t_1)
            angles_t_2 = torch.where(batch['generate_mask'][...,None],angles_t_2,angles_1)
            # seqs
            seqs_t_2_simplex = seqs_t_1_simplex + (pred_seqs_1_simplex - seqs_0_simplex) * d_t[...,None]
            seqs_t_2 = sample_from(F.softmax(seqs_t_2_simplex,dim=-1))
            seqs_t_2 = torch.where(batch['generate_mask'],seqs_t_2,seqs_1)
            # seq-angle
            torsion_mask = angle_mask_loss[seqs_t_2.reshape(-1)].reshape(num_batch,num_res,-1) # (B,L,5)
            angles_t_2 = torch.where(torsion_mask.bool(),angles_t_2,torch.zeros_like(angles_t_2))
            
            if not sample_bb:
                trans_t_2_c = trans_1_c.detach().clone()
                rotmats_t_2 = rotmats_1.detach().clone()
            if not sample_ang:
                angles_t_2 = angles_1.detach().clone()
            if not sample_seq:
                seqs_t_2 = seqs_1.detach().clone()
                
            if foldx_classifier is not None:
                # with torch.autograd.detect_anomaly():
                with torch.enable_grad():
                    rotmats_t_2_ = rotmats_t_2.detach().clone().requires_grad_(True)
                    trans_t_2_c_ = trans_t_2_c.detach().clone().requires_grad_(True)
                    angles_t_2_ = angles_t_2.detach().clone().requires_grad_(True)
                    # seqs_t_1_ = seqs_t_1.detach().clone().float().requires_grad_(True)
                    pred_aff  = foldx_classifier.sample_forward(batch, t, rotmats_t_2_, trans_t_2_c_, angles_t_2_, seqs_t_2)
                    # NOTE: transform value to log probablity
                    # logp_aff = -pred_aff**2/2
                    logp_aff = pred_aff * (1-t)
                    
                    trans_t_2_c_grad = torch.autograd.grad(logp_aff, trans_t_2_c_,grad_outputs=torch.ones_like(logp_aff),retain_graph=True)[0]
                    rotmats_t_2_grad = torch.autograd.grad(logp_aff, rotmats_t_2_,grad_outputs=torch.ones_like(logp_aff),retain_graph=True)[0]
                    angles_t_2_grad = torch.autograd.grad(logp_aff, angles_t_2_,grad_outputs=torch.ones_like(logp_aff),retain_graph=True)[0]
                trans_t_2_c = trans_t_2_c + trans_t_2_c_grad * batch['generate_mask'][...,None]
                rotmats_t_2 = rotmats_t_2 + rotmats_t_2_grad * batch['generate_mask'][...,None,None]
                angles_t_2 = angles_t_2 + angles_t_2_grad * batch['generate_mask'][...,None]
                clean_traj[-1]['pred_aff'] = pred_aff.detach().clone().cpu()
            # from torchviz import make_dot
            # graph = make_dot(logp_aff, params=dict(foldx_classifier.named_parameters()))
            # graph.render("aff_graph_del")
            rotmats_t_1, trans_t_1_c, angles_t_1, seqs_t_1, seqs_t_1_simplex = rotmats_t_2, trans_t_2_c, angles_t_2, seqs_t_2, seqs_t_2_simplex
            t_1 = t_2

        # final step
        t_1 = ts[-1]
        t = torch.ones((num_batch, 1), device=batch['aa'].device) * t_1
        pred_rotmats_1, pred_trans_1, pred_angles_1, pred_seqs_1_prob = self.ga_encoder(t, rotmats_t_1, trans_t_1_c, angles_t_1, seqs_t_1, node_embed, edge_embed, batch['generate_mask'].long(), batch['res_mask'].long())
        pred_rotmats_1 = torch.where(batch['generate_mask'][...,None,None],pred_rotmats_1,rotmats_1)
        # move center
        # pred_trans_1_c,center = self.zero_center_part(pred_trans_1,gen_mask,res_mask)
        pred_trans_1_c = torch.where(batch['generate_mask'][...,None],pred_trans_1,trans_1_c) # move receptor also
        # angles
        pred_angles_1 = torch.where(batch['generate_mask'][...,None],pred_angles_1,angles_1)
        # seqs
        pred_seqs_1 = sample_from(F.softmax(pred_seqs_1_prob,dim=-1))
        pred_seqs_1 = torch.where(batch['generate_mask'],pred_seqs_1,seqs_1)
        pred_seqs_1_simplex = self.seq_to_simplex(pred_seqs_1)
        # seq-angle
        torsion_mask = angle_mask_loss[pred_seqs_1.reshape(-1)].reshape(num_batch,num_res,-1) # (B,L,5)
        pred_angles_1 = torch.where(torsion_mask.bool(),pred_angles_1,torch.zeros_like(pred_angles_1))
        if not sample_bb:
            pred_trans_1_c = trans_1_c.detach().clone()
            # _,center = self.zero_center_part(trans_1,gen_mask,res_mask)
            pred_rotmats_1 = rotmats_1.detach().clone()
        if not sample_ang:
            pred_angles_1 = angles_1.detach().clone()
        if not sample_seq:
            pred_seqs_1 = seqs_1.detach().clone()
            pred_seqs_1_simplex = seqs_1_simplex.detach().clone()
        clean_traj.append({'rotmats':pred_rotmats_1.cpu(),'trans':pred_trans_1_c.cpu(),'angles':pred_angles_1.cpu(),'seqs':pred_seqs_1.cpu(),'seqs_simplex':pred_seqs_1_simplex.cpu(),
            'rotmats_1':rotmats_1.cpu(),'trans_1':trans_1_c.cpu(),'angles_1':angles_1.cpu(),'seqs_1':seqs_1.cpu(),
            'rotmats_t_1':rotmats_t_1.cpu(),'trans_t_1_c':trans_t_1_c.cpu(),'angles_t_1':angles_t_1.cpu(),'seqs_t_1':seqs_t_1.cpu(),'seqs_t_1_simplex':seqs_t_1_simplex.cpu(),
            'rotmats_0':rotmats_0.detach().clone(), 'trans_0_c':trans_0_c.detach().clone(), 'angles_0':angles_0.detach().clone(), 'seqs_0':seqs_0.detach().clone(), 'seqs_0_simplex':seqs_0_simplex.detach().clone()})
        if foldx_classifier is not None:
            clean_traj[-1]['pred_aff'] = pred_aff.detach().clone().cpu() # use pred_aff last step

        # from models_con.sample import visualize
        # try:
        #     visualize({
        #         'rotmats':pred_rotmats_1.cpu(),
        #         'trans':pred_trans_1_c.cpu(),
        #         'angles':pred_angles_1.cpu(),
        #         'seqs':pred_seqs_1.cpu(),
        #         'batch': batch,
        #         't': t.cpu(),
        #         })
        # except:
        #     pass
        
        return clean_traj

    @torch.no_grad()
    def sample_t(self, batch, num_steps = 100, sample_bb=True, sample_ang=True, sample_seq=True, trans_0_c_prior=None, foldx_classifier=None,t_mode='linear', t=None):

        num_batch, num_res = batch['aa'].shape
        gen_mask,res_mask = batch['generate_mask'],batch['res_mask']
        K = self._interpolant_cfg.seqs.num_classes
        k = self._interpolant_cfg.seqs.simplex_value
        angle_mask_loss = torsions_mask.to(batch['aa'].device)

        #encode
        rotmats_1, trans_1, angles_1, seqs_1, node_embed, edge_embed = self.encode(batch)
        # trans_1_c,center = self.zero_center_part(trans_1,gen_mask,res_mask)
        trans_1_c = trans_1
        seqs_1_simplex = self.seq_to_simplex(seqs_1)
        seqs_1_prob = F.softmax(seqs_1_simplex,dim=-1)

        # # # only sample bb, angle and seq with noise
        # angles_1 = torch.where(batch['generate_mask'][...,None],angles_1,torus.tor_random_uniform(angles_1.shape, device=batch['aa'].device, dtype=angles_1.dtype))
        # seqs_1 = torch.where(batch['generate_mask'],seqs_1,torch.randint_like(seqs_1,0,20))
        # seqs_1_simplex = self.seq_to_simplex(seqs_1)
        # seqs_1_prob = F.softmax(seqs_1_simplex,dim=-1)
        # Set-up time
        ts = torch.linspace(1.e-2, 1.0, num_steps).to(batch['aa'].device)
        if t is not None:
            ts = ts[math.floor(num_steps*t):]
        if t_mode == 'square':
            ts = ts**2
            print('*****************square t*****************')
        t_1 = ts[0]
        #initial noise
        if sample_bb:
            if 'trans_0' in batch:
                trans_0_c = batch['trans_0']  # already centered in transform
            else:
                trans_0 = torch.randn((num_batch,num_res,3), device=batch['aa'].device)  
                trans_0_c,_ = self.zero_center_part(trans_0,gen_mask,res_mask)
            
            trans_0_c = (1-t_1[...,None])*trans_0_c + t_1[...,None]*trans_1_c
            trans_0_c = torch.where(batch['generate_mask'][...,None],trans_0_c,trans_1_c)
            
            if 'rotmats_0' in batch:
                rotmats_0 = batch['rotmats_0']
            else:
                rotmats_0 = uniform_so3(num_batch,num_res,device=batch['aa'].device)
                
            rotmats_0 = so3_utils.geodesic_t(t_1[..., None], rotmats_1, rotmats_0)
            rotmats_0 = torch.where(batch['generate_mask'][...,None,None],rotmats_0,rotmats_1)
        else:
            rotmats_0 = rotmats_1.detach().clone()
            trans_0_c = trans_1_c.detach().clone()
        if sample_ang:
            # angle noise
            if 'angles_0' in batch:
                angles_0 = batch['angles_0']
            else:
                angles_0 = torus.tor_random_uniform(angles_1.shape, device=batch['aa'].device, dtype=angles_1.dtype) # (B,L,5)
            angles_0 = torus.tor_geodesic_t(t_1[..., None], angles_1, angles_0)
            angles_0 = torch.where(batch['generate_mask'][...,None],angles_0,angles_1)
        else:
            angles_0 = angles_1.detach().clone()
        if sample_seq:
            if 'seqs_0_simplex' in batch:
                seqs_0_simplex = batch['seqs_0_simplex']
            else:
                seqs_0_simplex = k * torch.randn((num_batch,num_res,K), device=batch['aa'].device)
            
            seqs_0_simplex = ((1 - t_1[..., None]) * seqs_0_simplex) + (t_1[..., None] * seqs_1_simplex) # (B,L,K)
            seqs_0_prob = F.softmax(seqs_0_simplex,dim=-1)
            seqs_0 = sample_from(seqs_0_prob)
            seqs_0 = torch.where(batch['generate_mask'],seqs_0,seqs_1)
            seqs_0_simplex = torch.where(batch['generate_mask'][...,None],seqs_0_simplex,seqs_1_simplex)
        else:
            seqs_0 = seqs_1.detach().clone()
            seqs_0_prob = seqs_1_prob.detach().clone()
            seqs_0_simplex = seqs_1_simplex.detach().clone()
        
        # prot_traj = [{'rotmats':rotmats_0,'trans':trans_0_c,'seqs':seqs_0,'seqs_simplex':seqs_0_simplex,'rotmats_1':rotmats_1,'trans_1':trans_1-center,'seqs_1':seqs_1}]
        clean_traj = []
        rotmats_t_1, trans_t_1_c, angles_t_1, seqs_t_1, seqs_t_1_simplex = rotmats_0.detach().clone(), trans_0_c.detach().clone(), angles_0.detach().clone(), seqs_0.detach().clone(), seqs_0_simplex.detach().clone()
        
        # denoise loop
        for idx,t_2 in enumerate(ts[1:]):
            t = torch.ones((num_batch, 1), device=batch['aa'].device) * t_1
            
            # if idx in [0, 50, 100, 150, 198]:
            #     from models_con.sample import visualize
            #     try:
            #         visualize({
            #             'rotmats':rotmats_t_1.cpu(),
            #             'trans':trans_t_1_c.cpu(),
            #             'angles':angles_t_1.cpu(),
            #             'seqs':seqs_t_1.cpu(),
            #             'batch': batch,
            #             't': t.cpu(),
            #             })
            #     except:
            #         pass
            # rots
            pred_rotmats_1, pred_trans_1, pred_angles_1, pred_seqs_1_prob = self.ga_encoder(t, rotmats_t_1, trans_t_1_c, angles_t_1, seqs_t_1, node_embed, edge_embed, batch['generate_mask'].long(), batch['res_mask'].long())
            pred_rotmats_1 = torch.where(batch['generate_mask'][...,None,None],pred_rotmats_1,rotmats_1)
            # trans, move center
            # pred_trans_1_c,center = self.zero_center_part(pred_trans_1,gen_mask,res_mask)
            pred_trans_1_c = torch.where(batch['generate_mask'][...,None],pred_trans_1,trans_1_c) # move receptor also
            # angles
            pred_angles_1 = torch.where(batch['generate_mask'][...,None],pred_angles_1,angles_1)
            # seqs
            pred_seqs_1 = sample_from(F.softmax(pred_seqs_1_prob,dim=-1))
            pred_seqs_1 = torch.where(batch['generate_mask'],pred_seqs_1,seqs_1)
            pred_seqs_1_simplex = self.seq_to_simplex(pred_seqs_1)
            # seq-angle
            torsion_mask = angle_mask_loss[pred_seqs_1.reshape(-1)].reshape(num_batch,num_res,-1) # (B,L,5)
            pred_angles_1 = torch.where(torsion_mask.bool(),pred_angles_1,torch.zeros_like(pred_angles_1))
            if not sample_bb:
                pred_trans_1_c = trans_1_c.detach().clone()
                # _,center = self.zero_center_part(trans_1,gen_mask,res_mask)
                pred_rotmats_1 = rotmats_1.detach().clone()
            if not sample_ang:
                pred_angles_1 = angles_1.detach().clone()
            if not sample_seq:
                pred_seqs_1 = seqs_1.detach().clone()
                pred_seqs_1_simplex = seqs_1_simplex.detach().clone()
            clean_traj.append({'rotmats':pred_rotmats_1.cpu(),'trans':pred_trans_1_c.cpu(),'angles':pred_angles_1.cpu(),'seqs':pred_seqs_1.cpu(),'seqs_simplex':pred_seqs_1_simplex.cpu(),
                                    'rotmats_1':rotmats_1.cpu(),'trans_1':trans_1_c.cpu(),'angles_1':angles_1.cpu(),'seqs_1':seqs_1.cpu(),
                                    'rotmats_t_1':rotmats_t_1.cpu(),'trans_t_1_c':trans_t_1_c.cpu(),'angles_t_1':angles_t_1.cpu(),'seqs_t_1':seqs_t_1.cpu(),'seqs_t_1_simplex':seqs_t_1_simplex.cpu()})
            # reverse step, also only for gen mask region
            d_t = (t_2-t_1) * torch.ones((num_batch, 1), device=batch['aa'].device)
            # Euler step
            trans_t_2 = trans_t_1_c + (pred_trans_1_c-trans_0_c)*d_t[...,None]
            # trans_t_2_c,center = self.zero_center_part(trans_t_2,gen_mask,res_mask)
            trans_t_2_c = torch.where(batch['generate_mask'][...,None],trans_t_2,trans_1_c) # move receptor also
            # rotmats_t_2 = so3_utils.geodesic_t(d_t[...,None] / (1-t[...,None]), pred_rotmats_1, rotmats_t_1)
            rotmats_t_2 = so3_utils.geodesic_t(d_t[...,None] * 10, pred_rotmats_1, rotmats_t_1)
            rotmats_t_2 = torch.where(batch['generate_mask'][...,None,None],rotmats_t_2,rotmats_1)
            # angles
            angles_t_2 = torus.tor_geodesic_t(d_t[...,None],pred_angles_1, angles_t_1)
            angles_t_2 = torch.where(batch['generate_mask'][...,None],angles_t_2,angles_1)
            # seqs
            seqs_t_2_simplex = seqs_t_1_simplex + (pred_seqs_1_simplex - seqs_0_simplex) * d_t[...,None]
            seqs_t_2 = sample_from(F.softmax(seqs_t_2_simplex,dim=-1))
            seqs_t_2 = torch.where(batch['generate_mask'],seqs_t_2,seqs_1)
            # seq-angle
            torsion_mask = angle_mask_loss[seqs_t_2.reshape(-1)].reshape(num_batch,num_res,-1) # (B,L,5)
            angles_t_2 = torch.where(torsion_mask.bool(),angles_t_2,torch.zeros_like(angles_t_2))
            
            if not sample_bb:
                trans_t_2_c = trans_1_c.detach().clone()
                rotmats_t_2 = rotmats_1.detach().clone()
            if not sample_ang:
                angles_t_2 = angles_1.detach().clone()
            if not sample_seq:
                seqs_t_2 = seqs_1.detach().clone()
                
            if foldx_classifier is not None:
                # with torch.autograd.detect_anomaly():
                with torch.enable_grad():
                    rotmats_t_2_ = rotmats_t_2.detach().clone().requires_grad_(True)
                    trans_t_2_c_ = trans_t_2_c.detach().clone().requires_grad_(True)
                    angles_t_2_ = angles_t_2.detach().clone().requires_grad_(True)
                    # seqs_t_1_ = seqs_t_1.detach().clone().float().requires_grad_(True)
                    pred_aff  = foldx_classifier.sample_forward(batch, t, rotmats_t_2_, trans_t_2_c_, angles_t_2_, seqs_t_2)
                    # NOTE: transform value to log probablity
                    # logp_aff = -pred_aff**2/2
                    logp_aff = pred_aff * (1-t)
                    
                    trans_t_2_c_grad = torch.autograd.grad(logp_aff, trans_t_2_c_,grad_outputs=torch.ones_like(logp_aff),retain_graph=True)[0]
                    rotmats_t_2_grad = torch.autograd.grad(logp_aff, rotmats_t_2_,grad_outputs=torch.ones_like(logp_aff),retain_graph=True)[0]
                    angles_t_2_grad = torch.autograd.grad(logp_aff, angles_t_2_,grad_outputs=torch.ones_like(logp_aff),retain_graph=True)[0]
                trans_t_2_c = trans_t_2_c + trans_t_2_c_grad * batch['generate_mask'][...,None]
                rotmats_t_2 = rotmats_t_2 + rotmats_t_2_grad * batch['generate_mask'][...,None,None]
                angles_t_2 = angles_t_2 + angles_t_2_grad * batch['generate_mask'][...,None]
                clean_traj[-1]['pred_aff'] = pred_aff.detach().clone().cpu()
            # from torchviz import make_dot
            # graph = make_dot(logp_aff, params=dict(foldx_classifier.named_parameters()))
            # graph.render("aff_graph_del")
            rotmats_t_1, trans_t_1_c, angles_t_1, seqs_t_1, seqs_t_1_simplex = rotmats_t_2, trans_t_2_c, angles_t_2, seqs_t_2, seqs_t_2_simplex
            t_1 = t_2

        # final step
        t_1 = ts[-1]
        t = torch.ones((num_batch, 1), device=batch['aa'].device) * t_1
        pred_rotmats_1, pred_trans_1, pred_angles_1, pred_seqs_1_prob = self.ga_encoder(t, rotmats_t_1, trans_t_1_c, angles_t_1, seqs_t_1, node_embed, edge_embed, batch['generate_mask'].long(), batch['res_mask'].long())
        pred_rotmats_1 = torch.where(batch['generate_mask'][...,None,None],pred_rotmats_1,rotmats_1)
        # move center
        # pred_trans_1_c,center = self.zero_center_part(pred_trans_1,gen_mask,res_mask)
        pred_trans_1_c = torch.where(batch['generate_mask'][...,None],pred_trans_1,trans_1_c) # move receptor also
        # angles
        pred_angles_1 = torch.where(batch['generate_mask'][...,None],pred_angles_1,angles_1)
        # seqs
        pred_seqs_1 = sample_from(F.softmax(pred_seqs_1_prob,dim=-1))
        pred_seqs_1 = torch.where(batch['generate_mask'],pred_seqs_1,seqs_1)
        pred_seqs_1_simplex = self.seq_to_simplex(pred_seqs_1)
        # seq-angle
        torsion_mask = angle_mask_loss[pred_seqs_1.reshape(-1)].reshape(num_batch,num_res,-1) # (B,L,5)
        pred_angles_1 = torch.where(torsion_mask.bool(),pred_angles_1,torch.zeros_like(pred_angles_1))
        if not sample_bb:
            pred_trans_1_c = trans_1_c.detach().clone()
            # _,center = self.zero_center_part(trans_1,gen_mask,res_mask)
            pred_rotmats_1 = rotmats_1.detach().clone()
        if not sample_ang:
            pred_angles_1 = angles_1.detach().clone()
        if not sample_seq:
            pred_seqs_1 = seqs_1.detach().clone()
            pred_seqs_1_simplex = seqs_1_simplex.detach().clone()
        clean_traj.append({'rotmats':pred_rotmats_1.cpu(),'trans':pred_trans_1_c.cpu(),'angles':pred_angles_1.cpu(),'seqs':pred_seqs_1.cpu(),'seqs_simplex':pred_seqs_1_simplex.cpu(),
            'rotmats_1':rotmats_1.cpu(),'trans_1':trans_1_c.cpu(),'angles_1':angles_1.cpu(),'seqs_1':seqs_1.cpu(),
            'rotmats_t_1':rotmats_t_1.cpu(),'trans_t_1_c':trans_t_1_c.cpu(),'angles_t_1':angles_t_1.cpu(),'seqs_t_1':seqs_t_1.cpu(),'seqs_t_1_simplex':seqs_t_1_simplex.cpu(),
            'rotmats_0':rotmats_0.detach().clone(), 'trans_0_c':trans_0_c.detach().clone(), 'angles_0':angles_0.detach().clone(), 'seqs_0':seqs_0.detach().clone(), 'seqs_0_simplex':seqs_0_simplex.detach().clone()})
        if foldx_classifier is not None:
            clean_traj[-1]['pred_aff'] = pred_aff.detach().clone().cpu() # use pred_aff last step

        # from models_con.sample import visualize
        # try:
        #     visualize({
        #         'rotmats':pred_rotmats_1.cpu(),
        #         'trans':pred_trans_1_c.cpu(),
        #         'angles':pred_angles_1.cpu(),
        #         'seqs':pred_seqs_1.cpu(),
        #         'batch': batch,
        #         't': t.cpu(),
        #         })
        # except:
        #     pass
        
        return clean_traj
