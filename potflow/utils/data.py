import math
import torch
from torch.utils.data._utils.collate import default_collate
from potflow.modules.protein.constants import PAD_RESIDUE_INDEX, PAD_SS_INDEX, BBHeavyAtom
from torch_scatter import scatter_mean
from torchcfm.optimal_transport import OTPlanSampler
from potflow.modules.so3.dist import centered_gaussian,uniform_so3
from potflow.modules.common.geometry import construct_3d_basis
from data.so3_utils import calc_rot_vf, geodesic_dist
from models_con.torus import tor_random_uniform
from potflow.modules.common.layers import clampped_one_hot
import torch.nn.functional as F
from models_con.torsion import torsions_mask

import os
import pandas as pd
import numpy as np
import ot as pot
import warnings

DEFAULT_PAD_VALUES = {
    'aa': PAD_RESIDUE_INDEX, #0-20,+21
    'chain_id': ' ', 
    'icode': ' ',
    'ss': PAD_SS_INDEX,
}

DEFAULT_NO_PADDING = {
    # 'origin',
    'ss_ok',
    'gmm_k',
    'gmm_seg_center',
    'gmm_mask',
    'esm_embed',
    'foldx',
}

class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, data):
        for t in self.transforms:
            data = t(data)
        return data

    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + "("
        for t in self.transforms:
            format_string += "\n"
            format_string += f"    {t}"
        format_string += "\n)"
        return format_string

# prior_strategy
class FixSplit():
    def __init__(self, sample_trans_prior, mode='ss', split_fold=2, split_thred=8):
        super().__init__()
        self.split = sample_trans_prior and mode != 'ss'
        self.split_fold = split_fold
        self.split_thred = split_thred

    def split_ss(self, data):
        
        ss_seg = data['ss_seg'].clone()[data['generate_mask']]
        if (ss_seg==1).all():
            # ss_shift = torch.arange(0,torch.ceil(data['generate_mask'].sum()/self.split_len)).repeat_interleave(self.split_len)[:data['generate_mask'].sum()]
            if data['generate_mask'].sum() > self.split_thred:
                ss_shift = torch.arange(0,2).repeat_interleave(int(torch.ceil(data['generate_mask'].sum()/self.split_fold)))[:data['generate_mask'].sum()]
                return data['ss_seg'].clone().index_put_((data['generate_mask'],), ss_shift.long(), accumulate=True)
        return data['ss_seg'].clone()

    def __call__(self, data):
        if self.split:
            data['ss_seg'] = self.split_ss(data)
        return data
    
class SS2SEG():

    def __init__(self, sample_trans_prior):
        super().__init__()
        self.activate = sample_trans_prior
        
    def _map_continuous_chars_to_numbers(self, s):
        result = []  # 用于存储结果的列表
        current_char = s[0]  # 当前字符块的起始字符
        current_number = 0  # 当前字符块的数字标记
        for i, char in enumerate(s):
            if char == current_char:
                result.append(current_number)  # 将当前数字并添加到结果列表
            else:
                current_char = char  # 更新当前字符块的字符
                current_number += 1  # 更新映射数字
                result.append(current_number)
        return torch.tensor(result)

    def prior_zero_center_part(self,pos,ss_seg,gt_pos,gen_mask):
        """
        move pos by center of gen_mask with prior distribution
        pos: (N,3)
        gen_mask, res_mask: (N)
        """
        # mask = (ss_seg[1]==2).bool()
        # c = torch.mean(gt_pos[1][mask],dim=-2, keepdim=True)
        # d = torch.mean(pos[1][mask],dim=-2, keepdim=True)
        # e = pos[1] - d + c
        
        ss_seg_center = scatter_mean(gt_pos, ss_seg, dim=0) # (K,3) k=0 protein+padding center; k>1 pep ss center
        pos_seg_center = scatter_mean(pos, ss_seg, dim=0) # (K,3) k=0 protein+padding center; k>1 pep ss center
        
        ss_seg_center_ = torch.gather(ss_seg_center, 0, ss_seg[...,None].repeat_interleave(3, dim=-1))  
        pos_seg_center_ = torch.gather(pos_seg_center, 0, ss_seg[...,None].repeat_interleave(3, dim=-1))  
        
        pos = pos - pos_seg_center_ + ss_seg_center_
        pos = pos * gen_mask[...,None]
        return pos, ss_seg_center_
    
    def __call__(self, data):
        if self.activate:
            # data['ss'] = torch.where(data['ss']==3, 2, data['ss'])
            data['ss_seg'] = self._map_continuous_chars_to_numbers(data['ss'])
            trans_0 = torch.randn((data['aa'].shape[0],3)) * 5
            trans_0_c,_ = self.prior_zero_center_part(trans_0,data['ss_seg'],data['pos_heavyatom'][:, BBHeavyAtom.CA],data['generate_mask'])
            data['trans_0'] = trans_0_c
        return data
        
class SEGGMM():
    
    def __init__(self):
        super().__init__()
        
    def __call__(self, data):
        data['gmm_seg_center'] = scatter_mean(data['pos_heavyatom'][:, BBHeavyAtom.CA], index=data['ss_seg'], dim=-2)
        data['gmm_seg_center'] = data['gmm_seg_center'][1:] # index 0 is protein+padding mean pos
        data['gmm_k'] = data['ss_seg'].max()-1 # we have 0-8 gmm_k
        _, cnts = torch.unique_consecutive(data['ss_seg'], return_counts=True)
        ss_cnts = cnts[1:]
        data['gmm_pi'] = ss_cnts / ss_cnts.sum()
        
        return data

class ESMF():

    def __init__(self, activate=False):
        super().__init__()
        self.activate = activate
        if self.activate:
            self.esm_embed = torch.load('./Data/Fixed Data/train_aa_rep.pt')
    def __call__(self, data):
        if self.activate:
            data['esm_embed'] = self.esm_embed[data['id']]
        return data


class OTSAMPLER():  
    def __init__(self, activate=False, method='exact', K=20, k=5.0):
        super().__init__()
        self.activate = activate
        self.K = K
        self.k = k
        if method == "exact":
            self.ot_fn = pot.emd
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _seq_to_simplex(self,seqs):
        return clampped_one_hot(seqs, self.K).float() * self.k * 2 - self.k # (L,K)
    
    def _geodesic_dist(self, rot1, rot2):
        return torch.linalg.vector_norm(calc_rot_vf(rot1[:,None], rot2[None,...]), dim=-1)
    
    def _seq_ce_dist(self, seq1, seq2):
        len1 = len(seq1)
        len2 = len(seq2)
        seq1 = seq1.repeat_interleave(len2,dim=0)
        seq2 = seq2.repeat(len1)
        return F.nll_loss(F.log_softmax(seq1), seq2, reduction='none').reshape(len1, len2)
    
    def _chi_dist(self, chi1, chi2):
        torsions_mask = torch.cat([chi2,chi2],dim=-1).bool().float()
        chi1_vec = torch.cat([torch.cos(chi1), torch.sin(chi1)], dim=-1)
        chi2_vec = torch.cat([torch.cos(chi2), torch.sin(chi2)], dim=-1)
        dist2 = (((chi1_vec[:,None] - chi2_vec[None,...])*torsions_mask)**2).sum(dim=-1)/torsions_mask.sum(dim=-1)
        return torch.sqrt(dist2)
    
    def _bucket_get_map(self, x0, x1, ss_seg):
        a, b = pot.unif(x0.shape[0]), pot.unif(x1.shape[0])
        # compute ot cost matrix
        M = torch.cdist(x0, x1)
        # add high cost between different ss for ot
        bucket_barrier = 999
        bucket_ss_cost = (ss_seg[:,None]!=ss_seg[None,...].float())*bucket_barrier
        M = M + bucket_ss_cost
        
        p = self.ot_fn(a, b, M.detach().cpu().numpy())
        if not np.all(np.isfinite(p)):
            print("ERROR: p is not finite")
            print(p)
            print("Cost mean, max", M.mean(), M.max())
            print(x0, x1)
        if np.abs(p.sum()) < 1e-8:
            if self.warn:
                warnings.warn("Numerical errors in OT plan, reverting to uniform plan.")
            p = np.ones_like(p) / p.size
        return p
    
    def get_map(self, x0, x1, dist_fn=torch.cdist):
        a, b = pot.unif(x0.shape[0]), pot.unif(x1.shape[0])
        M = dist_fn(x0, x1)
        p = self.ot_fn(a, b, M.detach().cpu().numpy())
        if not np.all(np.isfinite(p)):
            print("ERROR: p is not finite")
            print(p)
            print("Cost mean, max", M.mean(), M.max())
            print(x0, x1)
        if np.abs(p.sum()) < 1e-8:
            if self.warn:
                warnings.warn("Numerical errors in OT plan, reverting to uniform plan.")
            p = np.ones_like(p) / p.size
        return p
        
    def __call__(self, data):
        if self.activate:
            # alpha carbon ot plan
            trans1 = data['pos_heavyatom'][:, BBHeavyAtom.CA][data['generate_mask']]
            if 'ss_seg' in data:
                trans0 = data['trans_0'][data['generate_mask']]
                pi = self._bucket_get_map(trans0, trans1, data['ss_seg'][data['generate_mask']])  # (ns, nt)
                # del data['trans_0_c']
            else:
                trans0 = torch.randn_like(trans1)
                trans0 = trans0 - trans0.mean(0)
                pi = self.get_map(trans0, trans1, torch.cdist)  # (ns, nt)
            # rearrange trans0
            i = pi.transpose().nonzero()[1]
            trans_0 = torch.zeros_like(data['pos_heavyatom'][:, BBHeavyAtom.CA])
            trans_0[data['generate_mask']] = trans0[torch.tensor(i)]
            data['trans_0'] = trans_0
            
            # aa rots ot plan
            rotmats1 = construct_3d_basis(data['pos_heavyatom'][:, BBHeavyAtom.CA],data['pos_heavyatom'][:, BBHeavyAtom.C],data['pos_heavyatom'][:, BBHeavyAtom.N])
            rotmats1 = rotmats1[data['generate_mask']]
            rotmats0 = uniform_so3(1, data['generate_mask'].sum())[0]
            rot_pi = self.get_map(rotmats0, rotmats1, self._geodesic_dist)
            # rearrange rotmats_0
            i = rot_pi.transpose().nonzero()[1]
            rotmats_0 = torch.zeros(data['aa'].shape[0], 3, 3)
            rotmats_0[data['generate_mask']] = rotmats0[torch.tensor(i)]
            data['rotmats_0'] = rotmats_0
            
            # aa seqs and chis joint ot plan
            # we firstly rearrange the aa seqs
            seqs1 = data['aa'][data['generate_mask']]
            seqs_1_simplex = self._seq_to_simplex(seqs1)
            seqs_0_simplex = self.k * torch.randn_like(seqs_1_simplex) # (L,K)
            seq_pi = self.get_map(seqs_0_simplex, seqs1, self._seq_ce_dist)
            # rearrange seq_0
            i = seq_pi.transpose().nonzero()[1]
            seqs_0 = torch.zeros(data['aa'].shape[0], self.K)
            seqs_0[data['generate_mask']] = seqs_0_simplex[torch.tensor(i)]
            data['seqs_0_simplex'] = seqs_0
            
            
            angles1 = data['torsion_angle'][data['generate_mask']]
            angles0 = tor_random_uniform(angles1.shape, dtype=angles1.dtype) # (L,5)
            ang_pi = self.get_map(angles0, angles1, self._chi_dist)
            # rearrange angles0
            i = ang_pi.transpose().nonzero()[1]
            angles_0 = torch.zeros_like(data['torsion_angle'])
            angles_0[data['generate_mask']] = angles0[torch.tensor(i)]
            data['angles_0'] = angles_0
            
        return data

class PriorShift():  
    def __init__(self, activate=False):
        super().__init__()
        self.activate = activate
        if self.activate:
            self.esm_embed = torch.load('./Data/Fixed Data/esm_emb.pt')
    def __call__(self, data):
        if self.activate:
            pass
        return data

class FOLDX():
    def __init__(self):
        super().__init__()
        self.mu = -8.35
        self.sigma = 9.81
        self.foldx = torch.load('./Data/Fixed Data/bind.pt')
    
    def _transform(self, id):
        try:
            x = self.foldx[id]
            x = (x-self.mu)/self.sigma
            # 处理拖尾数据
            x = min(x, 6)
            assert ~np.isnan(x)
            return -float(x)
        except:
            return 0.0
        
    def __call__(self, data):
        data['foldx'] = torch.tensor(self._transform(data['id']))
        return data
    
class PROCLIP():
    
    def __init__(self):
        super().__init__()
        
    def __call__(self, data):
        pro_mask = ~data['generate_mask']
        data = {
            'id': data['id'],
            'chain_id': data['chain_id'][:pro_mask.sum()],
            'chain_nb': data['chain_nb'][pro_mask],
            'resseq': data['resseq'][pro_mask],
            'icode': data['icode'][:pro_mask.sum()],
            'res_nb': data['res_nb'][pro_mask],
            'aa': data['aa'][pro_mask],
            'pos_heavyatom': data['pos_heavyatom'][pro_mask],
            'mask_heavyatom': data['mask_heavyatom'][pro_mask],
            'torsion_angle': data['torsion_angle'][pro_mask],
            'torsion_angle_mask': data['torsion_angle_mask'][pro_mask],
            'gmm_seg_center': data['gmm_seg_center'],
            'gmm_k': data['gmm_k'],
            'gmm_pi': data['gmm_pi'],
            'ss_ok': data['ss_ok'],
        }
        
        return data


class PaddingCollate(object):

    def __init__(self, length_ref_key='aa', pad_values=DEFAULT_PAD_VALUES, no_padding=DEFAULT_NO_PADDING, eight=True):
        super().__init__()
        self.length_ref_key = length_ref_key
        self.pad_values = pad_values
        self.no_padding = no_padding
        self.eight = eight
        # self.eight = False

    @staticmethod
    def _pad_last(x, n, value=0):
        if isinstance(x, torch.Tensor):
            assert x.size(0) <= n
            if x.size(0) == n:
                return x
            pad_size = [n - x.size(0)] + list(x.shape[1:])
            pad = torch.full(pad_size, fill_value=value).to(x)
            return torch.cat([x, pad], dim=0)
        elif isinstance(x, list):
            pad = [value] * (n - len(x))
            return x + pad
        else:
            return x

    @staticmethod
    def _get_pad_mask(l, n):
        return torch.cat([
            torch.ones([l], dtype=torch.bool),
            torch.zeros([n-l], dtype=torch.bool)
        ], dim=0)

    @staticmethod
    def _get_common_keys(list_of_dict):
        keys = set(list_of_dict[0].keys())
        for d in list_of_dict[1:]:
            keys = keys.intersection(d.keys())
        return keys


    def _get_pad_value(self, key):
        if key not in self.pad_values:
            return 0
        return self.pad_values[key]

    def __call__(self, data_list):
        
        # DEBUG:
        # from copy import deepcopy
        # data_list = [deepcopy(data_list[0]) for _ in range(4)]
        
        max_length = max([data[self.length_ref_key].size(0) for data in data_list])
        keys = self._get_common_keys(data_list)
        if self.eight:
            max_length = math.ceil(max_length / 8) * 8
        data_list_padded = []
        for data in data_list:
            del data['ss_ok']
            data_padded = {
                k: self._pad_last(v, max_length, value=self._get_pad_value(k)) if k not in self.no_padding else v
                for k, v in data.items()
                if k in keys
            }
            if 'esm_embed' in keys:
                data_padded['esm_embed'] = torch.cat((data['esm_embed'],torch.zeros(max_length-data['esm_embed'].shape[0], data['esm_embed'].shape[1])), dim=0)
            
            data_padded['res_mask'] = (self._get_pad_mask(data[self.length_ref_key].size(0), max_length))
            if 'gmm_k' in keys:
                data_padded['gmm_mask'] = (self._get_pad_mask(data['gmm_pi'].size(0), 9))
                data_padded['gmm_seg_center'] = self._pad_last(data['gmm_seg_center'], 9, value=self._get_pad_value('gmm_seg_center'))
                data_padded['gmm_pi'] = self._pad_last(data['gmm_pi'], 9, value=self._get_pad_value('gmm_pi'))
            data_list_padded.append(data_padded)
        return default_collate(data_list_padded)


def apply_patch_to_tensor(x_full, x_patch, patch_idx):
    """
    Args:
        x_full:  (N, ...)
        x_patch: (M, ...)
        patch_idx:  (M, )
    Returns:
        (N, ...)
    """
    x_full = x_full.clone()
    x_full[patch_idx] = x_patch
    return x_full


def index_select(v, index, n):
    if isinstance(v, torch.Tensor) and v.size(0) == n:
        return v[index]
    elif isinstance(v, list) and len(v) == n:
        return [v[i] for i in index]
    else:
        return v


def index_select_data(data, index):
    return {
        k: index_select(v, index, data['aa'].size(0))
        for k, v in data.items()
    }


def mask_select(v, mask):
    if isinstance(v, torch.Tensor) and v.size(0) == mask.size(0):
        return v[mask]
    elif isinstance(v, list) and len(v) == mask.size(0):
        return [v[i] for i, b in enumerate(mask) if b]
    else:
        return v


def mask_select_data(data, mask):
    return {
        k: mask_select(v, mask)
        for k, v in data.items()
    }


def find_longest_true_segment(input_tensor):
    max_segment_length = 0
    max_segment_start = 0
    current_segment_length = 0
    current_segment_start = 0
    input_list = input_tensor.tolist()  # 转换为Python列表以便遍历

    for i, value in enumerate(input_list):
        if value:  # 如果当前位置为True
            current_segment_length += 1
            if current_segment_length > max_segment_length:
                max_segment_length = current_segment_length
                max_segment_start = current_segment_start
        else:
            current_segment_length = 0
            current_segment_start = i + 1

    # 创建一个新的PyTorch Tensor，将最长的True段位置置为True，其他位置置为False
    result_tensor = torch.zeros_like(input_tensor, dtype=torch.bool)
    result_tensor[max_segment_start:max_segment_start + max_segment_length] = True

    return result_tensor

