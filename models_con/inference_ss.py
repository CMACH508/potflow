import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import copy
import math
from tqdm.auto import tqdm
import functools
import os
import sys
sys.path.append(os.getcwd())
import argparse
import pandas as pd
from copy import deepcopy
from potflow.utils.data import PaddingCollate, SS2SEG, FixSplit, Compose, PROCLIP, SEGGMM
from models_con.pep_dataloader import PepDataset

from potflow.utils.misc import load_config, merge_dicts
from potflow.utils.train import recursive_to

from potflow.modules.common.geometry import reconstruct_backbone, reconstruct_backbone_partially, align, batch_align
from potflow.modules.protein.writers import save_pdb

from potflow.utils.data import PaddingCollate

from models_con.utils import process_dic

import gc

from models_con.flow_model import FlowModel

from potflow.utils.misc import seed_all

from models_con.torsion import full_atom_reconstruction, get_heavyatom_mask
from models_con.ss_cond_model import SSCondModel
collate_fn = PaddingCollate(eight=False)

import argparse
from models_con.gmm import GMM


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--config', type=str, default='./configs/learn_angle.yaml')
    args.add_argument('--device', type=str, default='cuda:0')
    args.add_argument('--ckpt', type=str, default='./logs/learn_angle[main-9f6546b]_2024_11_22__13_58_19/checkpoints/1720000.pt')
    # args.add_argument('--output', type=str, default='./debug')
    args.add_argument('--output', type=str, default='./results_ss_cond')
    args.add_argument('--num_steps', type=int, default=200)
    args.add_argument('--num_samples', type=int, default=64)
    args.add_argument('--batch_size', type=int, default=8)
    args.add_argument('--sample_bb', type=bool, default=True)
    args.add_argument('--sample_ang', type=bool, default=True)
    args.add_argument('--sample_seq', type=bool, default=True)
    args.add_argument('--use_pred_prior', type=bool, default=False)
    args.add_argument('--prior_model_config', type=str, default='./configs/learn_gmm_prior.yaml')
    args.add_argument('--prior_model_ckpt', type=str, default='./gmm_logs/learn_gmm_prior[main-9f6546b]_2024_11_27__23_11_17/checkpoints/480000.pt')
    args.add_argument('--use_ss_cond', type=bool, default=True)
    args.add_argument('--ss_cond_model_ckpt', type=str, default='./ss_logs/learn_ss[main-9f6546b]_2024_12_05__19_50_17/checkpoints/480000.pt')
    
    parser = args.parse_args()
    os.makedirs(f'{parser.output}/outputs',exist_ok=True)

    config,cfg_name = load_config(parser.config)
    device = parser.device
    if parser.use_pred_prior:
        prior_transform = Compose([
            SS2SEG(),
            SEGGMM(),
            PROCLIP(),
        ])
        prior_config,_ = load_config(parser.prior_model_config)
        pred_prior_model = GMM(prior_config.model).to(device)
        prior_ckpt = torch.load(parser.prior_model_ckpt, map_location=device)
        pred_prior_model.load_state_dict(prior_ckpt['model'])
        prior_dataset = PepDataset(structure_dir = config.dataset.val.structure_dir, dataset_dir = config.dataset.val.dataset_dir,
                                            name = config.dataset.val.name, transform=prior_transform, reset=config.dataset.val.reset)
        prior_dataloader = DataLoader(prior_dataset, batch_size=1, shuffle=False, collate_fn=PaddingCollate(eight=False), num_workers=4, pin_memory=True)
    else:
        pass
    
    transform = Compose([
        SS2SEG(),
        FixSplit(config.model.interpolant.prior_strategy),
    ])
    dataset = PepDataset(structure_dir = config.dataset.val.structure_dir, dataset_dir = config.dataset.val.dataset_dir,
                                            name = config.dataset.val.name, transform=transform, reset=config.dataset.val.reset)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=PaddingCollate(eight=False), num_workers=4, pin_memory=True)
    ckpt = torch.load(parser.ckpt, map_location=device)

    seed_all(114514)
    model = FlowModel(config.model).to(device)
    # model.load_state_dict(ckpt['model'], strict=True)
    model.load_state_dict(process_dic(ckpt['model']))
    model.eval()

    if args.use_ss_cond:
        ss_cond_model = SSCondModel().to(device)
        ss_cond_model_ckpt = torch.load(parser.ss_cond_model_ckpt, map_location=device)
        ss_cond_model.load_state_dict(process_dic(ss_cond_model_ckpt['model']))
        ss_cond_model.eval()
    else:
        ss_cond_model=None
        
    dic = {'id':[],'len':[],'tran':[],'aar':[],'rot':[],'trans_loss':[],'rot_loss':[]}

    for i in tqdm(range(len(dataset))):
        ca_dist_arr = []
        rot_dist_arr = []
        aar_arr = []
        trans_loss = []
        rot_loss = []
        traj_1_arr = []
        batch_arr = []
        for j in range(math.ceil(parser.num_samples/parser.batch_size)):
            num_samples = min(parser.batch_size, parser.num_samples - j*parser.batch_size)
            item = dataset[i]
            # if item['ss_seg'].max() < 2: continue
            if parser.use_pred_prior:
                prior_data = deepcopy(prior_dataset[i])
                prior_data_list = [deepcopy(prior_data) for _ in range(num_samples)]
                prior_data = recursive_to(collate_fn(prior_data_list),device)
                k, pi_prob, mu = pred_prior_model.sample(prior_data)
                trans_0_c_prior = 0
            else:
                trans_0_c_prior = None
            data_list = [deepcopy(item) for _ in range(num_samples)]
            batch = recursive_to(collate_fn(data_list),device)
            loss_dic = model(batch)
            
            traj_1 = model.sample(
                batch,
                num_steps=parser.num_steps,
                sample_bb=parser.sample_bb,
                sample_ang=parser.sample_ang,
                sample_seq=parser.sample_seq,
                ss_cond_model=ss_cond_model
            )
            traj_1_arr.append(recursive_to(traj_1, 'cpu'))
            batch_arr.append(recursive_to(batch, 'cpu'))
            ca_dist = torch.sqrt(torch.sum((traj_1[-1]['trans']-traj_1[-1]['trans_1'])**2*batch['generate_mask'][...,None].cpu().long()) / (torch.sum(batch['generate_mask']) + 1e-8).cpu()) # rmsd
            rot_dist = torch.sqrt(torch.sum((traj_1[-1]['rotmats']-traj_1[-1]['rotmats_1'])**2*batch['generate_mask'][...,None,None].long().cpu()) / (torch.sum(batch['generate_mask']) + 1e-8).cpu()) # rmsd
            aar = torch.sum((traj_1[-1]['seqs']==traj_1[-1]['seqs_1']) * batch['generate_mask'].long().cpu()) / (torch.sum(batch['generate_mask']).cpu() + 1e-8)
            

            print(loss_dic)
            print(f'tran:{ca_dist},rot:{rot_dist},aar:{aar},len:{batch["generate_mask"].sum().item()}')

            # free
            torch.cuda.empty_cache()
            gc.collect()
            
            ca_dist_arr.append(ca_dist.item())
            rot_dist_arr.append(rot_dist.item())
            aar_arr.append(aar.item())
            trans_loss.append(loss_dic['trans_loss'].item())
            rot_loss.append(loss_dic['rot_loss'].item())
            
        dic['tran'].append(np.mean(ca_dist_arr))
        dic['rot'].append(np.mean(rot_dist_arr))
        dic['aar'].append(np.mean(aar_arr))
        dic['trans_loss'].append(np.mean(trans_loss))
        dic['rot_loss'].append(np.mean(rot_loss))
        dic['id'].append(batch['id'][0])
        dic['len'].append(batch['generate_mask'].sum().item())
        
        keys = traj_1_arr[0][0].keys()
        all_data = []
        for l in range(parser.num_steps):
            all_data.append({
                k: torch.cat([dic[l][k] for dic in traj_1_arr], dim=0) for k in keys
            })
        batch_arr = merge_dicts(batch_arr)
        # traj_1_arr = {k: torch.cat([dic[k] for dic in traj_1_arr], dim=0) for k in traj_1_arr[0].keys()}
        all_data[-1]['batch'] = batch_arr
        torch.save(all_data[-1],f'{parser.output}/outputs/{batch["id"][0]}.pt')
    dic = pd.DataFrame(dic)
    dic.to_csv(f'{parser.output}/outputs.csv',index=None)