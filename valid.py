import wandb

import os
import shutil
import argparse
import torch
import torch.cuda.amp as amp
import torch.distributed as distrib
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, random_split
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm.auto import tqdm
# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.allow_tf32 = True

from potflow.utils.vc import get_version, has_changes
from potflow.utils.misc import BlackHole, inf_iterator, load_config, seed_all, get_logger, get_new_log_dir, current_milli_time
from potflow.utils.data import PaddingCollate, SS2SEG, FixSplit, Compose, ESMF, OTSAMPLER, PriorShift
from potflow.utils.train import ScalarMetricAccumulator, count_parameters, get_optimizer, get_scheduler, log_losses, recursive_to, sum_weighted_losses
from models_con.utils import process_dic

from models_con.pep_dataloader import PepDataset
# from models_con.flow_model import FlowModel

from models_con.flow_model import FlowModel

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/learn_angle.yaml')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--num_workers', type=int, default=1)
    parser.add_argument('--resume', type=str, default='./logs/ot_sample_trans/2660000.pt')
    parser.add_argument('--name', type=str, default='potflow')
    args = parser.parse_args()
    
    logger = get_logger('valid', None)
    
    
    config, config_name = load_config(args.config)
    seed_all(config.train.seed)
    config['device'] = args.device

    transform = Compose([
        SS2SEG(),
        FixSplit(config.model.interpolant.prior_strategy),
        ESMF(config.model.interpolant.pro_context_cond),
        OTSAMPLER(config.train.ot_sampler),
    ])
        
    val_dataset = PepDataset(structure_dir = config.dataset.val.structure_dir, dataset_dir = config.dataset.val.dataset_dir,
                                            name = config.dataset.val.name, transform=transform, reset=config.dataset.val.reset)
    val_loader = DataLoader(val_dataset, batch_size=config.train.batch_size, shuffle=False, collate_fn=PaddingCollate(), num_workers=args.num_workers)
    model = FlowModel(config.model).to(args.device)
    it_first = 1

    # Resume
    ckpt = torch.load(args.resume, map_location=args.device)
    model.load_state_dict(process_dic(ckpt['model']))


    def validate(t):
        scalar_accum = ScalarMetricAccumulator()
        with torch.no_grad():
            model.eval()

            for i, batch in enumerate(tqdm(val_loader, desc='Validate', dynamic_ncols=True)):
                batch = recursive_to(batch, args.device)
                # Forward pass
                t_ = t.detach().clone().repeat(batch['aa'].shape[0])[:,None].to(device=args.device)
                loss_dict = model(batch, t_)
                loss = sum_weighted_losses(loss_dict, config.train.loss_weights)
                scalar_accum.add(name='loss', value=loss, batchsize=len(batch['aa']), mode='mean')
                for k, v in loss_dict.items():
                    scalar_accum.add(name=k, value=v, batchsize=len(batch['aa']), mode='mean')
            
        return {
            k:  scalar_accum.get_average(k)  for k, v in loss_dict.items()
        }

    try:
        all_loss = {}
        for t in torch.arange(0, 1.1, 0.1):
            loss = validate(t)
            all_loss[str(t)] = loss
        torch.save(all_loss, './traj_loss.pt')    
    except KeyboardInterrupt:
        logger.info('Terminating...')