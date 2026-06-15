"""pep-rec dataset"""
import os
import sys
sys.path.append(os.getcwd())
import logging
import joblib
import pickle
import lmdb
import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.DSSP import DSSP
from Bio.PDB import PDBExceptions
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from potflow.modules.protein.parsers import parse_pdb
from potflow.modules.common.geometry import *
from potflow.modules.protein.constants import *
from potflow.utils.data import PaddingCollate
from torch.utils.data import DataLoader
from potflow.utils.data import PaddingCollate, SS2SEG, FixSplit, Compose

from omegaconf import OmegaConf
from easydict import EasyDict

from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler, dist

from potflow.utils.misc import load_config
from potflow.utils.train import recursive_to

from models_con.torsion import get_torsion_angle
from potflow.modules.protein.constants import SS2HEC
import torch
from potflow.modules.protein.constants import AA
from potflow.modules.protein.writers import save_pdb

# testset
names = []
with open('/home/qianhao/potflowww/Data/Fixed Data/names.txt','r') as f:
    for line in f:
        names.append(line.strip())
    
def preprocess_structure(task):

    try:
        if task['id'] in names:
            raise ValueError(f'{task["id"]} not in names')
        pdb_path = task['pdb_path']
        # pep
        # process peptide and find center of mass
        pep = parse_pdb(os.path.join(pdb_path,'peptide.pdb'))[0]
        center = torch.sum(pep['pos_heavyatom'][pep['mask_heavyatom'][:, BBHeavyAtom.CA], BBHeavyAtom.CA], dim=0) / (torch.sum(pep['mask_heavyatom'][:, BBHeavyAtom.CA]) + 1e-8)
        pep['pos_heavyatom'] = pep['pos_heavyatom'] - center[None, None, :]
        pep['torsion_angle'],pep['torsion_angle_mask'] = get_torsion_angle(pep['pos_heavyatom'],pep['aa']) # calc angles after translation
        if len(pep['aa'])<3 or len(pep['aa'])>25:
            raise ValueError('peptide length not in [3,25]')
        # rec
        rec = parse_pdb(os.path.join(pdb_path,'pocket.pdb'))[0]
        rec['pos_heavyatom'] = rec['pos_heavyatom'] - center[None, None, :]
        rec['torsion_angle'],rec['torsion_angle_mask'] = get_torsion_angle(rec['pos_heavyatom'],rec['aa']) # calc angles after translation
        rec['chain_nb'] += 1
        # meta data
        data = {}
        data['id'] = task['id']
        data['generate_mask'] = torch.cat([torch.zeros_like(rec['aa']), torch.ones_like(pep['aa'])], dim=0).bool()
        for k in rec.keys():
            if isinstance(rec[k], torch.Tensor):
                data[k] = torch.cat([rec[k], pep[k]], dim=0)
            elif isinstance(rec[k], list):
                data[k] = rec[k] + pep[k]
            else:
                raise ValueError(f'Unknown type of {rec[k]}')
        return data
        
    except (
        PDBExceptions.PDBConstructionException, 
        KeyError,
        ValueError,
        TypeError
    ) as e:
        logging.warning('[{}] {}: {}'.format(
            task['id'], 
            e.__class__.__name__, 
            str(e)
        ))
        return None


class PepDataset(Dataset):

    MAP_SIZE = 32*(1024*1024*1024)  # 32GB

    def __init__(self, structure_dir = "./Data/PepMerge_new/", dataset_dir = "./Data/",
                                            name = 'pep', transform=None, reset=False):

        super().__init__()
        self.structure_dir = structure_dir
        self.dataset_dir = dataset_dir
        self.transform = transform
        self.name = name

        self.db_conn = None
        self.db_ids = None
        self._load_structures(reset)

    @property
    def _cache_db_path(self):
        return os.path.join(self.dataset_dir, f'{self.name}_structure_cache.lmdb')

    def _connect_db(self):
        self._close_db()
        self.db_conn = lmdb.open(
            self._cache_db_path,
            map_size=self.MAP_SIZE,
            create=False,
            subdir=False,
            readonly=False,
            lock=False,
            readahead=False,
            meminit=False,
        )
        with self.db_conn.begin() as txn:
            keys = [k.decode() for k in txn.cursor().iternext(values=False)]
            self.db_ids = keys

    def _close_db(self):
        if self.db_conn is not None:
            self.db_conn.close()
        self.db_conn = None
        self.db_ids = None

    def _load_structures(self, reset):
        all_pdbs = os.listdir(self.structure_dir)

        if reset:
            if os.path.exists(self._cache_db_path):
                os.remove(self._cache_db_path)
                lock_file = self._cache_db_path + "-lock"
                if os.path.exists(lock_file):
                    os.remove(lock_file)
            self._close_db()
            todo_pdbs = all_pdbs
        else:
            if not os.path.exists(self._cache_db_path):
                todo_pdbs = all_pdbs
            else:
                todo_pdbs = []
                # self._connect_db()
                # processed_pdbs = self.db_ids
                # self._close_db()
                # todo_pdbs = list(set(all_pdbs) - set(processed_pdbs))

        if len(todo_pdbs) > 0:
            self._preprocess_structures(todo_pdbs)
    
    def _preprocess_structures(self, pdb_list):
        tasks = []
        for pdb_fname in pdb_list:
            pdb_path = os.path.join(self.structure_dir, pdb_fname)
            tasks.append({
                'id': pdb_fname,
                'pdb_path': pdb_path,
            })

        data_list = joblib.Parallel(
            n_jobs = max(joblib.cpu_count() // 2, 1),
        )(
            joblib.delayed(preprocess_structure)(task)
            for task in tqdm(tasks, dynamic_ncols=True, desc='Preprocess')
        )

        db_conn = lmdb.open(
            self._cache_db_path,
            map_size = self.MAP_SIZE,
            create=True,
            subdir=False,
            readonly=False,
        )
        ids = []
        with db_conn.begin(write=True, buffers=True) as txn:
            for data in tqdm(data_list, dynamic_ncols=True, desc='Write to LMDB'):
                if data is None:
                    continue
                ids.append(data['id'])
                txn.put(data['id'].encode('utf-8'), pickle.dumps(data))

    def _get_ss(self, data):
        chain_id = data['id'][-1]
        pep_path = os.path.join(f'{self.structure_dir}/{data["id"]}','peptide.pdb')
        # poc_path = os.path.join(f'{self.structure_dir}/{data["id"]}','pocket.pdb')
        pep = PDBParser().get_structure('pep', pep_path)[0]
        # poc = PDBParser().get_structure('poc', poc_path)[0]
        try:
            pep_dssp = DSSP(pep, pep_path, dssp='/usr/bin/mkdssp')
        # poc_dssp = DSSP(poc, poc_path, dssp='/usr/bin/mkdssp')
            # if len(list(pep.get_residues())) != len(pep_dssp.keys()):
            #     print(data['id'])
        except:
            pep_dssp = None
        ss = ['[PAD]']*(~data['generate_mask']).sum()
        # for k in poc_dssp.keys():
        # for k in poc.get_residues():
        # WARN: protein ss may mismatch with the sequence due to different pdb loader, such as parse_pdb
        #     # if k[0] == chain_id:
            # ss.append(poc_dssp[k][2])
            # ss.append('[PAD]')
        if pep_dssp is not None:
            for k in pep_dssp.keys():
                # if k[0] == chain_id:
                ss.append(pep_dssp[k][2])  
            
            # WARN: in some case, dssp shorter or longer than the peptide
            ss = ss + [ss[-1]]*(data['generate_mask'].sum() - len(pep_dssp.keys()))
            ss = ss[:len(data['aa'])]  
        else:
            ss = ss + ['H']*data['generate_mask'].sum()
        assert len(ss) > 0
        return torch.tensor([SS2HEC[s][1] for s in ss]), torch.tensor(abs(data['generate_mask'].sum() - len(pep_dssp.keys()))) if pep_dssp is not None else 0
            
    def __len__(self):
        self._connect_db() # make sure db_ids is not None
        return len(self.db_ids)

    def __getitem__(self, index):
        self._connect_db()
        id = self.db_ids[index]
        with self.db_conn.begin() as txn:
            data = pickle.loads(txn.get(id.encode()))
        # if data['id'] == '4q9i_B':
        #     print('4q9i_B')
        if 'ss' not in data:
            ss_idx, ss_ok = self._get_ss(data)
            data['ss'] = ss_idx
            data['ss_ok'] = ss_ok
            with self.db_conn.begin(write=True, buffers=True) as txn:
                try:
                    txn.put(data['id'].encode('utf-8'), pickle.dumps(data))
                except lmdb.Error as e:
                    print(f"An error occurred: {e}")
        if self.transform is not None:
            data = self.transform(data)
        return data

def cnt_contiguous_true_segments(hotspot_identifier):
    # Find the number of contiguous True segments in hotspot_identifier
    contiguous_true_len = []
    contiguous_true_segments = 0
    in_segment = False
    for value in hotspot_identifier:
        if value and not in_segment:
            contiguous_true_segments += 1
            in_segment = True
        elif value and in_segment:
            contiguous_true_segments += 1
        elif not value:
            if contiguous_true_segments > 0:
                contiguous_true_len.append(contiguous_true_segments)
            in_segment = False
            contiguous_true_segments = 0
            
    return contiguous_true_len


if __name__ == '__main__':
    # device = 'cuda:1'
    # config,cfg_name = load_config("./configs/learn_angle.yaml")
    # dataset = PepDataset(structure_dir = "./Data/PepMerge_new/", dataset_dir = "/Data/Fixed Data",
    #                                         name = 'pep_pocket_test', transform=None, reset=True)
    # print(len(dataset))
    # print(dataset[0])
    
    # dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=4, collate_fn=PaddingCollate(eight=False))

    # batch = next(iter(dataloader))
    # print(batch['torsion_angle'].shape)
    # print(batch['torsion_angle_mask'].shape)
    # device = 'cpu'
    # config,cfg_name = load_config("./configs/learn_angle.yaml")
    # transform = Compose([
    #     SS2SEG(),
    #     FixSplit(config.model.interpolant.prior_strategy),
    # ])
    # dataset = PepDataset(structure_dir = "./Data/PepMerge_new/", dataset_dir = "./Data/Fixed Data",
    #                                         name ='pep_pocket_test', transform=transform, reset=False)
    # print(len(dataset))
    # print(dataset[0])
    
    # dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=1, collate_fn=PaddingCollate())

    # nums = []
    # for i, data in tqdm(enumerate(dataloader), total=len(dataloader)):
    #     pass
        # pep_coords = data['pos_heavyatom'][data['generate_mask']][:, BBHeavyAtom.CB, :]
        # pro_coords = data['pos_heavyatom'][data['res_mask']&~data['generate_mask']][:, BBHeavyAtom.CB, :]
        # dist = torch.sqrt(torch.sum((pro_coords[:,None] - pep_coords[None,:])**2, dim=-1))
        # hotspot_identifier = torch.any(dist<10, dim=-1)
        # # nums.append(cnt_contiguous_true_segments)
        # num = cnt_contiguous_true_segments(hotspot_identifier)
        # if len(num) == 0:
        #     print(data['id'])
        # nums.append(num)
    
    # torch.save(nums, 'nums.pt')
    pep_path = '/home/qianhao/potflowww/qtd/lead_pep/pep.pdb'
    pep = PDBParser().get_structure('pep', pep_path)[0]
    pep_dssp = DSSP(pep, pep_path, dssp='/usr/bin/mkdssp')
    ss = []
    for k in pep_dssp.keys():
        ss.append(pep_dssp[k][2]) 
    ss_covert = [SS2HEC[s][1] for s in ss]
    print(pep_dssp)