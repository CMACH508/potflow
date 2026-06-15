import torch
from torch import nn

from models_con import ipa_pytorch as ipa_pytorch
from data import utils as du

from models_con.utils import get_index_embedding, get_time_embedding

from potflow.modules.protein.constants import ANG_TO_NM_SCALE, NM_TO_ANG_SCALE
from potflow.modules.common.layers import AngularEncoding

import math


class GMMEncoder(nn.Module):
    def __init__(self, ipa_conf):
        super().__init__()
        self._ipa_conf = ipa_conf 

        # angles
        self.angles_embedder = AngularEncoding(num_funcs=12) # 25*5=120, for competitive embedding size
        # seq
        self.current_seq_embedder = nn.Embedding(22, self._ipa_conf.c_s)
        
        self.gmm_keys = ['k', 'pi', 'mu']
        self.gmm_net = nn.ModuleDict({
            f'{k}_net': nn.Sequential(
                nn.Linear(self._ipa_conf.c_s, self._ipa_conf.c_s),nn.ReLU(),
                nn.Linear(self._ipa_conf.c_s, self._ipa_conf.c_s),nn.ReLU(),
                nn.Linear(self._ipa_conf.c_s, 9)  # max num ss seg
            ) for k in self.gmm_keys
        })
        self.gmm_net_gating = nn.ModuleDict({
            f'{k}_net_gating': nn.Sequential(
                nn.Linear(self._ipa_conf.c_s, self._ipa_conf.c_s),nn.ReLU(),
                nn.Linear(self._ipa_conf.c_s, self._ipa_conf.c_s),nn.ReLU(),
                nn.Linear(self._ipa_conf.c_s, 1),  # max num ss seg
                nn.Sigmoid()
            ) for k in self.gmm_keys
        })
        self.vec_lin = nn.Linear(1,9,bias=False)
        # mixer
        self.res_feat_mixer = nn.Sequential(
            nn.Linear(2 * self._ipa_conf.c_s + self.angles_embedder.get_out_dim(in_dim=5), self._ipa_conf.c_s),
            nn.ReLU(),
            nn.Linear(self._ipa_conf.c_s, self._ipa_conf.c_s),
        )

        self.feat_dim = self._ipa_conf.c_s

        # Attention trunk
        self.trunk = nn.ModuleDict()
        for b in range(self._ipa_conf.num_blocks):
            self.trunk[f'ipa_{b}'] = ipa_pytorch.InvariantPointAttention(self._ipa_conf)
            self.trunk[f'ipa_ln_{b}'] = nn.LayerNorm(self._ipa_conf.c_s)
            tfmr_in = self._ipa_conf.c_s
            tfmr_layer = torch.nn.TransformerEncoderLayer(
                d_model=tfmr_in,
                nhead=self._ipa_conf.seq_tfmr_num_heads,
                dim_feedforward=tfmr_in,
                batch_first=True,
                dropout=0.0,
                norm_first=False
            )
            self.trunk[f'seq_tfmr_{b}'] = torch.nn.TransformerEncoder(
                tfmr_layer, self._ipa_conf.seq_tfmr_num_layers, enable_nested_tensor=False)
            self.trunk[f'post_tfmr_{b}'] = ipa_pytorch.Linear(
                tfmr_in, self._ipa_conf.c_s, init="final")
            self.trunk[f'node_transition_{b}'] = ipa_pytorch.StructureModuleTransition(
                c=self._ipa_conf.c_s)
            self.trunk[f'bb_update_{b}'] = ipa_pytorch.BackboneUpdate(
                self._ipa_conf.c_s, use_rot_updates=True)

            if b < self._ipa_conf.num_blocks-1:
                # No edge update on the last block.
                edge_in = self._ipa_conf.c_z
                self.trunk[f'edge_transition_{b}'] = ipa_pytorch.EdgeTransition(
                    node_embed_size=self._ipa_conf.c_s,
                    edge_embed_in=edge_in,
                    edge_embed_out=self._ipa_conf.c_z,
                )
    
    def forward(self, rotmats, trans, angles, seqs, node_embed, edge_embed, res_mask):
        num_batch, num_res = seqs.shape

        # incorperate current seq and timesteps
        node_mask = res_mask
        edge_mask = node_mask[:, None] * node_mask[:, :, None]

        node_embed = self.res_feat_mixer(torch.cat([node_embed, self.current_seq_embedder(seqs), self.angles_embedder(angles).reshape(num_batch,num_res,-1)],dim=-1))
        node_embed = node_embed * node_mask[..., None]
        curr_rigids = du.create_rigid(rotmats, trans)
        for b in range(self._ipa_conf.num_blocks):
            ipa_embed = self.trunk[f'ipa_{b}'](
                node_embed,
                edge_embed,
                curr_rigids,
                node_mask)
            ipa_embed *= node_mask[..., None]
            node_embed = self.trunk[f'ipa_ln_{b}'](node_embed + ipa_embed)
            seq_tfmr_out = self.trunk[f'seq_tfmr_{b}'](
                node_embed, src_key_padding_mask=(1 - node_mask).bool())
            node_embed = node_embed + self.trunk[f'post_tfmr_{b}'](seq_tfmr_out)
            node_embed = self.trunk[f'node_transition_{b}'](node_embed)
            node_embed = node_embed * node_mask[..., None]
            rigid_update = self.trunk[f'bb_update_{b}'](
                node_embed * node_mask[..., None])
            curr_rigids = curr_rigids.compose_q_update_vec(
                rigid_update, node_mask[..., None])

            if b < self._ipa_conf.num_blocks-1:
                edge_embed = self.trunk[f'edge_transition_{b}'](
                    node_embed, edge_embed)
                edge_embed *= edge_mask[..., None]
        
        pred_trans = curr_rigids.get_trans()
        # pred_rotmats1 = curr_rigids.get_rots().get_rot_mats()
        # NOTE: rot unused
        N_len = node_mask.sum(-1)[..., None].float()
        k_logit = self.gmm_net['k_net'](node_embed)*self.gmm_net_gating['k_net_gating'](node_embed)
        k_logit = (k_logit*node_mask[..., None]).sum(-2)/N_len
        
        pi_logit = self.gmm_net['pi_net'](node_embed)*self.gmm_net_gating['pi_net_gating'](node_embed)
        pi_logit = (pi_logit*node_mask[..., None]).sum(-2)/N_len
        
        mu_logit = self.gmm_net['mu_net'](node_embed)*self.gmm_net_gating['mu_net_gating'](node_embed)
        mu_logit = (mu_logit*node_mask[..., None]).sum(-2)/N_len
        
        # check if this is equivalent to compute mu
        pred_trans_center = self.vec_lin(pred_trans.mean(-2)[..., None]).transpose(-2,-1)
        mu = pred_trans_center * mu_logit[..., None]
        return k_logit, pi_logit, mu