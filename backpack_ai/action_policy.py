"""Optional action residual for a separate footprint/prior ablation.

The locked prefix-teacher comparison uses the unchanged anchor network. This
module is intentionally opt-in; a new checkpoint type is required to use it.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from .repair_policy import RepairPolicy,encode as anchor_encode,collate as anchor_collate
from .board import is_bag

KIND='autoregressive-action-prefix-v5'
FEATURE_VERSION='footprint16-star64-directed8-bag2-empty2-v1'
ACTION_DIM=92


def _bits(mask):
    out=np.zeros(63,np.float32)
    while mask:
        bit=mask&-mask;out[bit.bit_length()-1]=1;mask^=bit
    return out


def tables(geo,name):
    if not hasattr(geo,'_action_tables'):geo._action_tables={}
    if name not in geo._action_tables:
        footprint=np.zeros((253,63),np.float32);stars=np.zeros((253,4,63),np.float32)
        for p in geo.positions(name):
            action=(p.row*9+p.col)*4+p.rotation//90
            footprint[action]=_bits(p.mask)
            for color in range(4):stars[action,color]=_bits(p.stars[color])
        geo._action_tables[name]=footprint,stars
    return geo._action_tables[name]


def action_features(entries,active,stored,geo,board):
    if board.shape!=(16,7,9):raise ValueError('action features require board16')
    out=np.zeros((len(entries),253,ACTION_DIM),np.float32)
    placed=[(i,e,geo.position(e)) for i,e in active.items()]
    support=filled=0;existing_empty=np.zeros(63,np.float32)
    for _,e,p in placed:
        if is_bag(geo.db,e['id']):support|=p.mask
        else:
            filled|=p.mask
            if geo.wants_empty(e['id'],0):existing_empty+=_bits(p.stars[0])
    empty=_bits(support&~filled);support_bits=_bits(support)
    if not hasattr(geo,'_action_predicates'):geo._action_predicates={}
    predicate_cache=geo._action_predicates
    def valid(a,b,color=0,bag=False):
        key=a['id'],b['id'],color,bag,b.get('crafted')
        if key not in predicate_cache:
            predicate_cache[key]=geo.valid_target(a['id'],b['id'],color,bag,b)
        return predicate_cache[key] is True
    for i,e in enumerate(entries):
        if i in active or i in stored:continue
        foot,stars=tables(geo,e['id']);features=out[i]
        features[:,:16]=(foot@board.reshape(16,63).T)/foot.sum(1,keepdims=True).clip(1)
        features[:,16:80]=(np.einsum('arc,dc->ard',stars,board.reshape(16,63))/
                           stars.sum(-1,keepdims=True).clip(1)).reshape(253,64)
        bag=is_bag(geo.db,e['id'])
        for _,other,p in placed:
            other_bag=is_bag(geo.db,other['id']);occupied=_bits(p.mask)
            if other_bag:
                if not bag and valid(other,e,bag=True):features[:,88]+=(foot@occupied>0)/8
            elif bag:
                if valid(e,other,bag=True):features[:,89]+=(foot@occupied>0)/8
            else:
                for color in range(4):
                    if valid(other,e,color):features[:,80+color]+=(foot@_bits(p.stars[color])>0)/8
                    if valid(e,other,color):features[:,84+color]+=(stars[:,color]@occupied>0)/8
        if not bag and geo.wants_empty(e['id'],0):features[:,90]=(stars[:,0]*empty*(1-foot)).sum(1)/8
        features[:,91]=(foot@(existing_empty*(1-support_bits)) if bag else -foot@existing_empty)/8
    return out


def encode(entries,active,stored,geo,index,character,round_no,board_channels=16):
    row=anchor_encode(entries,active,stored,geo,index,character,round_no,board_channels)
    return (*row,action_features(entries,active,stored,geo,row[3]))


def collate(rows,device):
    base=anchor_collate(rows,device);n=base[0].shape[1]
    extra=np.zeros((len(rows),n,253,ACTION_DIM),np.float32)
    for i,row in enumerate(rows):extra[i,:len(row[0])]=row[5]
    return [*base,torch.from_numpy(extra).to(device)]


class ActionPolicy(RepairPolicy):
    def __init__(self,item_count,dim=64,board_channels=16):
        if board_channels!=16:raise ValueError('action policy needs board16')
        super().__init__(item_count,dim,board_channels)
        self.action_residual=nn.Sequential(nn.Linear(ACTION_DIM,dim),nn.GELU(),nn.Linear(dim,1,bias=False))
        nn.init.zeros_(self.action_residual[-1].weight)

    def forward(self,ids,gems,nodes,board,context,actions):
        return super().forward(ids,gems,nodes,board,context)+self.action_residual(actions).squeeze(-1)
