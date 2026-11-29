"""Buying-only warm continuation; real wins remain the only environment reward."""
from dataclasses import replace
from copy import deepcopy
import torch
from backpack_v2.buy_ppo_train import PPOConfig
from backpack_v2.buy_ppo_features import GLOBAL_V2_DIM,ACTION_DIM
from backpack_v2.buy_ppo_v3_features import GLOBAL_V3_DIM

def config_at(update,total):
    if not 1<=update<=total:raise ValueError('Absolute update must be in training range')
    progress=(update-1)/max(1,total-1)
    return PPOConfig(learning_rate=1.5e-4+(3e-5-1.5e-4)*progress,entropy_coef=.01+(.003-.01)*progress,minibatch=512)

def warm_optimizer(model,payload):
    opt=torch.optim.Adam(model.parameters(),lr=1.5e-4)
    saved=deepcopy(payload['buying_optimizer']);names=[n for n,p in model.named_parameters()];params=list(model.parameters())
    ids=[i for group in saved['param_groups'] for i in group['params']]
    if len(ids)!=len(params):raise ValueError('Optimizer parameter order mismatch')
    for name,param,pid in zip(names,params,ids):
        for field,value in list(saved['state'][pid].items()):
            if isinstance(value,torch.Tensor) and value.ndim and tuple(value.shape)!=tuple(param.shape):
                if name not in ('actor.0.weight','critic.0.weight'):raise ValueError('Unexpected shape migration')
                expanded=torch.zeros_like(param);expanded[:,:GLOBAL_V2_DIM]=value[:,:GLOBAL_V2_DIM];expanded[:,GLOBAL_V3_DIM:GLOBAL_V3_DIM+ACTION_DIM]=value[:,GLOBAL_V2_DIM:];saved['state'][pid][field]=expanded
    opt.load_state_dict(saved)
    for group in opt.param_groups:group['lr']=1.5e-4
    return opt
