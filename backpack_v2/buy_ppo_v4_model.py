"""V3 MLP plus one lightweight cross-attention per actor/critic, without IDs."""
from copy import deepcopy
import torch
from torch import nn
from torch.distributions import Categorical
from backpack_v2.buy_ppo_v3_model import BuyingModelV3
from backpack_v2.buy_ppo_v3_features import GLOBAL_V3_DIM,ACTION_V3_DIM
from backpack_v2.buy_ppo_features import ACTION_DIM,ITEM_DIM,KINDS
from backpack_v2.buy_ppo_v4_features import TOKEN_DIM

class CrossInventory(nn.Module):
    def __init__(self,query_dim,d_model=64,heads=4):
        super().__init__();self.query=nn.Linear(query_dim,d_model);self.items=nn.Linear(TOKEN_DIM,d_model)
        self.attention=nn.MultiheadAttention(d_model,heads,dropout=0.,batch_first=True)
    def forward(self,queries,tokens,token_mask):
        kv=torch.tanh(self.items(tokens));q=torch.tanh(self.query(queries))
        return self.attention(q,kv,kv,key_padding_mask=~token_mask,need_weights=False)[0]

class BuyingModelV4(BuyingModelV3):
    def __init__(self):
        super().__init__();self.actor_cross=CrossInventory(GLOBAL_V3_DIM+ACTION_V3_DIM);self.actor_residual=nn.Linear(64,1)
        keep=torch.ones(GLOBAL_V3_DIM+ACTION_V3_DIM)
        # Omit the legacy name-derived bag feature from the NEW query branch,
        # just as inventory tokens omit it. The frozen-transfer MLP is intact.
        for offset in (0,ITEM_DIM):keep[GLOBAL_V3_DIM+len(KINDS)+offset+21]=0.
        self.register_buffer('cross_query_keep',keep,persistent=False)
        nn.init.zeros_(self.actor_residual.weight);nn.init.zeros_(self.actor_residual.bias)
        self.critic_cross=CrossInventory(GLOBAL_V3_DIM);self.critic[4]=nn.Linear(128+64,1)
        nn.init.zeros_(self.critic[4].weight);nn.init.zeros_(self.critic[4].bias)
    def forward(self,g,a,mask,tokens,token_mask):
        if g.ndim==1:g=g[None];a=a[None];mask=mask[None];tokens=tokens[None];token_mask=token_mask[None]
        if not torch.all(mask.any(-1)) or not torch.all(token_mask.any(-1)):raise ValueError('Empty action or inventory mask')
        expanded=g[:,None,:].expand(-1,a.shape[1],-1);queries=torch.cat([expanded,a],-1)
        logits=(self.actor(queries)+self.actor_residual(self.actor_cross(queries*self.cross_query_keep,tokens,token_mask))).squeeze(-1).masked_fill(~mask,-1e9)
        return logits,self.value_only(g,a,mask,tokens,token_mask)
    def value_only(self,g,a,mask,tokens,token_mask):
        pool=lambda x:(x*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
        inputs=torch.cat([g,pool(a[:,:,:ACTION_DIM].contiguous()),pool(a[:,:,ACTION_DIM:].contiguous())],-1)
        hidden=self.critic[:4](inputs);context=self.critic_cross(g[:,None,:],tokens,token_mask).squeeze(1)
        value=self.critic[4](torch.cat([hidden,context],-1)).squeeze(-1)
        return value
    @torch.no_grad()
    def choose(self,g,a,mask,tokens,token_mask,*,rng=None,deterministic=False):
        args=[torch.as_tensor(x,dtype=torch.bool if i in (2,4) else torch.float32) for i,x in enumerate((g,a,mask,tokens,token_mask))]
        logits,value=self(*args);dist=Categorical(logits=logits);index=logits.argmax(-1) if deterministic else torch.multinomial(dist.probs,1,generator=rng).squeeze(-1)
        return int(index[0]),float(dist.log_prob(index)[0]),float(value[0]),float(dist.entropy()[0])
    def critic_only(self,enabled):
        for name,p in self.named_parameters():p.requires_grad_(not enabled or not name.startswith('actor'))

@torch.no_grad()
def hot_start_v4(state):
    model=BuyingModelV4();target=model.state_dict()
    for name,value in state.items():
        if name.startswith('critic.4.'):continue
        target[name].copy_(value)
    model.load_state_dict(target);return model.eval()

def warm_optimizer(model,payload):
    opt=torch.optim.Adam(model.parameters(),lr=1.2e-4);old=BuyingModelV3();ids=[p for group in payload['buying_optimizer']['param_groups'] for p in group['params']]
    states=dict(zip([n for n,p in old.named_parameters()],ids))
    for name,param in model.named_parameters():
        if name.startswith('actor.') and name in states:
            saved=payload['buying_optimizer']['state'].get(states[name],{})
            opt.state[param]={k:v.clone() if isinstance(v,torch.Tensor) else deepcopy(v) for k,v in saved.items()}
    return opt
