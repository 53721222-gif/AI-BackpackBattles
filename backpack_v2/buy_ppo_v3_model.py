"""Same 256/128 buying MLP; preserve v2 arithmetic when new columns are zero."""
import torch
from torch import nn
from torch.nn import functional as F
from backpack_v2.buy_ppo_model import CandidateActorCritic
from backpack_v2.buy_ppo_features import GLOBAL_V2_DIM,ACTION_DIM
from backpack_v2.buy_ppo_v3_features import GLOBAL_V3_DIM,ACTION_V3_DIM

class CompatibleInput(nn.Linear):
    def __init__(self,out):
        super().__init__(GLOBAL_V3_DIM+ACTION_V3_DIM,out)
        old=[*range(GLOBAL_V2_DIM),*range(GLOBAL_V3_DIM,GLOBAL_V3_DIM+ACTION_DIM)]
        self.register_buffer('old_columns',torch.tensor(old),persistent=False)
        self.register_buffer('new_columns',torch.tensor([i for i in range(self.in_features) if i not in set(old)]),persistent=False)
    def forward(self,x):
        # Two contributions to one linear layer, not a second network. This
        # keeps original float32 summation order exactly at zero initialization.
        return F.linear(x.index_select(-1,self.old_columns),self.weight.index_select(1,self.old_columns),self.bias)+F.linear(x.index_select(-1,self.new_columns),self.weight.index_select(1,self.new_columns))

class BuyingModelV3(CandidateActorCritic):
    def __init__(self):
        super().__init__(GLOBAL_V3_DIM,ACTION_V3_DIM,hidden=(256,128))
        self.actor[0]=CompatibleInput(256);self.critic[0]=CompatibleInput(256)
    def forward(self,global_state,candidates,mask):
        if global_state.ndim==1:global_state=global_state[None];candidates=candidates[None];mask=mask[None]
        if not torch.all(mask.any(-1)):raise ValueError('Every observation needs a legal action')
        expanded=global_state[:,None,:].expand(-1,candidates.shape[1],-1)
        logits=self.actor(torch.cat([expanded,candidates],-1)).squeeze(-1).masked_fill(~mask,-1e9)
        # Keep the old candidate reduction width as well as its input columns.
        old=candidates[:,:,:ACTION_DIM].contiguous();new=candidates[:,:,ACTION_DIM:].contiguous()
        pool=lambda a:(a*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
        value=self.critic(torch.cat([global_state,pool(old),pool(new)],-1)).squeeze(-1)
        return logits,value

@torch.no_grad()
def hot_start(state):
    model=BuyingModelV3();target=model.state_dict()
    for key,value in state.items():
        if key in ('actor.0.weight','critic.0.weight'):
            target[key].zero_();target[key][:,:GLOBAL_V2_DIM]=value[:,:GLOBAL_V2_DIM];target[key][:,GLOBAL_V3_DIM:GLOBAL_V3_DIM+ACTION_DIM]=value[:,GLOBAL_V2_DIM:]
        else:target[key].copy_(value)
    model.load_state_dict(target);return model.eval()
