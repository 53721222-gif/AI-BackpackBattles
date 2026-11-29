"""Small candidate-scoring actor/critic; owns no placement-network parameters."""
import torch
from torch import nn
from torch.distributions import Categorical


class CandidateActorCritic(nn.Module):
    def __init__(self,global_dim,action_dim,hidden=64):
        super().__init__();self.global_dim=global_dim;self.action_dim=action_dim
        widths=(hidden,32) if isinstance(hidden,int) else tuple(hidden)
        if len(widths)!=2:raise ValueError('Buying actor/critic use exactly two hidden layers')
        self.widths=widths
        def mlp():return nn.Sequential(nn.Linear(global_dim+action_dim,widths[0]),nn.Tanh(),nn.Linear(widths[0],widths[1]),nn.Tanh(),nn.Linear(widths[1],1))
        self.actor=mlp();self.critic=mlp()
        for module in self.modules():
            if isinstance(module,nn.Linear):nn.init.orthogonal_(module.weight,gain=1.);nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.actor[-1].weight,gain=.01)
    def forward(self,global_state,candidates,mask):
        if global_state.ndim==1:global_state=global_state[None];candidates=candidates[None];mask=mask[None]
        if not torch.all(mask.any(-1)):raise ValueError('Every observation needs a legal action')
        expanded=global_state[:,None,:].expand(-1,candidates.shape[1],-1)
        logits=self.actor(torch.cat([expanded,candidates],-1)).squeeze(-1)
        logits=logits.masked_fill(~mask,-1e9)
        pooled=(candidates*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
        value=self.critic(torch.cat([global_state,pooled],-1)).squeeze(-1)
        return logits,value
    @torch.no_grad()
    def choose(self,g,a,mask,*,rng=None,deterministic=False):
        logits,value=self(torch.as_tensor(g,dtype=torch.float32),torch.as_tensor(a,dtype=torch.float32),torch.as_tensor(mask,dtype=torch.bool))
        dist=Categorical(logits=logits)
        index=logits.argmax(-1) if deterministic else torch.multinomial(dist.probs,1,generator=rng).squeeze(-1)
        return int(index[0]),float(dist.log_prob(index)[0]),float(value[0]),float(dist.entropy()[0])


@torch.no_grad()
def widen_buying_model(old,new_global_dim,widths=(256,128),seed=330201):
    """Replicate hidden units, divide outgoing weights; preserve the old function.

    New global columns start at zero. Zero-sum outgoing noise breaks the clone
    symmetry without changing logits/value at initialization. No placement model
    is read or modified by this function.
    """
    model=CandidateActorCritic(new_global_dim,old.action_dim,hidden=widths)
    generator=torch.Generator().manual_seed(seed)
    if new_global_dim<old.global_dim or any(n%o for n,o in zip(widths,old.widths)):
        raise ValueError('Widening requires complete replicas and appended global features')
    first=torch.arange(widths[0])%old.widths[0];second=torch.arange(widths[1])%old.widths[1]
    def noise(shape,mapping):
        result=torch.randn(shape,generator=generator)*1e-4
        for original in mapping.unique():
            columns=mapping==original;result[:,columns]-=result[:,columns].mean(1,keepdim=True)
        return result
    for source,target in ((old.actor,model.actor),(old.critic,model.critic)):
        target[0].weight.zero_();target[0].weight[:,:old.global_dim]=source[0].weight[first,:old.global_dim]
        target[0].weight[:,new_global_dim:]=source[0].weight[first,old.global_dim:];target[0].bias.copy_(source[0].bias[first])
        target[2].weight.copy_(source[2].weight[second][:,first]/(widths[0]//old.widths[0])+noise(target[2].weight.shape,first));target[2].bias.copy_(source[2].bias[second])
        target[4].weight.copy_(source[4].weight[:,second]/(widths[1]//old.widths[1])+noise(target[4].weight.shape,second));target[4].bias.copy_(source[4].bias)
    return model
