"""Round-aware PPO and explicit terminal results. No shopping process rewards."""
from dataclasses import dataclass
import numpy as np
import torch
from torch.distributions import Categorical
from backpack_v2.buy_ppo_train import PPOConfig

@dataclass(frozen=True)
class Config(PPOConfig):
    gae_lambda: float=.95 # Legacy metadata field; recurrence uses the two explicit lambdas.
    lambda_intra: float=1.
    lambda_round: float=.95
    minibatch: int=256

def config_at(update,total):
    progress=(update-1)/max(1,total-1)
    return Config(learning_rate=1.2e-4+(2.5e-5-1.2e-4)*progress,entropy_coef=.012+(.003-.012)*progress)

def terminal_reward(rounds,wins,hearts):
    if not 1<=rounds<=18 or not 0<=wins<=rounds or not 0<=hearts<=5:raise ValueError("Invalid real run totals")
    if rounds==18 and hearts>0:return float(6+hearts)
    if hearts==0:return -4. if wins<10 else 0.
    raise ValueError('Rank reward needs a real terminal result')

def advantages(episode,config=Config()):
    if not episode or not episode[-1]['done'] or any(t['done'] for t in episode[:-1]):raise ValueError('Complete absorbing episodes only')
    values=np.asarray([t['value'] for t in episode],np.float32);adv=np.zeros(len(episode),np.float32);carry=0.
    for i in range(len(episode)-1,-1,-1):
        t=episode[i];cont=not t['done'];following=values[i+1] if cont else 0.
        lam=config.lambda_intra if cont and t['round']==episode[i+1]['round'] else config.lambda_round
        carry=t['reward']+config.gamma*following*cont-values[i]+config.gamma*lam*cont*carry;adv[i]=carry
    return adv,adv+values

def collate(rows,indices):
    chosen=[rows[int(i)] for i in indices];n=max(len(t['a']) for t in chosen);m=max(len(t['tokens']) for t in chosen)
    a=np.zeros((len(chosen),n,chosen[0]['a'].shape[1]),np.float32);mask=np.zeros((len(chosen),n),bool)
    tokens=np.zeros((len(chosen),m,chosen[0]['tokens'].shape[1]),np.float32);tm=np.zeros((len(chosen),m),bool)
    for i,t in enumerate(chosen):a[i,:len(t['a'])]=t['a'];mask[i,:len(t['mask'])]=t['mask'];tokens[i,:len(t['tokens'])]=t['tokens'];tm[i,:len(t['token_mask'])]=t['token_mask']
    inputs=[torch.from_numpy(x) for x in (np.stack([t['g'] for t in chosen]),a,mask,tokens,tm)]
    return inputs,*[torch.tensor([t[k] for t in chosen]) for k in ('index','logp','adv','return')]

def value_diagnostics(model,rows):
    pred=[];target=[]
    with torch.no_grad():
        for start in range(0,len(rows),256):
            inputs,index,logp,adv,ret=collate(rows,np.arange(start,min(start+256,len(rows))));value=model.value_only(*inputs);pred.extend(value.tolist());target.extend(ret.tolist())
    p=np.asarray(pred);y=np.asarray(target);variance=float(np.var(y))
    return dict(value_loss=float(np.mean((p-y)**2)),explained_variance=float(1-np.var(y-p)/variance) if variance>1e-12 else None)

def update(model,optimizer,episodes,config=Config(),rng=None,critic_only=False):
    rng=rng or np.random.default_rng(0);rows=[]
    for episode in episodes:
        adv,returns=advantages(episode,config);rows.extend(dict(t,adv=float(a),return_=float(r)) for t,a,r in zip(episode,adv,returns))
    for t in rows:t['return']=t.pop('return_')
    mean=np.mean([t['adv'] for t in rows]);std=np.std([t['adv'] for t in rows])
    for t in rows:t['adv']=(t['adv']-mean)/max(std,1e-8)
    model.critic_only(critic_only);before=value_diagnostics(model,rows);logs=[];model.train()
    for epoch in range(config.epochs):
        order=rng.permutation(len(rows))
        for start in range(0,len(order),config.minibatch):
            inputs,index,old_logp,adv,ret=collate(rows,order[start:start+config.minibatch]);logits,value=model(*inputs);dist=Categorical(logits=logits);new_logp=dist.log_prob(index);ratio=(new_logp-old_logp).exp()
            policy=-torch.minimum(ratio*adv,ratio.clamp(1-config.clip,1+config.clip)*adv).mean();vl=((value-ret)**2).mean();entropy=dist.entropy().mean()
            loss=config.value_coef*vl if critic_only else policy+config.value_coef*vl-config.entropy_coef*entropy
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite PPO loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],config.grad_clip);optimizer.step()
            logs.append(dict(policy=float(policy.detach()),value_loss=float(vl.detach()),entropy=float(entropy.detach()),grad_norm=float(norm),approximate_kl=float(((ratio-1)-(new_logp-old_logp)).mean().detach())))
    model.eval();after=value_diagnostics(model,rows);model.critic_only(False)
    attention_grad=lambda layer:float(layer.weight.grad.abs().sum()) if layer.weight.grad is not None else 0.
    return dict(decisions=len(rows),advantage_mean=float(mean),advantage_std=float(std),critic_only=critic_only,before=before,after=after,actor_token_grad=attention_grad(model.actor_cross.items),critic_token_grad=attention_grad(model.critic_cross.items),**{k:float(np.mean([r[k] for r in logs])) for k in logs[0]})
