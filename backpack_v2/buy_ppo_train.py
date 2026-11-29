"""Clipped PPO for the buying MLP only; complete real-life episodes, win-only rewards."""
from dataclasses import dataclass,asdict
import numpy as np
import torch
from torch.distributions import Categorical


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = 1.
    gae_lambda: float = .98
    learning_rate: float = .0003
    clip: float = .2
    entropy_coef: float = .02
    value_coef: float = .5
    epochs: int = 4
    minibatch: int = 256
    grad_clip: float = .5


def advantages(episode,config=PPOConfig()):
    """No reward transformations. Zero bootstrap only at a true absorbing terminal."""
    if not episode or not episode[-1]['done']:raise ValueError('PPO needs a complete real episode')
    if any(t['reward'] not in (0.,1.) for t in episode):raise ValueError('Only actual battle wins can reward PPO')
    values=np.asarray([t['value'] for t in episode],dtype=np.float32)
    adv=np.zeros(len(episode),dtype=np.float32);carry=0.
    for i in range(len(episode)-1,-1,-1):
        continuation=not episode[i]['done'];following=values[i+1] if i+1<len(episode) else 0.
        delta=episode[i]['reward']+config.gamma*following*continuation-values[i]
        carry=delta+config.gamma*config.gae_lambda*continuation*carry;adv[i]=carry
    return adv,adv+values


def collate(rows,indices):
    chosen=[rows[int(i)] for i in indices];n=max(len(t['a']) for t in chosen)
    a=np.zeros((len(chosen),n,chosen[0]['a'].shape[1]),np.float32);mask=np.zeros((len(chosen),n),bool)
    for i,t in enumerate(chosen):a[i,:len(t['a'])]=t['a'];mask[i,:len(t['mask'])]=t['mask']
    return (torch.from_numpy(np.stack([t['g'] for t in chosen])),torch.from_numpy(a),torch.from_numpy(mask),
        torch.tensor([t['index'] for t in chosen]),torch.tensor([t['logp'] for t in chosen]),
        torch.tensor([t['adv'] for t in chosen]),torch.tensor([t['return'] for t in chosen]))


def update(model,optimizer,episodes,config=PPOConfig(),rng=None):
    """Variable candidate counts are padded and masked; placement networks never enter here."""
    rng=rng or np.random.default_rng(0);rows=[]
    for episode in episodes:
        adv,returns=advantages(episode,config)
        rows.extend(dict(t,adv=float(a),return_=float(r)) for t,a,r in zip(episode,adv,returns))
    for t in rows:t['return']=t.pop('return_')
    mean=np.mean([t['adv'] for t in rows]);std=np.std([t['adv'] for t in rows])
    for t in rows:t['adv']=(t['adv']-mean)/max(std,1e-8)
    logs=[];model.train()
    for epoch in range(config.epochs):
        order=rng.permutation(len(rows))
        for start in range(0,len(order),config.minibatch):
            g,a,mask,index,old_logp,adv,ret=collate(rows,order[start:start+config.minibatch])
            logits,value=model(g,a,mask);dist=Categorical(logits=logits);new_logp=dist.log_prob(index)
            ratio=(new_logp-old_logp).exp()
            policy=-torch.minimum(ratio*adv,ratio.clamp(1-config.clip,1+config.clip)*adv).mean()
            value_loss=((value-ret)**2).mean()
            # Entropy is an optimizer regularizer, never an environment reward.
            entropy=dist.entropy().mean();loss=policy+config.value_coef*value_loss-config.entropy_coef*entropy
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite buying PPO loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config.grad_clip);optimizer.step()
            logs.append(dict(loss=float(loss.detach()),policy=float(policy.detach()),value_loss=float(value_loss.detach()),entropy=float(entropy.detach()),
                approximate_kl=float(((ratio-1)-(new_logp-old_logp)).mean().detach()),clip_fraction=float(((ratio-1).abs()>config.clip).float().mean()),grad_norm=float(norm)))
    model.eval()
    return dict(decisions=len(rows),advantage_mean=float(mean),advantage_std=float(std),**{key:float(np.mean([r[key] for r in logs])) for key in logs[0]})
