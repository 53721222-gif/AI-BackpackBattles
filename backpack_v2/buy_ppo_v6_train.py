"""Outcome-only tiered terminal reward, round GAE and epoch-level PPO guard."""
from dataclasses import dataclass
import numpy as np
import torch
from torch.distributions import Categorical
from backpack_v2.buy_ppo_v4_train import Config as BaseConfig, advantages, collate, value_diagnostics


@dataclass(frozen=True)
class Config(BaseConfig):
    target_kl: float = .02


def config_at(update_number, total):
    progress = (update_number - 1) / max(1, total - 1)
    return Config(learning_rate=4e-5 + (1e-5 - 4e-5) * progress,
                  entropy_coef=.005 + (.002 - .005) * progress)


def terminal_reward(rounds, wins, hearts):
    if not 1 <= rounds <= 18 or not 0 <= wins <= rounds or not 0 <= hearts <= 5:
        raise ValueError('Invalid real terminal totals')
    if rounds == 18 and hearts > 0:
        return float(6 + hearts)
    if hearts != 0:
        raise ValueError('Terminal reward requires an actual terminal result')
    return 2. if wins >= 10 else 0. if wins >= 7 else -3.


def ratio_diagnostics(log_ratio, clip=.2):
    if not torch.isfinite(log_ratio).all():
        raise FloatingPointError('Nonfinite policy log ratio')
    ratio = log_ratio.exp()
    if not torch.isfinite(ratio).all():
        raise FloatingPointError('Nonfinite policy ratio')
    return dict(approx_kl=float((torch.expm1(log_ratio) - log_ratio).mean()),
                clipfrac=float(((ratio - 1).abs() > clip).float().mean()))


@torch.no_grad()
def policy_diagnostics(model, rows, config):
    """Evaluate the UPDATED epoch policy on every original on-policy decision."""
    totals = dict(approx_kl=0., clipfrac=0.)
    for start in range(0, len(rows), config.minibatch):
        indices = np.arange(start, min(start + config.minibatch, len(rows)))
        inputs, index, old_logp, _, _ = collate(rows, indices)
        logits, _ = model(*inputs)
        diag = ratio_diagnostics(Categorical(logits=logits).log_prob(index) - old_logp, config.clip)
        for key in totals:
            totals[key] += len(indices) * diag[key]
    return {k: v / len(rows) for k, v in totals.items()}


def update(model, optimizer, episodes, config=Config(), rng=None, critic_only=False):
    rng = rng if rng is not None else np.random.default_rng(0)
    rows = []
    for episode in episodes:
        adv, returns = advantages(episode, config)
        rows.extend(dict(t, adv=float(a), return_=float(r)) for t, a, r in zip(episode, adv, returns))
    for t in rows:
        t['return'] = t.pop('return_')
    mean = float(np.mean([t['adv'] for t in rows])); std = float(np.std([t['adv'] for t in rows]))
    for t in rows:
        t['adv'] = (t['adv'] - mean) / max(std, 1e-8)
    model.critic_only(critic_only)
    before = value_diagnostics(model, rows); logs = []; epochs = []; threshold_exceeded = False
    model.train()
    try:
        for epoch in range(config.epochs):
            order = rng.permutation(len(rows))
            for start in range(0, len(order), config.minibatch):
                inputs, index, old_logp, adv, ret = collate(rows, order[start:start + config.minibatch])
                if critic_only:
                    value = model.value_only(*inputs)
                    policy = torch.zeros((), dtype=value.dtype); entropy = torch.zeros((), dtype=value.dtype)
                else:
                    logits, value = model(*inputs); dist = Categorical(logits=logits)
                    ratio = (dist.log_prob(index) - old_logp).exp()
                    policy = -torch.minimum(ratio * adv, ratio.clamp(1 - config.clip, 1 + config.clip) * adv).mean()
                    entropy = dist.entropy().mean()
                vl = ((value - ret) ** 2).mean()
                loss = config.value_coef * vl if critic_only else policy + config.value_coef * vl - config.entropy_coef * entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite PPO loss')
                optimizer.zero_grad(set_to_none=True); loss.backward()
                norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], config.grad_clip)
                optimizer.step()
                logs.append(dict(policy=float(policy.detach()), value_loss=float(vl.detach()),
                                 entropy=float(entropy.detach()), grad_norm=float(norm)))
            diag = dict(epoch=epoch + 1, **policy_diagnostics(model, rows, config))
            epochs.append(diag)
            if not critic_only and diag['approx_kl'] > config.target_kl:
                threshold_exceeded = True
                break
        model.eval(); after = value_diagnostics(model, rows)
    finally:
        model.eval(); model.critic_only(False)
    attention_grad = lambda layer: float(layer.weight.grad.abs().sum()) if layer.weight.grad is not None else 0.
    return dict(decisions=len(rows), advantage_mean=mean, advantage_std=std, critic_only=critic_only,
                before=before, after=after, epochs=epochs, epochs_completed=len(epochs),
                kl_threshold_exceeded=threshold_exceeded,
                kl_early_stopped=threshold_exceeded and len(epochs) < config.epochs,
                approx_kl=epochs[-1]['approx_kl'], approximate_kl=epochs[-1]['approx_kl'],
                clipfrac=epochs[-1]['clipfrac'], actor_token_grad=attention_grad(model.actor_cross.items),
                critic_token_grad=attention_grad(model.critic_cross.items),
                **{k: float(np.mean([r[k] for r in logs])) for k in logs[0]})
