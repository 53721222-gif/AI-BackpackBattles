"""Anti-Collapse PPO v7: Dual-Potential PBRS, Annealed BC Anchor KL, and R8 Uniform Subclass KL."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import torch
from torch.distributions import Categorical
import torch.nn.functional as F

from backpack_v2.buy_ppo_features import KINDS
from backpack_v2.buy_ppo_v4_train import Config as BaseConfig, collate, value_diagnostics
from backpack_v2.buy_ppo_v6_train import policy_diagnostics, ratio_diagnostics, terminal_reward

_BUY_KIND_IDX = KINDS.index("buy")


@dataclass(frozen=True)
class ConfigV7(BaseConfig):
    target_kl: float = 0.02
    alpha_shape: float = 1.50  # PBRS weight (annealed 1.50 -> 0.25)
    beta_bc: float = 0.020     # Normal-turn BC anchor KL (annealed 0.020 -> 0.001)
    beta_r8: float = 0.060     # R8 subclass uniform KL (annealed 0.060 -> 0.005)


def config_at(update_number: int, total: int) -> ConfigV7:
    progress = (update_number - 1) / max(1, total - 1)
    return ConfigV7(
        learning_rate=4e-5 + (1e-5 - 4e-5) * progress,
        entropy_coef=0.005 + (0.002 - 0.005) * progress,
        alpha_shape=1.50 + (0.25 - 1.50) * progress,
        beta_bc=0.020 + (0.001 - 0.020) * progress,
        beta_r8=0.060 + (0.005 - 0.060) * progress,
    )


def advantages_v7(episode, config: ConfigV7 = ConfigV7()):
    if not episode or not episode[-1]["done"] or any(t["done"] for t in episode[:-1]):
        raise ValueError("Complete absorbing episodes only")
    values = np.asarray([t["value"] for t in episode], np.float32)
    adv = np.zeros(len(episode), np.float32)
    carry = 0.0
    for i in range(len(episode) - 1, -1, -1):
        t = episode[i]
        cont = not t["done"]
        following = values[i + 1] if cont else 0.0
        lam = config.lambda_intra if cont and t["round"] == episode[i + 1]["round"] else config.lambda_round
        r_eff = float(t["reward"]) + config.alpha_shape * float(t.get("shaping_reward", 0.0))
        carry = r_eff + config.gamma * following * cont - values[i] + config.gamma * lam * cont * carry
        adv[i] = carry
    return adv, adv + values


def _collate_v7(rows, indices):
    inputs, index, old_logp, adv, ret = collate(rows, indices)
    is_sub = torch.tensor([bool(rows[int(i)].get("is_subclass", False)) for i in indices], dtype=torch.bool)
    return inputs, index, old_logp, adv, ret, is_sub


def _anchor_kl_terms(logits, inputs, anchor_model, is_sub):
    """Compute forward KL(anchor || theta) on normal turns and KL(uniform_buy || theta) on R8 subclass turns."""
    mask = inputs[2]
    cand = inputs[1]
    logp_theta = F.log_softmax(logits, dim=-1)

    kl_bc = torch.zeros((), dtype=logits.dtype, device=logits.device)
    if anchor_model is not None and (~is_sub).any():
        with torch.no_grad():
            anchor_logits, _ = anchor_model(*inputs)
            p_anc = F.softmax(anchor_logits, dim=-1)
            logp_anc = F.log_softmax(anchor_logits, dim=-1)
        kl_per = (p_anc * (logp_anc - logp_theta)).masked_fill(~mask, 0.0).sum(-1)
        kl_bc = kl_per[~is_sub].mean()

    kl_r8 = torch.zeros((), dtype=logits.dtype, device=logits.device)
    if is_sub.any():
        sub_buy_mask = mask & (cand[:, :, _BUY_KIND_IDX] > 0.5)
        has_buy = sub_buy_mask.any(dim=-1) & is_sub
        if has_buy.any():
            n_legal = sub_buy_mask[has_buy].float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            u_sub = sub_buy_mask[has_buy].float() / n_legal
            ce_r8 = -(u_sub * logp_theta[has_buy]).masked_fill(~sub_buy_mask[has_buy], 0.0).sum(dim=-1)
            kl_r8 = (ce_r8 - torch.log(n_legal.squeeze(-1))).mean()

    return kl_bc, kl_r8


def update(
    model,
    optimizer,
    episodes,
    config: ConfigV7 = ConfigV7(),
    rng=None,
    critic_only: bool = False,
    anchor_model=None,
):
    rng = rng if rng is not None else np.random.default_rng(0)
    rows = []
    for episode in episodes:
        adv, returns = advantages_v7(episode, config)
        rows.extend(dict(t, adv=float(a), return_=float(r)) for t, a, r in zip(episode, adv, returns))
    for t in rows:
        t["return"] = t.pop("return_")
    mean = float(np.mean([t["adv"] for t in rows]))
    std = float(np.std([t["adv"] for t in rows]))
    for t in rows:
        t["adv"] = (t["adv"] - mean) / max(std, 1e-8)

    model.critic_only(critic_only)
    if anchor_model is not None:
        anchor_model.eval()
    before = value_diagnostics(model, rows)
    logs = []
    epochs = []
    threshold_exceeded = False
    model.train()
    try:
        for epoch in range(config.epochs):
            order = rng.permutation(len(rows))
            for start in range(0, len(order), config.minibatch):
                inputs, index, old_logp, adv, ret, is_sub = _collate_v7(
                    rows, order[start : start + config.minibatch]
                )
                if critic_only:
                    value = model.value_only(*inputs)
                    policy = torch.zeros((), dtype=value.dtype)
                    entropy = torch.zeros((), dtype=value.dtype)
                    kl_bc = torch.zeros((), dtype=value.dtype)
                    kl_r8 = torch.zeros((), dtype=value.dtype)
                else:
                    logits, value = model(*inputs)
                    dist = Categorical(logits=logits)
                    ratio = (dist.log_prob(index) - old_logp).exp()
                    policy = -torch.minimum(
                        ratio * adv, ratio.clamp(1.0 - config.clip, 1.0 + config.clip) * adv
                    ).mean()
                    entropy = dist.entropy().mean()
                    kl_bc, kl_r8 = _anchor_kl_terms(logits, inputs, anchor_model, is_sub)
                vl = ((value - ret) ** 2).mean()
                loss = (
                    config.value_coef * vl
                    if critic_only
                    else policy
                    + config.value_coef * vl
                    - config.entropy_coef * entropy
                    + config.beta_bc * kl_bc
                    + config.beta_r8 * kl_r8
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite PPO v7 loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], config.grad_clip
                )
                optimizer.step()
                logs.append(
                    dict(
                        policy=float(policy.detach()),
                        value_loss=float(vl.detach()),
                        entropy=float(entropy.detach()),
                        kl_bc=float(kl_bc.detach()),
                        kl_r8=float(kl_r8.detach()),
                        grad_norm=float(norm),
                    )
                )
            diag = dict(epoch=epoch + 1, **policy_diagnostics(model, rows, config))
            epochs.append(diag)
            if not critic_only and diag["approx_kl"] > config.target_kl:
                threshold_exceeded = True
                break
        model.eval()
        after = value_diagnostics(model, rows)
    finally:
        model.eval()
        model.critic_only(False)

    attention_grad = lambda layer: float(layer.weight.grad.abs().sum()) if layer.weight.grad is not None else 0.0
    return dict(
        decisions=len(rows),
        advantage_mean=mean,
        advantage_std=std,
        critic_only=critic_only,
        before=before,
        after=after,
        epochs=epochs,
        epochs_completed=len(epochs),
        kl_threshold_exceeded=threshold_exceeded,
        kl_early_stopped=threshold_exceeded and len(epochs) < config.epochs,
        approx_kl=epochs[-1]["approx_kl"],
        approximate_kl=epochs[-1]["approx_kl"],
        clipfrac=epochs[-1]["clipfrac"],
        actor_token_grad=attention_grad(model.actor_cross.items),
        critic_token_grad=attention_grad(model.critic_cross.items),
        **{k: float(np.mean([r[k] for r in logs])) for k in logs[0]},
    )
