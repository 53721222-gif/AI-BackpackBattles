"""NJU TavernAgent-Inspired Bronze -> Silver -> Gold -> Platinum -> Diamond -> Master+ Ranked Ladder PPO
for Backpack Battles 1.1.10 Reaper Shop-Buying AI (BuyTransformerV1 + BatchDirectPlacer + v0.7.6).

Zero hardcoding. Strictly isolated train vs unseen dev/heldout opponent banks.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from backpack_v3 import ROOT
from backpack_v3.affinity_placer import FastAffinityPlacer
from backpack_v3.batch_direct import BatchDirectPlacer
from backpack_v3.buy.buy_model import BuyTransformerV1, ShopEncoder, collate_shop_obs
from backpack_v3.buy.vec_env import LADDER_TIERS, LadderOpponentBank, VecReaperShopEnv
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.model import V5SurrogateScorer
from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy

PROMO_WIN_GATES = {
    0: 10.5,  # Bronze -> Silver
    1: 10.2,  # Silver -> Gold
    2: 9.8,   # Gold -> Platinum
    3: 9.4,   # Platinum -> Diamond
    4: 9.0,   # Diamond -> Master+
    5: 99.0,  # Master+ (top tier)
}

STAGE_MAX_ITERS = {
    0: 18,  # Bronze
    1: 15,  # Silver
    2: 15,  # Gold
    3: 15,  # Platinum
    4: 18,  # Diamond
    5: 35,  # Master+
}


def _subclass_entropy(sub_counts: Counter) -> Tuple[float, str]:
    valid = {k: v for k, v in sub_counts.items() if k and k != "None"}
    tot = sum(valid.values())
    if tot == 0:
        return 0.0, "{}"
    probs = [v / tot for v in valid.values()]
    ent = -sum(p * math.log(max(p, 1e-12)) for p in probs)
    short = ", ".join(f"{k[:6]}:{100*v/tot:.0f}%" for k, v in sorted(valid.items(), key=lambda x: -x[1]))
    return ent, "{" + short + "}"


@torch.no_grad()
def evaluate_policy_on_tier(
    model: BuyTransformerV1,
    placer: BatchDirectPlacer,
    dev_bank: LadderOpponentBank,
    tier_idx: int,
    *,
    n_games: int = 64,
    temperature: float = 0.0,
    k_per_state: int = 6,
    lns_waves: int = 1,
    repairs_per_wave: int = 4,
    seed: int = 77777,
    device: torch.device = torch.device("cuda"),
) -> dict:
    """Evaluate policy on unseen dev opponents for exact tier_idx at given sampling temperature."""
    model.eval()
    eval_env = VecReaperShopEnv(
        n_envs=n_games,
        placer=placer,
        opp_bank=dev_bank,
        tier_idx=tier_idx,
        prior_mix=0.0,  # Pure exact tier evaluation!
        k_per_state=k_per_state,
        lns_waves=lns_waves,
        repairs_per_wave=repairs_per_wave,
        aux_fights=1,
        alpha_pbrs=0.0,
        base_seed=seed,
    )
    done_flags = [False] * n_games
    completed: List[dict] = []

    while len(completed) < n_games:
        alive_idx = [i for i in range(n_games) if not done_flags[i]]
        if not alive_idx:
            break
        in_shop = list(alive_idx)
        while in_shop:
            obs_list = [eval_env.encode_env(i) for i in in_shop]
            batch = collate_shop_obs(obs_list, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, _, _, _ = model(batch)
            logits_f = logits.float()
            if temperature <= 1e-4:
                actions = logits_f.argmax(dim=-1).cpu().tolist()
            else:
                probs = F.softmax(logits_f / float(temperature), dim=-1)
                actions = torch.multinomial(probs, num_samples=1).squeeze(-1).cpu().tolist()

            still_shopping = []
            for ei, act in zip(in_shop, actions):
                ended = eval_env.step_shop_action(ei, int(act))
                if not ended:
                    still_shopping.append(ei)
            in_shop = still_shopping

        round_res, comp_eps, _ = eval_env.resolve_combat_batch(alive_idx)
        for ei in alive_idx:
            if round_res[ei]["done"]:
                done_flags[ei] = True
        completed.extend(comp_eps)

    wins = [e["total_wins"] for e in completed[:n_games]]
    c10 = [e["cleared_10"] for e in completed[:n_games]]
    w15 = [e["wins_15plus"] for e in completed[:n_games]]
    subs = Counter(e["subclass"] for e in completed[:n_games])
    c_req = sum(e["craft_req"] for e in completed[:n_games])
    c_sat = sum(e["craft_sat"] for e in completed[:n_games])
    smod = sum(e["shop_mod_toggles"] for e in completed[:n_games])
    sub_ent, sub_str = _subclass_entropy(subs)
    return {
        "n_games": len(wins),
        "avg_wins": float(np.mean(wins)),
        "clear_10_pct": 100.0 * float(np.mean(c10)),
        "wins_15_pct": 100.0 * float(np.mean(w15)),
        "sub_entropy": sub_ent,
        "sub_str": sub_str,
        "craft_req": c_req,
        "craft_sat": c_sat,
        "craft_exec_pct": 100.0 * c_sat / max(c_req, 1),
        "shop_mod_per_game": float(smod) / max(len(wins), 1),
    }


def collect_rollout(
    vec_env: VecReaperShopEnv,
    model: BuyTransformerV1,
    n_rounds: int,
    device: torch.device,
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.995,
) -> Tuple[Dict[str, torch.Tensor], List[dict], dict]:
    """Collect `n_rounds` synchronized combat rounds across all N parallel envs with exact multi-step GAE."""
    model.eval()
    N = vec_env.n_envs
    # Per-env trajectories: list of transition dicts
    trajs: List[List[dict]] = [[] for _ in range(N)]
    ep_start_idx = [0] * N  # index in trajs[i] where current episode started
    completed_eps: List[dict] = []

    t_pol = 0.0
    t_shop = 0.0
    t_place = 0.0
    t_adopt = 0.0
    t_sim = 0.0
    t_settle = 0.0
    t_wall0 = time.perf_counter()

    for _r in range(n_rounds):
        round_start_idx = [len(trajs[i]) for i in range(N)]
        in_shop = list(range(N))

        while in_shop:
            t0 = time.perf_counter()
            obs_list = [vec_env.encode_env(i) for i in in_shop]
            t_shop += time.perf_counter() - t0

            t0 = time.perf_counter()
            batch = collate_shop_obs(obs_list, device=device)
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits, values, _, _ = model(batch)
                logits_f = logits.float()
                log_probs_all = F.log_softmax(logits_f, dim=-1)
                probs = log_probs_all.exp()
                actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
                act_logp = log_probs_all.gather(1, actions.unsqueeze(1)).squeeze(1)

            act_cpu = actions.cpu().tolist()
            logp_cpu = act_logp.cpu().tolist()
            val_cpu = values.float().cpu().tolist()
            t_pol += time.perf_counter() - t0

            t0 = time.perf_counter()
            still_shopping = []
            for j, ei in enumerate(in_shop):
                act_i = int(act_cpu[j])
                trajs[ei].append({
                    "obs": obs_list[j],
                    "action": act_i,
                    "logp": float(logp_cpu[j]),
                    "value": float(val_cpu[j]),
                    "reward": 0.0,
                    "done": False,
                    "wr_aux": 0.5,
                    "final_wins": -1.0,
                })
                ended = vec_env.step_shop_action(ei, act_i)
                if not ended:
                    still_shopping.append(ei)
            t_shop += time.perf_counter() - t0
            in_shop = still_shopping

        # All N envs hit END_SHOP -> batch place + v0.7.6 combat + settle!
        round_res, comp_eps, tm = vec_env.resolve_combat_batch(list(range(N)))
        t_place += tm["place_s"]
        t_adopt += tm["adopt_s"]
        t_sim += tm["sim_s"]
        t_settle += tm["settle_s"]
        completed_eps.extend(comp_eps)

        for ei in range(N):
            rr = round_res[ei]
            last_t = trajs[ei][-1]
            last_t["reward"] = float(rr["reward"])
            last_t["done"] = bool(rr["done"])
            # Backfill round's exact 5-fight wr_aux onto all decisions of this round
            for ti in range(round_start_idx[ei], len(trajs[ei])):
                trajs[ei][ti]["wr_aux"] = float(rr["wr_aux"])
            if rr["done"]:
                fw = float(rr["final_wins_if_done"])
                for ti in range(ep_start_idx[ei], len(trajs[ei])):
                    trajs[ei][ti]["final_wins"] = fw
                ep_start_idx[ei] = len(trajs[ei])

    # Bootstrap final values for incomplete episodes at rollout boundary
    next_obs_list = [vec_env.encode_env(i) for i in range(N)]
    next_batch = collate_shop_obs(next_obs_list, device=device)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, next_vals, _, _ = model(next_batch)
    next_vals_cpu = next_vals.float().cpu().tolist()

    # Compute exact GAE per env trajectory and flatten
    flat_obs = []
    flat_act = []
    flat_logp = []
    flat_val = []
    flat_adv = []
    flat_ret = []
    flat_wr = []
    flat_fw = []
    flat_fw_mask = []

    for ei in range(N):
        tr = trajs[ei]
        T = len(tr)
        adv = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            if tr[t]["done"]:
                next_v = 0.0
                mask = 0.0
            elif t == T - 1:
                next_v = float(next_vals_cpu[ei])
                mask = 1.0
            else:
                next_v = float(tr[t + 1]["value"])
                mask = 1.0
            delta = float(tr[t]["reward"]) + gamma * next_v * mask - float(tr[t]["value"])
            gae = delta + gamma * gae_lambda * mask * gae
            adv[t] = gae

        for t in range(T):
            flat_obs.append(tr[t]["obs"])
            flat_act.append(tr[t]["action"])
            flat_logp.append(tr[t]["logp"])
            flat_val.append(tr[t]["value"])
            flat_adv.append(float(adv[t]))
            flat_ret.append(float(adv[t]) + float(tr[t]["value"]))
            flat_wr.append(tr[t]["wr_aux"])
            fw = tr[t]["final_wins"]
            flat_fw.append(max(0.0, fw))
            flat_fw_mask.append(1.0 if fw >= 0.0 else 0.0)

    obs_keys = list(flat_obs[0].keys())
    rollout = {k: torch.from_numpy(np.stack([o[k] for o in flat_obs], axis=0)) for k in obs_keys}
    rollout["action"] = torch.tensor(flat_act, dtype=torch.long)
    rollout["old_logp"] = torch.tensor(flat_logp, dtype=torch.float32)
    rollout["old_val"] = torch.tensor(flat_val, dtype=torch.float32)
    rollout["adv"] = torch.tensor(flat_adv, dtype=torch.float32)
    rollout["ret"] = torch.tensor(flat_ret, dtype=torch.float32)
    rollout["wr_aux"] = torch.tensor(flat_wr, dtype=torch.float32)
    rollout["final_wins"] = torch.tensor(flat_fw, dtype=torch.float32)
    rollout["fw_mask"] = torch.tensor(flat_fw_mask, dtype=torch.float32)

    wall = time.perf_counter() - t_wall0
    tot_rounds = N * n_rounds
    tot_dec = len(flat_act)
    perf = {
        "wall_s": wall,
        "tot_rounds": tot_rounds,
        "tot_decisions": tot_dec,
        "rounds_per_s": tot_rounds / max(wall, 1e-6),
        "decisions_per_s": tot_dec / max(wall, 1e-6),
        "place_ms_per_board": 1000.0 * t_place / max(tot_rounds, 1),
        "sim_ms_per_round": 1000.0 * t_sim / max(tot_rounds, 1),
        "pol_s": t_pol,
        "shop_s": t_shop,
        "place_s": t_place,
        "adopt_s": t_adopt,
        "sim_s": t_sim,
        "settle_s": t_settle,
    }
    return rollout, completed_eps, perf


def ppo_update(
    model: BuyTransformerV1,
    anchor_model: Optional[BuyTransformerV1],
    optimizer: torch.optim.Optimizer,
    rollout: Dict[str, torch.Tensor],
    device: torch.device,
    *,
    minibatch_size: int = 2048,
    ppo_epochs: int = 2,
    clip_eps: float = 0.2,
    target_kl: float = 0.035,
    ent_coef: float = 0.004,
    kl_anchor_coef: float = 0.05,
    vf_coef: float = 0.5,
    aux_wr_coef: float = 0.25,
    aux_fw_coef: float = 0.08,
    max_grad_norm: float = 0.5,
) -> dict:
    model.train()
    if anchor_model is not None:
        anchor_model.eval()

    obs_keys = [
        "global_x", "offer_ids", "offer_meta", "owned_ids", "owned_meta",
        "craft_fused_ids", "craft_center_ids", "craft_meta", "pad_mask", "action_mask",
    ]
    M = rollout["action"].shape[0]
    adv = rollout["adv"]
    adv = (adv - adv.mean()) / (adv.std().clamp(min=1e-6))

    pol_losses, val_losses, ents, kls, anchor_kls, clip_fracs = [], [], [], [], [], []
    stopped_early = False

    for ep in range(ppo_epochs):
        perm = torch.randperm(M)
        ep_kls = []
        for start in range(0, M, minibatch_size):
            idx = perm[start : start + minibatch_size]
            if idx.shape[0] < 64:
                continue
            batch = {k: rollout[k][idx].to(device, non_blocking=True) for k in obs_keys}
            act = rollout["action"][idx].to(device, non_blocking=True)
            old_logp = rollout["old_logp"][idx].to(device, non_blocking=True)
            old_val = rollout["old_val"][idx].to(device, non_blocking=True)
            mb_adv = adv[idx].to(device, non_blocking=True)
            mb_ret = rollout["ret"][idx].to(device, non_blocking=True)
            mb_wr = rollout["wr_aux"][idx].to(device, non_blocking=True)
            mb_fw = rollout["final_wins"][idx].to(device, non_blocking=True)
            mb_fw_m = rollout["fw_mask"][idx].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, val_pred, wr_logit, fw_pred = model(batch)
                logits_f = logits.float()
                log_p = F.log_softmax(logits_f, dim=-1)
                p = log_p.exp()
                new_logp = log_p.gather(1, act.unsqueeze(1)).squeeze(1)

                log_ratio = (new_logp - old_logp).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()
                surr1 = ratio * mb_adv
                surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
                pol_loss = -torch.min(surr1, surr2).mean()

                # Entropy over legal actions only
                legal_f = batch["action_mask"].float()
                ent = -(p * log_p * legal_f).sum(dim=-1).mean()

                # Clipped value loss
                val_f = val_pred.float()
                val_clipped = old_val + (val_f - old_val).clamp(-1.0, 1.0)
                v_loss = 0.5 * torch.max((val_f - mb_ret).pow(2), (val_clipped - mb_ret).pow(2)).mean()

                # Auxiliary heads (NJU TavernAgent representation booster)
                wr_loss = F.binary_cross_entropy_with_logits(wr_logit.float(), mb_wr)
                fw_diff = F.smooth_l1_loss(fw_pred.float(), mb_fw, reduction="none")
                fw_loss = (fw_diff * mb_fw_m).sum() / mb_fw_m.sum().clamp(min=1.0)

                # Stage-start KL anchor penalty (prevents collapse on rank promotion & preserves multi-build diversity)
                anch_kl_val = 0.0
                kl_loss = torch.tensor(0.0, device=device)
                if anchor_model is not None and kl_anchor_coef > 1e-6:
                    with torch.no_grad():
                        a_logits, _, _, _ = anchor_model(batch)
                        a_log_p = F.log_softmax(a_logits.float(), dim=-1)
                    kl_vec = (p * (log_p - a_log_p) * legal_f).sum(dim=-1).clamp(min=0.0)
                    kl_loss = kl_vec.mean()
                    anch_kl_val = float(kl_loss.item())

                loss = (
                    pol_loss
                    + vf_coef * v_loss
                    - ent_coef * ent
                    + aux_wr_coef * wr_loss
                    + aux_fw_coef * fw_loss
                    + kl_anchor_coef * kl_loss
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                cfrac = float(((ratio - 1.0).abs() > clip_eps).float().mean().item())
            pol_losses.append(float(pol_loss.item()))
            val_losses.append(float(v_loss.item()))
            ents.append(float(ent.item()))
            kls.append(approx_kl)
            ep_kls.append(approx_kl)
            anchor_kls.append(anch_kl_val)
            clip_fracs.append(cfrac)

        if ep_kls and float(np.mean(ep_kls)) > 1.5 * target_kl:
            stopped_early = True
            break

    return {
        "pol_loss": float(np.mean(pol_losses)) if pol_losses else 0.0,
        "val_loss": float(np.mean(val_losses)) if val_losses else 0.0,
        "entropy": float(np.mean(ents)) if ents else 0.0,
        "approx_kl": float(np.mean(kls)) if kls else 0.0,
        "anchor_kl": float(np.mean(anchor_kls)) if anchor_kls else 0.0,
        "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        "stopped_early": stopped_early,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=str(ROOT / "output" / "backpack_v3" / "buy" / "checkpoints" / "buy_reaper_bc.pt"))
    ap.add_argument("--out-dir", default=str(ROOT / "output" / "backpack_v3" / "buy" / "checkpoints" / "ladder_v1"))
    ap.add_argument("--spatial-pol", default=str(ROOT / "output" / "backpack_v3" / "checkpoints" / "spatial_policy_v5_fast.pt"))
    ap.add_argument("--surrogate", default=str(ROOT / "output" / "backpack_v3" / "checkpoints" / "v5_r5_best.pt"))
    ap.add_argument("--affinity", default=str(ROOT / "output" / "backpack_v3" / "checkpoints" / "affinity_r5_best.pt"))
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--rounds-per-iter", type=int, default=40)
    ap.add_argument("--total-iters", type=int, default=60)
    ap.add_argument("--start-iter", type=int, default=1)
    ap.add_argument("--start-tier", type=int, default=0)
    ap.add_argument("--start-stage-iter", type=int, default=0)
    ap.add_argument("--k-per-state", type=int, default=6)
    ap.add_argument("--lns-waves", type=int, default=1)
    ap.add_argument("--repairs-per-wave", type=int, default=4)
    ap.add_argument("--aux-fights", type=int, default=5)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--ent-coef", type=float, default=0.004)
    ap.add_argument("--kl-anchor-init", type=float, default=0.06)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--eval-games", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    # Load Placement AI (prefer spatial_policy_v5_fast.pt, fallback to r5 if missing)
    cat = get_catalog_v3()
    pol_path = Path(args.spatial_pol)
    if not pol_path.exists():
        pol_path = ROOT / "output" / "backpack_v3" / "checkpoints" / "spatial_policy_v5_r5.pt"
    print(f"[PPO] Loading Placement AI: pol={pol_path.name} | surr={Path(args.surrogate).name} | aff={Path(args.affinity).name}")
    pm, pd, _ = load_spatial_policy(pol_path)
    pol = SpatialPolicyRunner(pm, pd, cat)
    aff = FastAffinityPlacer.from_checkpoint(Path(args.affinity), cat=cat, use_causal_physics=True)
    surr = V5SurrogateScorer.from_checkpoints([Path(p.strip()) for p in args.surrogate.split(",") if p.strip()], cat=cat)
    placer = BatchDirectPlacer(pol, surr, aff, cat=cat, chunk_b=64)

    # Load Ladder Opponent Banks (train & unseen dev)
    train_bank = LadderOpponentBank("train")
    dev_bank = LadderOpponentBank("dev")

    # Initialize BuyTransformerV1 from BC warm-start checkpoint
    encoder = ShopEncoder("Reaper", cat=cat)
    ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {"d_model": 256, "n_heads": 8, "n_layers": 6})
    model = BuyTransformerV1(
        encoder.cat.n_items,
        encoder.feat_table,
        d_model=int(cfg.get("d_model", 256)),
        n_heads=int(cfg.get("n_heads", 8)),
        n_layers=int(cfg.get("n_layers", 6)),
        d_ff=int(cfg.get("d_model", 256)) * 4,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    anchor_model = copy.deepcopy(model).to(device)
    anchor_model.eval()
    print(f"[PPO] Loaded BuyTransformerV1 from {args.init} | params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    # Build 64-way vectorized Reaper ShopEnv starting at Bronze (tier_idx = start_tier)
    cur_tier = int(args.start_tier)
    stage_iter = int(args.start_stage_iter)
    vec_env = VecReaperShopEnv(
        n_envs=args.n_envs,
        placer=placer,
        opp_bank=train_bank,
        tier_idx=cur_tier,
        prior_mix=0.15,
        k_per_state=args.k_per_state,
        lns_waves=args.lns_waves,
        repairs_per_wave=args.repairs_per_wave,
        aux_fights=args.aux_fights,
        alpha_pbrs=0.14 if cur_tier <= 1 else (0.06 if cur_tier <= 3 else 0.0),
        base_seed=args.seed,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_by_tier: Dict[int, float] = {}

    # Iter 0 baseline eval on unseen dev Bronze (or start_tier)
    ev0_g = evaluate_policy_on_tier(
        model, placer, dev_bank, cur_tier, n_games=args.eval_games, temperature=0.0,
        k_per_state=args.k_per_state, lns_waves=args.lns_waves, repairs_per_wave=args.repairs_per_wave,
        seed=90000 + cur_tier * 1000, device=device,
    )
    ev0_t = evaluate_policy_on_tier(
        model, placer, dev_bank, cur_tier, n_games=args.eval_games, temperature=0.3,
        k_per_state=args.k_per_state, lns_waves=args.lns_waves, repairs_per_wave=args.repairs_per_wave,
        seed=95000 + cur_tier * 1000, device=device,
    )
    print(
        f"[INIT {LADDER_TIERS[cur_tier].upper()}] dev T=0.0: wins={ev0_g['avg_wins']:.2f} clear10={ev0_g['clear_10_pct']:.1f}% "
        f"w15+={ev0_g['wins_15_pct']:.1f}% H_sub={ev0_g['sub_entropy']:.2f} {ev0_g['sub_str']} "
        f"craft={ev0_g['craft_sat']}/{ev0_g['craft_req']} | T=0.3: wins={ev0_t['avg_wins']:.2f} (delta={ev0_t['avg_wins']-ev0_g['avg_wins']:+.2f})"
    )

    for it in range(int(args.start_iter), args.total_iters + 1):
        stage_iter += 1
        # Schedule LR, entropy, PBRS, and Stage-Start KL anchor decay
        tier_frac = float(cur_tier) / 5.0
        cur_lr = args.lr * (1.0 - 0.65 * tier_frac)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        cur_ent = args.ent_coef * (1.0 - 0.35 * tier_frac)
        # On Tier 0 (Bronze), decay anchor quickly so RL rapidly outgrows BC; on Tier 1+, protect RL policy across promotion
        stage_kl_base = (args.kl_anchor_init * 0.4) if cur_tier == 0 else args.kl_anchor_init
        kl_decay = max(0.05, 1.0 - (stage_iter - 1) / 4.0)
        cur_kl_anchor = stage_kl_base * kl_decay
        vec_env.alpha_pbrs = 0.12 if cur_tier <= 1 else (0.05 if cur_tier <= 3 else 0.0)

        rollout, comp_eps, perf = collect_rollout(vec_env, model, args.rounds_per_iter, device)
        upd = ppo_update(
            model, anchor_model, opt, rollout, device,
            minibatch_size=args.minibatch_size,
            ppo_epochs=args.ppo_epochs,
            ent_coef=cur_ent,
            kl_anchor_coef=cur_kl_anchor,
        )

        # Summarize training episodes completed in this rollout
        n_ep = len(comp_eps)
        avg_w = float(np.mean([e["total_wins"] for e in comp_eps])) if n_ep else 0.0
        c10 = 100.0 * float(np.mean([e["cleared_10"] for e in comp_eps])) if n_ep else 0.0
        w15 = 100.0 * float(np.mean([e["wins_15plus"] for e in comp_eps])) if n_ep else 0.0
        c_req = sum(e["craft_req"] for e in comp_eps)
        c_sat = sum(e["craft_sat"] for e in comp_eps)
        smod = sum(e["shop_mod_toggles"] for e in comp_eps) / max(n_ep, 1)
        subs = Counter(e["subclass"] for e in comp_eps)
        sub_ent, sub_str = _subclass_entropy(subs)

        print(
            f"[Iter {it:02d}/{args.total_iters} | {LADDER_TIERS[cur_tier].upper():11s} s{stage_iter:02d}] "
            f"eps={n_ep:3d} wins={avg_w:5.2f} c10={c10:5.1f}% w15+={w15:4.1f}% | "
            f"H_sub={sub_ent:.2f} {sub_str} | craft={c_sat}/{c_req} smod={smod:.1f}/g | "
            f"kl={upd['approx_kl']:.4f} akl={upd['anchor_kl']:.4f} ent={upd['entropy']:.3f} vl={upd['val_loss']:.3f} | "
            f"thr={perf['rounds_per_s']:.1f}r/s ({perf['place_ms_per_board']:.1f}ms/b, sim={perf['sim_ms_per_round']:.2f}ms/r)"
        )

        row_log = {
            "iter": it,
            "tier": LADDER_TIERS[cur_tier],
            "tier_idx": cur_tier,
            "stage_iter": stage_iter,
            "train_eps": n_ep,
            "train_avg_wins": avg_w,
            "train_clear10": c10,
            "train_w15": w15,
            "sub_entropy": sub_ent,
            "craft_req": c_req,
            "craft_sat": c_sat,
            "smod_per_game": smod,
            **upd,
            **perf,
        }

        # Periodic unseen dev evaluation + automatic ladder promotion!
        if (it % args.eval_every == 0) or (it == args.total_iters):
            ev_g = evaluate_policy_on_tier(
                model, placer, dev_bank, cur_tier, n_games=args.eval_games, temperature=0.0,
                k_per_state=args.k_per_state, lns_waves=args.lns_waves, repairs_per_wave=args.repairs_per_wave,
                seed=90000 + cur_tier * 1000, device=device,
            )
            ev_t = evaluate_policy_on_tier(
                model, placer, dev_bank, cur_tier, n_games=args.eval_games, temperature=0.3,
                k_per_state=args.k_per_state, lns_waves=args.lns_waves, repairs_per_wave=args.repairs_per_wave,
                seed=95000 + cur_tier * 1000, device=device,
            )
            print(
                f"  >>> [DEV {LADDER_TIERS[cur_tier].upper()}] T=0.0: wins={ev_g['avg_wins']:.2f} c10={ev_g['clear_10_pct']:.1f}% "
                f"w15+={ev_g['wins_15_pct']:.1f}% H_sub={ev_g['sub_entropy']:.2f} {ev_g['sub_str']} craft={ev_g['craft_sat']}/{ev_g['craft_req']} "
                f"| T=0.3: wins={ev_t['avg_wins']:.2f} (dT={ev_t['avg_wins']-ev_g['avg_wins']:+.2f})"
            )
            row_log["dev_greedy"] = ev_g
            row_log["dev_t03"] = ev_t

            # Save best checkpoint per tier
            if ev_g["avg_wins"] > best_by_tier.get(cur_tier, -1.0):
                best_by_tier[cur_tier] = ev_g["avg_wins"]
                ckpt_p = out_dir / f"best_{LADDER_TIERS[cur_tier]}.pt"
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "config": cfg,
                        "tier": LADDER_TIERS[cur_tier],
                        "tier_idx": cur_tier,
                        "iter": it,
                        "dev_greedy": ev_g,
                        "dev_t03": ev_t,
                    },
                    ckpt_p,
                )

            # Check promotion gate to next ranked tier!
            gate = PROMO_WIN_GATES[cur_tier]
            max_st = STAGE_MAX_ITERS[cur_tier]
            if cur_tier < len(LADDER_TIERS) - 1 and (ev_g["avg_wins"] >= gate or stage_iter >= max_st):
                reason = f"gate {ev_g['avg_wins']:.2f} >= {gate:.1f}" if ev_g["avg_wins"] >= gate else f"max stage iters {max_st}"
                cur_tier += 1
                stage_iter = 0
                vec_env.tier_idx = cur_tier
                # Snapshot current policy as new Stage-Start KL Anchor (NJU method!)
                anchor_model = copy.deepcopy(model).to(device)
                anchor_model.eval()
                print(f"  *** PROMOTED TO {LADDER_TIERS[cur_tier].upper()} ({reason})! Updated Stage-Start KL Anchor. ***")
                row_log["promoted_to"] = LADDER_TIERS[cur_tier]

        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(row_log, ensure_ascii=False) + "\n")

        # Always save latest
        torch.save(
            {"model_state": model.state_dict(), "config": cfg, "tier": LADDER_TIERS[cur_tier], "tier_idx": cur_tier, "iter": it},
            out_dir / "latest.pt",
        )


if __name__ == "__main__":
    main()
