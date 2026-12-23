"""ladder_v2: Symmetric-Rule (below_master=False) Diamond & Master+ Breakthrough Trainer for Reaper Buy AI.

Key Zero-Hardcoding Upgrades over ladder_v1 (directly addressing Master+ bottleneck diagnostics):
1. 100% Symmetric Master-League Rules (below_master=False everywhere) — eliminates the artificial Diamond->Master cliff.
2. Zero Myopic Combat PBRS (alpha_pbrs=0.0) — stops penalizing economy-scaling items (Piggybank, Box of Riches, Customer Card).
3. AlphaStar-style gentle Master+ Human BC Prior KL (bc_kl_coef 0.012 -> 0.002) — preserves SELL, LOCK, economy items,
   and multi-subclass exploration while PPO maximizes true Master+ wins + 10/15-win scaling milestones.
4. Adaptive Round-Depth Placement: R1-7 fast PPO-Fast (K=6, 1x4 ~14ms/b), R8+ strong FastDirect-v2 (K=12, 2x6 + bag/gem ~70ms/b).
5. Smooth 4-Stage Fair Curriculum: Fair Gold/Plat -> Fair Diamond -> 50/50 Diamond+Master+ -> Master+.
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
from backpack_v3.buy.train_ppo import _subclass_entropy, collect_rollout
from backpack_v3.buy.vec_env import LADDER_TIERS, LadderOpponentBank, VecReaperShopEnv
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.model import V5SurrogateScorer
from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy

V2_STAGES = [
    {
        "name": "FAIR_GOLD_PLAT",
        "mix": [(2, 0.50), (3, 0.50)],
        "max_iters": 12,
        "gate_metric": "master",
        "gate_val": 5.2,
        "gate_alt_metric": "fair_diamond",
        "gate_alt_val": 7.2,
    },
    {
        "name": "FAIR_DIAMOND",
        "mix": [(3, 0.15), (4, 0.85)],
        "max_iters": 18,
        "gate_metric": "master",
        "gate_val": 5.8,
        "gate_alt_metric": "fair_diamond",
        "gate_alt_val": 8.0,
    },
    {
        "name": "FAIR_DIA_MASTER",
        "mix": [(4, 0.50), (5, 0.50)],
        "max_iters": 20,
        "gate_metric": "master",
        "gate_val": 6.6,
        "gate_alt_metric": "fair_diamond",
        "gate_alt_val": 9.0,
    },
    {
        "name": "MASTER_PLUS",
        "mix": [(4, 0.10), (5, 0.90)],
        "max_iters": 50,
        "gate_metric": "master",
        "gate_val": 99.0,
        "gate_alt_metric": "fair_diamond",
        "gate_alt_val": 99.0,
    },
]


@torch.no_grad()
def evaluate_symmetric_tier(
    model: BuyTransformerV1,
    placer: BatchDirectPlacer,
    dev_bank: LadderOpponentBank,
    tier_idx: int,
    *,
    force_symmetric: bool = True,
    n_games: int = 64,
    temperature: float = 0.0,
    k_per_state: int = 6,
    lns_waves: int = 1,
    repairs_per_wave: int = 4,
    late_placement_round: int = 8,
    late_k: int = 12,
    late_waves: int = 2,
    late_repairs: int = 6,
    seed: int = 88000,
    device: torch.device = torch.device("cuda"),
) -> dict:
    model.eval()
    eval_env = VecReaperShopEnv(
        n_envs=n_games,
        placer=placer,
        opp_bank=dev_bank,
        tier_idx=tier_idx,
        prior_mix=0.0,
        force_symmetric=force_symmetric,
        k_per_state=k_per_state,
        lns_waves=lns_waves,
        repairs_per_wave=repairs_per_wave,
        late_placement_round=late_placement_round,
        late_k=late_k,
        late_waves=late_waves,
        late_repairs=late_repairs,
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
            still = []
            for ei, act in zip(in_shop, actions):
                if not eval_env.step_shop_action(ei, int(act)):
                    still.append(ei)
            in_shop = still

        rr, comp, _ = eval_env.resolve_combat_batch(alive_idx)
        for ei in alive_idx:
            if rr[ei]["done"]:
                done_flags[ei] = True
        completed.extend(comp)

    ep_c = completed[:n_games]
    wins = [e["total_wins"] for e in ep_c]
    subs = Counter(e["subclass"] for e in ep_c)
    sub_ent, sub_str = _subclass_entropy(subs)
    c_req = sum(e["craft_req"] for e in ep_c)
    c_sat = sum(e["craft_sat"] for e in ep_c)
    return {
        "n_games": len(wins),
        "avg_wins": float(np.mean(wins)),
        "clear_10_pct": 100.0 * float(np.mean([e["cleared_10"] for e in ep_c])),
        "wins_15_pct": 100.0 * float(np.mean([e["wins_15plus"] for e in ep_c])),
        "sub_entropy": sub_ent,
        "sub_str": sub_str,
        "craft_sat": c_sat,
        "craft_req": c_req,
        "sells_per_g": float(np.mean([e["sells"] for e in ep_c])),
        "locks_per_g": float(np.mean([e["locks"] for e in ep_c])),
        "smod_per_g": float(np.mean([e["shop_mod_toggles"] for e in ep_c])),
    }


def ppo_update_v2(
    model: BuyTransformerV1,
    stage_anchor: Optional[BuyTransformerV1],
    bc_prior: Optional[BuyTransformerV1],
    optimizer: torch.optim.Optimizer,
    rollout: Dict[str, torch.Tensor],
    device: torch.device,
    *,
    minibatch_size: int = 2048,
    ppo_epochs: int = 3,
    clip_eps: float = 0.2,
    target_kl: float = 0.035,
    ent_coef: float = 0.005,
    stage_kl_coef: float = 0.04,
    bc_kl_coef: float = 0.010,
    vf_coef: float = 0.5,
    aux_wr_coef: float = 0.25,
    aux_fw_coef: float = 0.10,
    max_grad_norm: float = 0.5,
) -> dict:
    model.train()
    if stage_anchor is not None:
        stage_anchor.eval()
    if bc_prior is not None:
        bc_prior.eval()

    obs_keys = [
        "global_x", "offer_ids", "offer_meta", "owned_ids", "owned_meta",
        "craft_fused_ids", "craft_center_ids", "craft_meta", "pad_mask", "action_mask",
    ]
    if "subclass_idx" in rollout:
        obs_keys.append("subclass_idx")
    M = rollout["action"].shape[0]
    adv = rollout["adv"]
    adv = (adv - adv.mean()) / (adv.std().clamp(min=1e-6))

    pol_l, val_l, ents, kls, st_kls, bc_kls = [], [], [], [], [], []
    stopped_early = False

    for _ep in range(ppo_epochs):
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
                logits, val_pred, wr_logit, fw_pred, *_ = model(batch)
                logits_f = logits.float()
                log_p = F.log_softmax(logits_f, dim=-1)
                p = log_p.exp()
                new_logp = log_p.gather(1, act.unsqueeze(1)).squeeze(1)

                log_ratio = (new_logp - old_logp).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()
                pol_loss = -torch.min(
                    ratio * mb_adv,
                    ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * mb_adv,
                ).mean()

                legal_f = batch["action_mask"].float()
                ent = -(p * log_p * legal_f).sum(dim=-1).mean()

                val_f = val_pred.float()
                val_clipped = old_val + (val_f - old_val).clamp(-1.5, 1.5)
                v_loss = 0.5 * torch.max((val_f - mb_ret).pow(2), (val_clipped - mb_ret).pow(2)).mean()

                wr_loss = F.binary_cross_entropy_with_logits(wr_logit.float(), mb_wr)
                fw_diff = F.smooth_l1_loss(fw_pred.float(), mb_fw, reduction="none")
                fw_loss = (fw_diff * mb_fw_m).sum() / mb_fw_m.sum().clamp(min=1.0)

                st_kl_val = 0.0
                st_kl_t = torch.tensor(0.0, device=device)
                if stage_anchor is not None and stage_kl_coef > 1e-6:
                    with torch.no_grad():
                        a_logits, *_ = stage_anchor(batch)
                        a_log_p = F.log_softmax(a_logits.float(), dim=-1)
                    st_kl_t = (p * (log_p - a_log_p) * legal_f).sum(dim=-1).clamp(min=0.0).mean()
                    st_kl_val = float(st_kl_t.item())

                bc_kl_val = 0.0
                bc_kl_t = torch.tensor(0.0, device=device)
                if bc_prior is not None and bc_kl_coef > 1e-6:
                    with torch.no_grad():
                        b_logits, *_ = bc_prior(batch)
                        b_log_p = F.log_softmax(b_logits.float(), dim=-1)
                    bc_kl_t = (p * (log_p - b_log_p) * legal_f).sum(dim=-1).clamp(min=0.0).mean()
                    bc_kl_val = float(bc_kl_t.item())

                loss = (
                    pol_loss
                    + vf_coef * v_loss
                    - ent_coef * ent
                    + aux_wr_coef * wr_loss
                    + aux_fw_coef * fw_loss
                    + stage_kl_coef * st_kl_t
                    + bc_kl_coef * bc_kl_t
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
            pol_l.append(float(pol_loss.item()))
            val_l.append(float(v_loss.item()))
            ents.append(float(ent.item()))
            kls.append(approx_kl)
            ep_kls.append(approx_kl)
            st_kls.append(st_kl_val)
            bc_kls.append(bc_kl_val)

        if ep_kls and float(np.mean(ep_kls)) > 1.5 * target_kl:
            stopped_early = True
            break

    return {
        "pol_loss": float(np.mean(pol_l)) if pol_l else 0.0,
        "val_loss": float(np.mean(val_l)) if val_l else 0.0,
        "entropy": float(np.mean(ents)) if ents else 0.0,
        "approx_kl": float(np.mean(kls)) if kls else 0.0,
        "stage_kl": float(np.mean(st_kls)) if st_kls else 0.0,
        "bc_kl": float(np.mean(bc_kls)) if bc_kls else 0.0,
        "stopped_early": stopped_early,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=str(ROOT / "output/backpack_v3/buy/checkpoints/ladder_v1/best_platinum.pt"))
    ap.add_argument("--bc-prior", default=str(ROOT / "output/backpack_v3/buy/checkpoints/buy_reaper_bc.pt"))
    ap.add_argument("--out-dir", default=str(ROOT / "output/backpack_v3/buy/checkpoints/ladder_v2"))
    ap.add_argument("--spatial-pol", default=str(ROOT / "output/backpack_v3/checkpoints/spatial_policy_v5_fast.pt"))
    ap.add_argument("--surrogate", default=str(ROOT / "output/backpack_v3/checkpoints/v5_r4_best.pt,output/backpack_v3/checkpoints/v5_r5_best.pt"))
    ap.add_argument("--affinity", default=str(ROOT / "output/backpack_v3/checkpoints/affinity_r5_best.pt"))
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--rounds-per-iter", type=int, default=40)
    ap.add_argument("--total-iters", type=int, default=72)
    ap.add_argument("--start-stage", type=int, default=0)
    ap.add_argument("--start-iter", type=int, default=1)
    ap.add_argument("--late-round", type=int, default=8)
    ap.add_argument("--late-k", type=int, default=12)
    ap.add_argument("--late-waves", type=int, default=2)
    ap.add_argument("--late-repairs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--ent-coef", type=float, default=0.006)
    ap.add_argument("--bc-kl-init", type=float, default=0.012)
    ap.add_argument("--stage-kl-init", type=float, default=0.04)
    ap.add_argument("--aux-fights", type=int, default=8)
    ap.add_argument("--use-wr-reward", action="store_true")
    ap.add_argument("--late-wr-bonus", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--eval-games", type=int, default=64)
    ap.add_argument("--seed", type=int, default=5000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    cat = get_catalog_v3()
    pm, pd, _ = load_spatial_policy(Path(args.spatial_pol))
    pol = SpatialPolicyRunner(pm, pd, cat)
    aff = FastAffinityPlacer.from_checkpoint(Path(args.affinity), cat=cat, use_causal_physics=True)
    surr = V5SurrogateScorer.from_checkpoints([Path(p.strip()) for p in args.surrogate.split(",") if p.strip()], cat=cat)
    placer = BatchDirectPlacer(pol, surr, aff, cat=cat, chunk_b=64)

    train_bank = LadderOpponentBank("train")
    dev_bank = LadderOpponentBank("dev")
    encoder = ShopEncoder("Reaper", cat=cat)

    def _load_net(p: Path) -> Tuple[BuyTransformerV1, dict]:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck.get("config", {"d_model": 256, "n_heads": 8, "n_layers": 6})
        net = BuyTransformerV1(
            encoder.cat.n_items, encoder.feat_table,
            d_model=int(cfg["d_model"]), n_heads=int(cfg["n_heads"]),
            n_layers=int(cfg["n_layers"]), d_ff=int(cfg["d_model"]) * 4,
        ).to(device)
        net.load_state_dict(ck["model_state"])
        return net, cfg

    model, cfg = _load_net(Path(args.init))
    stage_anchor = copy.deepcopy(model).to(device)
    stage_anchor.eval()
    bc_prior, _ = _load_net(Path(args.bc_prior))
    bc_prior.eval()
    print(f"[ladder_v2] Init={Path(args.init).name} | BC_prior={Path(args.bc_prior).name} | late_round={args.late_round} (K={args.late_k}, {args.late_waves}x{args.late_repairs})")

    cur_stage = int(args.start_stage)
    stage_iter = 0
    vec_env = VecReaperShopEnv(
        n_envs=args.n_envs,
        placer=placer,
        opp_bank=train_bank,
        tier_idx=4,
        prior_mix=0.0,
        tier_mix_probs=V2_STAGES[cur_stage]["mix"],
        force_symmetric=True,
        k_per_state=6,
        lns_waves=1,
        repairs_per_wave=4,
        late_placement_round=args.late_round,
        late_k=args.late_k,
        late_waves=args.late_waves,
        late_repairs=args.late_repairs,
        aux_fights=args.aux_fights,
        alpha_pbrs=0.0,
        clear_10_bonus=2.5,
        surv_win_bonus=0.50,
        win_15_bonus=2.0,
        use_wr_reward=args.use_wr_reward,
        late_wr_bonus=args.late_wr_bonus,
        base_seed=args.seed,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_fair_dia = -1.0
    best_master = -1.0

    # Iter 0 baseline on BOTH unseen Fair-Diamond (below_master=False) & Master+ (below_master=False)!
    ev0_d = evaluate_symmetric_tier(
        model, placer, dev_bank, 4, force_symmetric=True, n_games=args.eval_games, temperature=0.0,
        late_placement_round=args.late_round, late_k=args.late_k, late_waves=args.late_waves, late_repairs=args.late_repairs,
        seed=94000, device=device,
    )
    ev0_m = evaluate_symmetric_tier(
        model, placer, dev_bank, 5, force_symmetric=True, n_games=args.eval_games, temperature=0.0,
        late_placement_round=args.late_round, late_k=args.late_k, late_waves=args.late_waves, late_repairs=args.late_repairs,
        seed=95000, device=device,
    )
    print(
        f"[INIT v2] FAIR-DIAMOND(sym) T=0.0: wins={ev0_d['avg_wins']:.2f} c10={ev0_d['clear_10_pct']:.1f}% "
        f"H_sub={ev0_d['sub_entropy']:.2f} sells={ev0_d['sells_per_g']:.1f}/g | "
        f"MASTER+ T=0.0: wins={ev0_m['avg_wins']:.2f} c10={ev0_m['clear_10_pct']:.1f}% "
        f"H_sub={ev0_m['sub_entropy']:.2f} craft={ev0_m['craft_sat']}/{ev0_m['craft_req']}"
    )

    for it in range(int(args.start_iter), args.total_iters + 1):
        stage_iter += 1
        st_cfg = V2_STAGES[cur_stage]
        prog = float(it - 1) / float(max(args.total_iters - 1, 1))
        cur_lr = args.lr * (1.0 - 0.60 * prog)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        cur_ent = args.ent_coef * (1.0 - 0.50 * prog)
        cur_bc_kl = args.bc_kl_init * (1.0 - 0.80 * prog)
        cur_st_kl = args.stage_kl_init * max(0.05, 1.0 - (stage_iter - 1) / 3.0)

        rollout, comp_eps, perf = collect_rollout(vec_env, model, args.rounds_per_iter, device)
        upd = ppo_update_v2(
            model, stage_anchor, bc_prior, opt, rollout, device,
            minibatch_size=2048, ppo_epochs=3,
            ent_coef=cur_ent, stage_kl_coef=cur_st_kl, bc_kl_coef=cur_bc_kl,
        )

        n_ep = len(comp_eps)
        avg_w = float(np.mean([e["total_wins"] for e in comp_eps])) if n_ep else 0.0
        c10 = 100.0 * float(np.mean([e["cleared_10"] for e in comp_eps])) if n_ep else 0.0
        w15 = 100.0 * float(np.mean([e["wins_15plus"] for e in comp_eps])) if n_ep else 0.0
        c_req = sum(e["craft_req"] for e in comp_eps)
        c_sat = sum(e["craft_sat"] for e in comp_eps)
        sells_g = float(np.mean([e["sells"] for e in comp_eps])) if n_ep else 0.0
        locks_g = float(np.mean([e["locks"] for e in comp_eps])) if n_ep else 0.0
        smod_g = float(np.mean([e["shop_mod_toggles"] for e in comp_eps])) if n_ep else 0.0
        sub_ent, sub_str = _subclass_entropy(Counter(e["subclass"] for e in comp_eps))

        print(
            f"[v2 {it:02d}/{args.total_iters} | {st_cfg['name']:15s} s{stage_iter:02d}] "
            f"eps={n_ep:3d} wins={avg_w:5.2f} c10={c10:4.1f}% w15+={w15:4.1f}% | "
            f"H_sub={sub_ent:.2f} {sub_str} | craft={c_sat}/{c_req} sell={sells_g:.1f} lock={locks_g:.1f} smod={smod_g:.1f} | "
            f"kl={upd['approx_kl']:.4f} bckl={upd['bc_kl']:.3f} ent={upd['entropy']:.3f} vl={upd['val_loss']:.2f} | "
            f"thr={perf['rounds_per_s']:.1f}r/s ({perf['place_ms_per_board']:.1f}ms/b)"
        )

        row_log = {
            "iter": it, "stage": st_cfg["name"], "stage_idx": cur_stage, "stage_iter": stage_iter,
            "train_eps": n_ep, "train_avg_wins": avg_w, "train_c10": c10, "train_w15": w15,
            "sub_entropy": sub_ent, "craft_sat": c_sat, "craft_req": c_req,
            "sells_g": sells_g, "locks_g": locks_g, "smod_g": smod_g,
            **upd, **perf,
        }

        if (it % args.eval_every == 0) or (it == args.total_iters):
            ev_d = evaluate_symmetric_tier(
                model, placer, dev_bank, 4, force_symmetric=True, n_games=args.eval_games, temperature=0.0,
                late_placement_round=args.late_round, late_k=args.late_k, late_waves=args.late_waves, late_repairs=args.late_repairs,
                seed=94000, device=device,
            )
            ev_m = evaluate_symmetric_tier(
                model, placer, dev_bank, 5, force_symmetric=True, n_games=args.eval_games, temperature=0.0,
                late_placement_round=args.late_round, late_k=args.late_k, late_waves=args.late_waves, late_repairs=args.late_repairs,
                seed=95000, device=device,
            )
            ev_m3 = evaluate_symmetric_tier(
                model, placer, dev_bank, 5, force_symmetric=True, n_games=args.eval_games, temperature=0.3,
                late_placement_round=args.late_round, late_k=args.late_k, late_waves=args.late_waves, late_repairs=args.late_repairs,
                seed=96000, device=device,
            )
            print(
                f"  >>> [DEV FAIR-DIA] T=0.0: wins={ev_d['avg_wins']:.2f} c10={ev_d['clear_10_pct']:.1f}% w15+={ev_d['wins_15_pct']:.1f}% H={ev_d['sub_entropy']:.2f} "
                f"| [DEV MASTER+] T=0.0: wins={ev_m['avg_wins']:.2f} c10={ev_m['clear_10_pct']:.1f}% w15+={ev_m['wins_15_pct']:.1f}% H={ev_m['sub_entropy']:.2f} {ev_m['sub_str']} "
                f"| T=0.3: wins={ev_m3['avg_wins']:.2f} (dT={ev_m3['avg_wins']-ev_m['avg_wins']:+.2f})"
            )
            row_log["dev_fair_diamond"] = ev_d
            row_log["dev_master_greedy"] = ev_m
            row_log["dev_master_t03"] = ev_m3

            if ev_d["avg_wins"] > best_fair_dia:
                best_fair_dia = ev_d["avg_wins"]
                torch.save(
                    {"model_state": model.state_dict(), "config": cfg, "iter": it, "stage": st_cfg["name"], "dev_fair_diamond": ev_d, "dev_master": ev_m},
                    out_dir / "best_fair_diamond.pt",
                )
            if ev_m["avg_wins"] > best_master:
                best_master = ev_m["avg_wins"]
                torch.save(
                    {"model_state": model.state_dict(), "config": cfg, "iter": it, "stage": st_cfg["name"], "dev_fair_diamond": ev_d, "dev_master": ev_m, "dev_master_t03": ev_m3},
                    out_dir / "best_master_plus.pt",
                )

            if cur_stage < len(V2_STAGES) - 1:
                hit_main = ev_m["avg_wins"] >= st_cfg["gate_val"]
                hit_alt = ev_d["avg_wins"] >= st_cfg["gate_alt_val"]
                hit_max = stage_iter >= st_cfg["max_iters"]
                if hit_main or hit_alt or hit_max:
                    cur_stage += 1
                    stage_iter = 0
                    vec_env.tier_mix_probs = list(V2_STAGES[cur_stage]["mix"])
                    stage_anchor = copy.deepcopy(model).to(device)
                    stage_anchor.eval()
                    why = "master_gate" if hit_main else ("dia_gate" if hit_alt else "max_iters")
                    print(f"  *** PROMOTED TO {V2_STAGES[cur_stage]['name']} ({why})! Updated Stage-Start KL Anchor. ***")
                    row_log["promoted_to"] = V2_STAGES[cur_stage]["name"]

        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(row_log, ensure_ascii=False) + "\n")
        torch.save(
            {"model_state": model.state_dict(), "config": cfg, "iter": it, "stage": V2_STAGES[cur_stage]["name"], "stage_idx": cur_stage},
            out_dir / "latest.pt",
        )


if __name__ == "__main__":
    main()
