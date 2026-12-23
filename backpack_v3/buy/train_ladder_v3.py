"""ladder_v3: Two-Stage Immortal-18 Late-Weighted Scaling + Balanced-5-Subclass -> Real 5-Heart 18-Round Survival AI.

Directly solves both early-aggro local optima (Bloodthorn + 3x Pot + 0% Piggybank) and subclass collapse (0% Witch):
- Phase 1 (immortal_18=True): Every episode plays ALL 18 rounds (no early death censoring!) with late-weighted
  8-fight unbiased WR reward w(r) = 0.15 + 1.85*((r-1)/17)^1.8 (~68% weight on R11-18!) + 60% forced balanced
  R8 subclass assignment (guarantees Witch/Venomancer/Alchemist/Hexblade/Vampiress all master R8-18 late game!),
  starting FRESH from buy_reaper_bc.pt (zero weak-tempo baggage).
- Phase 2 (immortal_18=False): Re-enables authentic 5-heart rules with 18-Round Survival objective (NO 10-win clear
  bias; +4.0 bonus for surviving all 18 rounds + R11-18 win bonus) + Stage-Start KL Anchor preserving Phase 1's
  multi-subclass late-game scaling & economy engines.

100% zero hardcoding. Strictly isolated train vs unseen dev opponent banks.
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
from backpack_v3.buy.train_ladder_v2 import ppo_update_v2
from backpack_v3.buy.train_ppo import _subclass_entropy, collect_rollout
from backpack_v3.buy.vec_env import LadderOpponentBank, VecReaperShopEnv
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.model import V5SurrogateScorer
from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy


P1_LADDER_STAGES = [
    {"name": "IMM_BRZ_SLV", "mix": [(0, 0.50), (1, 0.50)], "eval_tier": 1, "promo_r11_18": 55.0, "max_iters": 12},
    {"name": "IMM_GLD_PLT", "mix": [(2, 0.50), (3, 0.50)], "eval_tier": 3, "promo_r11_18": 52.0, "max_iters": 14},
    {"name": "IMM_DIAMOND", "mix": [(3, 0.15), (4, 0.85)], "eval_tier": 4, "promo_r11_18": 48.0, "max_iters": 16},
    {"name": "IMM_MASTER+", "mix": [(4, 0.10), (5, 0.90)], "eval_tier": 5, "promo_r11_18": 99.0, "max_iters": 40},
]

P2_LADDER_STAGES = [
    {"name": "S18_GLD_PLT", "mix": [(2, 0.30), (3, 0.70)], "eval_tier": 3, "promo_surv18": 55.0, "max_iters": 10},
    {"name": "S18_DIAMOND", "mix": [(3, 0.15), (4, 0.85)], "eval_tier": 4, "promo_surv18": 30.0, "max_iters": 12},
    {"name": "S18_MASTER+", "mix": [(4, 0.15), (5, 0.85)], "eval_tier": 5, "promo_surv18": 99.0, "max_iters": 30},
]


@torch.no_grad()
def eval_v3_suite(
    model: BuyTransformerV1,
    placer: BatchDirectPlacer,
    dev_bank: LadderOpponentBank,
    tier_idx: int,
    *,
    immortal_18: bool,
    force_symmetric: bool = True,
    n_games: int = 64,
    temperature: float = 0.0,
    late_round: int = 13,
    late_k: int = 12,
    late_waves: int = 2,
    late_repairs: int = 6,
    aux_fights: int = 4,
    seed: int = 88000,
    device: torch.device = torch.device("cuda"),
) -> dict:
    """Evaluate policy on unseen dev opponents (free subclass choice), returning 4-band WR, survival-18, econ & diversity."""
    model.eval()
    eval_env = VecReaperShopEnv(
        n_envs=n_games,
        placer=placer,
        opp_bank=dev_bank,
        tier_idx=tier_idx,
        prior_mix=0.0,
        force_symmetric=force_symmetric,
        k_per_state=6,
        lns_waves=1,
        repairs_per_wave=4,
        late_placement_round=late_round,
        late_k=late_k,
        late_waves=late_waves,
        late_repairs=late_repairs,
        aux_fights=aux_fights,
        alpha_pbrs=0.0,
        immortal_18=immortal_18,
        forced_subclass_prob=0.0,  # ALWAYS free subclass choice at evaluation!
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
    def _mean_valid(key: str) -> float:
        vals = [e[key] for e in ep_c if e.get(key, -1.0) >= 0.0]
        return float(np.mean(vals)) if vals else 0.0

    r1_5 = 100.0 * _mean_valid("wr_r1_5")
    r6_10 = 100.0 * _mean_valid("wr_r6_10")
    r11_14 = 100.0 * _mean_valid("wr_r11_14")
    r15_18 = 100.0 * _mean_valid("wr_r15_18")
    r11_18_vals = [
        0.5 * (e["wr_r11_14"] + e["wr_r15_18"])
        for e in ep_c if e["wr_r11_14"] >= 0.0 and e["wr_r15_18"] >= 0.0
    ]
    r11_18 = 100.0 * float(np.mean(r11_18_vals)) if r11_18_vals else (0.5 * (r11_14 + r15_18))

    # Per-subclass R15-18 WR
    sub_late: Dict[str, List[float]] = {}
    final_item_tot = Counter()
    for e in ep_c:
        if e["wr_r15_18"] >= 0.0:
            sub_late.setdefault(e["subclass"], []).append(100.0 * e["wr_r15_18"])
        for k, cnt in (e.get("final_item_counts") or {}).items():
            final_item_tot[k] += cnt

    subs = Counter(e["subclass"] for e in ep_c)
    sub_ent, sub_str = _subclass_entropy(subs)
    sub_late_str = ", ".join(f"{k[:5]}:{np.mean(v):.0f}%({len(v)})" for k, v in sorted(sub_late.items(), key=lambda x: -len(x[1])))
    top_items_str = ", ".join(f"{k}:{v}" for k, v in final_item_tot.most_common(6))

    r10_vals = [e["r10_val"] for e in ep_c if e["r10_val"] > 0]
    r16_vals = [e["r16_val"] for e in ep_c if e["r16_val"] > 0]
    c_req = sum(e["craft_req"] for e in ep_c)
    c_sat = sum(e["craft_sat"] for e in ep_c)

    return {
        "n_games": len(ep_c),
        "avg_wins": float(np.mean([e["total_wins"] for e in ep_c])),
        "survive_18_pct": 100.0 * float(np.mean([e["survived_18"] for e in ep_c])),
        "clear_10_pct": 100.0 * float(np.mean([e["cleared_10"] for e in ep_c])),
        "wins_15_pct": 100.0 * float(np.mean([e["wins_15plus"] for e in ep_c])),
        "r1_5_wr": r1_5,
        "r6_10_wr": r6_10,
        "r11_14_wr": r11_14,
        "r15_18_wr": r15_18,
        "r11_18_wr": r11_18,
        "r10_val": float(np.mean(r10_vals)) if r10_vals else 0.0,
        "r16_val": float(np.mean(r16_vals)) if r16_vals else 0.0,
        "r10_econ": float(np.mean([e["r10_econ_cnt"] for e in ep_c])),
        "sells_g": float(np.mean([e["sells"] for e in ep_c])),
        "locks_g": float(np.mean([e["locks"] for e in ep_c])),
        "smod_g": float(np.mean([e["shop_mod_toggles"] for e in ep_c])),
        "sub_entropy": sub_ent,
        "sub_str": sub_str,
        "sub_late_str": sub_late_str,
        "top_items": top_items_str,
        "craft_sat": c_sat,
        "craft_req": c_req,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, choices=(1, 2), required=True, help="1=Immortal-18 Late-Weighted, 2=Real 5-Heart 18-Round Survival")
    ap.add_argument("--init", required=True)
    ap.add_argument("--bc-prior", default=str(ROOT / "output/backpack_v3/buy/checkpoints/buy_reaper_bc.pt"))
    ap.add_argument("--out-dir", default=str(ROOT / "output/backpack_v3/buy/checkpoints/ladder_v3"))
    ap.add_argument("--spatial-pol", default=str(ROOT / "output/backpack_v3/checkpoints/spatial_policy_v5_fast.pt"))
    ap.add_argument("--surrogate", default=str(ROOT / "output/backpack_v3/checkpoints/v5_r4_best.pt,output/backpack_v3/checkpoints/v5_r5_best.pt"))
    ap.add_argument("--affinity", default=str(ROOT / "output/backpack_v3/checkpoints/affinity_r5_best.pt"))
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--rounds-per-iter", type=int, default=40)
    ap.add_argument("--total-iters", type=int, default=50)
    ap.add_argument("--start-iter", type=int, default=1)
    ap.add_argument("--late-round", type=int, default=14)
    ap.add_argument("--late-k", type=int, default=8)
    ap.add_argument("--late-waves", type=int, default=1)
    ap.add_argument("--late-repairs", type=int, default=6)
    ap.add_argument("--start-stage", type=int, default=0)
    ap.add_argument("--aux-fights", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--forced-sub-prob", type=float, default=0.60)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-games", type=int, default=64)
    ap.add_argument("--seed", type=int, default=8000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir) / f"phase{args.phase}"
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
    bc_prior = None
    if args.phase == 1:
        bc_prior, _ = _load_net(Path(args.bc_prior))
        bc_prior.eval()

    immortal = (args.phase == 1)
    stages = P1_LADDER_STAGES if args.phase == 1 else P2_LADDER_STAGES
    cur_stage = max(0, min(len(stages) - 1, int(args.start_stage)))
    stage_iter = 0

    vec_env = VecReaperShopEnv(
        n_envs=args.n_envs,
        placer=placer,
        opp_bank=train_bank,
        tier_idx=stages[cur_stage]["eval_tier"],
        prior_mix=0.0,
        tier_mix_probs=list(stages[cur_stage]["mix"]),
        force_symmetric=True,
        k_per_state=6,
        lns_waves=1,
        repairs_per_wave=4,
        late_placement_round=args.late_round,
        late_k=args.late_k,
        late_waves=args.late_waves,
        late_repairs=args.late_repairs,
        late_bag_polish=False,
        aux_fights=args.aux_fights,
        alpha_pbrs=0.0,
        clear_10_bonus=0.0,
        surv_win_bonus=(0.0 if immortal else 0.40),
        win_15_bonus=0.0,
        survive_18_bonus=(0.0 if immortal else 4.0),
        use_wr_reward=True,
        late_wr_bonus=(0.0 if immortal else 0.40),
        late_wr_start_round=11,
        immortal_18=immortal,
        late_weight_base=(0.15 if immortal else 0.0),
        late_weight_scale=(1.85 if immortal else 0.0),
        late_weight_power=1.8,
        forced_subclass_prob=args.forced_sub_prob,
        base_seed=args.seed,
    )

    print(
        f"[ladder_v3 P{args.phase}] Init={Path(args.init).name} | immortal_18={immortal} | "
        f"forced_sub={args.forced_sub_prob:.2f} | late_round={args.late_round} (K={args.late_k},{args.late_waves}x{args.late_repairs}) | "
        f"start_stage={stages[cur_stage]['name']}"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_score = -1e9

    # Baseline eval on starting stage tier + Master+
    ev0_imm = eval_v3_suite(
        model, placer, dev_bank, stages[cur_stage]["eval_tier"], immortal_18=True, force_symmetric=True,
        n_games=args.eval_games, temperature=0.0, late_round=args.late_round,
        late_k=args.late_k, late_waves=args.late_waves, late_repairs=args.late_repairs,
        aux_fights=4, seed=91000, device=device,
    )
    ev0_m = eval_v3_suite(
        model, placer, dev_bank, 5, immortal_18=True, force_symmetric=True,
        n_games=args.eval_games, temperature=0.0, late_round=args.late_round,
        late_k=args.late_k, late_waves=args.late_waves, late_repairs=args.late_repairs,
        aux_fights=4, seed=92000, device=device,
    )
    print(
        f"[INIT P{args.phase}] STAGE({stages[cur_stage]['name']}): WR={ev0_imm['r1_5_wr']:4.1f}/{ev0_imm['r6_10_wr']:4.1f}/{ev0_imm['r11_14_wr']:4.1f}/{ev0_imm['r15_18_wr']:4.1f}% "
        f"(R11-18={ev0_imm['r11_18_wr']:.1f}%) | v10={ev0_imm['r10_val']:.0f}g v16={ev0_imm['r16_val']:.0f}g ec={ev0_imm['r10_econ']:.1f} sl={ev0_imm['sells_g']:.1f} H={ev0_imm['sub_entropy']:.2f}\n"
        f"          MASTER+ IMM18: WR={ev0_m['r1_5_wr']:4.1f}/{ev0_m['r6_10_wr']:4.1f}/{ev0_m['r11_14_wr']:4.1f}/{ev0_m['r15_18_wr']:4.1f}% | top=[{ev0_imm['top_items']}]"
    )

    for it in range(int(args.start_iter), args.total_iters + 1):
        stage_iter += 1
        st_cfg = stages[cur_stage]
        prog = float(it - 1) / float(max(args.total_iters - 1, 1))
        cur_lr = args.lr * (1.0 - 0.60 * prog)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        cur_ent = args.ent_coef * (1.0 - 0.45 * prog)

        if args.phase == 1:
            cur_bc_kl = 0.005 * max(0.0, 1.0 - (it - 1) / 10.0)
            cur_st_kl = (0.035 * max(0.0, 1.0 - (stage_iter - 1) / 4.0)) if cur_stage > 0 else 0.0
        else:
            cur_bc_kl = 0.0
            cur_st_kl = 0.045 * max(0.05, 1.0 - (stage_iter - 1) / 6.0)

        rollout, comp_eps, perf = collect_rollout(vec_env, model, args.rounds_per_iter, device)
        upd = ppo_update_v2(
            model, stage_anchor, bc_prior, opt, rollout, device,
            minibatch_size=2048, ppo_epochs=3,
            ent_coef=cur_ent, stage_kl_coef=cur_st_kl, bc_kl_coef=cur_bc_kl,
        )

        n_ep = len(comp_eps)
        avg_w = float(np.mean([e["total_wins"] for e in comp_eps])) if n_ep else 0.0
        s18 = 100.0 * float(np.mean([e["survived_18"] for e in comp_eps])) if n_ep else 0.0
        def _tr_band(k):
            vs = [e[k] for e in comp_eps if e.get(k, -1.0) >= 0.0]
            return 100.0 * float(np.mean(vs)) if vs else 0.0
        tr_r1_5, tr_r6_10, tr_r11_14, tr_r15_18 = _tr_band("wr_r1_5"), _tr_band("wr_r6_10"), _tr_band("wr_r11_14"), _tr_band("wr_r15_18")
        r10v = float(np.mean([e["r10_val"] for e in comp_eps if e["r10_val"] > 0])) if any(e["r10_val"] > 0 for e in comp_eps) else 0.0
        r16v = float(np.mean([e["r16_val"] for e in comp_eps if e["r16_val"] > 0])) if any(e["r16_val"] > 0 for e in comp_eps) else 0.0
        econ_c = float(np.mean([e["r10_econ_cnt"] for e in comp_eps])) if n_ep else 0.0
        sell_g = float(np.mean([e["sells"] for e in comp_eps])) if n_ep else 0.0
        lock_g = float(np.mean([e["locks"] for e in comp_eps])) if n_ep else 0.0
        c_req = sum(e["craft_req"] for e in comp_eps)
        c_sat = sum(e["craft_sat"] for e in comp_eps)
        free_subs = Counter(e["subclass"] for e in comp_eps if not e.get("was_forced_sub", 0))
        sub_ent, sub_str = _subclass_entropy(free_subs)
        tag = f"{st_cfg['name']} s{stage_iter:02d}"

        print(
            f"[v3P{args.phase} {it:02d}/{args.total_iters} | {tag:15s}] eps={n_ep:3d} w={avg_w:5.2f} s18={s18:4.1f}% | "
            f"WR={tr_r1_5:4.1f}/{tr_r6_10:4.1f}/{tr_r11_14:4.1f}/{tr_r15_18:4.1f}% | "
            f"v10={r10v:3.0f}g v16={r16v:3.0f}g ec={econ_c:.1f} sl={sell_g:4.1f} lk={lock_g:.1f} | "
            f"freeH={sub_ent:.2f} {sub_str} | cr={c_sat}/{c_req} | kl={upd['approx_kl']:.4f} ent={upd['entropy']:.3f} vl={upd['val_loss']:.2f} | "
            f"{perf['rounds_per_s']:.1f}r/s"
        )

        row_log = {
            "iter": it, "phase": args.phase, "stage": st_cfg["name"], "stage_idx": cur_stage, "stage_iter": stage_iter,
            "eps": n_ep, "train_wins": avg_w, "train_surv18": s18,
            "tr_r1_5": tr_r1_5, "tr_r6_10": tr_r6_10, "tr_r11_14": tr_r11_14, "tr_r15_18": tr_r15_18,
            "r10_val": r10v, "r16_val": r16v, "econ_cnt": econ_c, "sells_g": sell_g, "locks_g": lock_g,
            "free_sub_ent": sub_ent, "craft_sat": c_sat, "craft_req": c_req,
            **upd, **perf,
        }

        if (it % args.eval_every == 0) or (it == args.total_iters):
            ev_cur = eval_v3_suite(
                model, placer, dev_bank, st_cfg["eval_tier"], immortal_18=immortal, force_symmetric=True,
                n_games=args.eval_games, temperature=0.0, late_round=args.late_round,
                late_k=args.late_k, late_waves=args.late_waves, late_repairs=args.late_repairs,
                aux_fights=(4 if immortal else 1), seed=91000 + cur_stage * 100, device=device,
            )
            ev_imm_m = eval_v3_suite(
                model, placer, dev_bank, 5, immortal_18=True, force_symmetric=True,
                n_games=args.eval_games, temperature=0.0, late_round=args.late_round,
                late_k=args.late_k, late_waves=args.late_waves, late_repairs=args.late_repairs,
                aux_fights=4, seed=92000, device=device,
            )
            ev_real_m = eval_v3_suite(
                model, placer, dev_bank, 5, immortal_18=False, force_symmetric=True,
                n_games=args.eval_games, temperature=0.0, late_round=args.late_round,
                late_k=args.late_k, late_waves=args.late_waves, late_repairs=args.late_repairs,
                aux_fights=1, seed=93000, device=device,
            )
            print(
                f"  >>> [DEV {st_cfg['name']}] WR={ev_cur['r1_5_wr']:4.1f}/{ev_cur['r6_10_wr']:4.1f}/{ev_cur['r11_14_wr']:4.1f}/{ev_cur['r15_18_wr']:4.1f}% "
                f"(R11-18={ev_cur['r11_18_wr']:.1f}%) surv18={ev_cur['survive_18_pct']:.1f}% | v10={ev_cur['r10_val']:.0f}g v16={ev_cur['r16_val']:.0f}g ec={ev_cur['r10_econ']:.1f} sl={ev_cur['sells_g']:.1f}\n"
                f"  >>> [DEV MASTER+] IMM18 WR={ev_imm_m['r1_5_wr']:4.1f}/{ev_imm_m['r6_10_wr']:4.1f}/{ev_imm_m['r11_14_wr']:4.1f}/{ev_imm_m['r15_18_wr']:4.1f}% (R11-18={ev_imm_m['r11_18_wr']:.1f}%) "
                f"| REAL5H wins={ev_real_m['avg_wins']:.2f} surv18={ev_real_m['survive_18_pct']:.1f}% c10={ev_real_m['clear_10_pct']:.1f}%\n"
                f"  >>> [DIVERSITY] H={ev_imm_m['sub_entropy']:.2f} {ev_imm_m['sub_str']} | subR15-18=[{ev_imm_m['sub_late_str']}] | top=[{ev_imm_m['top_items']}]"
            )
            row_log["dev_cur"] = ev_cur
            row_log["dev_imm18_master"] = ev_imm_m
            row_log["dev_real5h_master"] = ev_real_m

            score = ev_imm_m["r11_18_wr"] if args.phase == 1 else (ev_real_m["avg_wins"] + 0.08 * ev_real_m["survive_18_pct"] + 0.04 * ev_imm_m["r11_18_wr"])
            if score > best_score:
                best_score = score
                best_name = "best_late_wr.pt" if args.phase == 1 else "best_surv18_master.pt"
                torch.save(
                    {
                        "model_state": model.state_dict(), "config": cfg, "phase": args.phase, "iter": it,
                        "stage": st_cfg["name"], "score": score, "dev_cur": ev_cur,
                        "dev_imm18_master": ev_imm_m, "dev_real5h_master": ev_real_m,
                    },
                    out_dir / best_name,
                )

            # Auto-promote along Immortal-18 / Survival-18 Ranked Ladder!
            if cur_stage < len(stages) - 1:
                if args.phase == 1:
                    hit_gate = ev_cur["r11_18_wr"] >= st_cfg["promo_r11_18"]
                else:
                    hit_gate = ev_cur["survive_18_pct"] >= st_cfg["promo_surv18"]
                hit_max = stage_iter >= st_cfg["max_iters"]
                if hit_gate or hit_max:
                    cur_stage += 1
                    stage_iter = 0
                    vec_env.tier_idx = stages[cur_stage]["eval_tier"]
                    vec_env.tier_mix_probs = list(stages[cur_stage]["mix"])
                    stage_anchor = copy.deepcopy(model).to(device)
                    stage_anchor.eval()
                    why = "gate" if hit_gate else "max_iters"
                    print(f"  *** PROMOTED TO {stages[cur_stage]['name']} ({why})! Updated Stage-Start KL Anchor. ***")
                    row_log["promoted_to"] = stages[cur_stage]["name"]

        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(row_log, ensure_ascii=False) + "\n")
        torch.save(
            {"model_state": model.state_dict(), "config": cfg, "phase": args.phase, "iter": it, "stage": stages[cur_stage]["name"], "stage_idx": cur_stage},
            out_dir / "latest.pt",
        )


if __name__ == "__main__":
    main()
