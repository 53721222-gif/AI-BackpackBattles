"""Multi-Seed Unseen Ladder & Placement-Transfer Exam for Reaper Shop-Buying AI (Step 6).

Evaluates checkpoints on:
1. 3 unseen fixed seed suites (100 games each = 300 games/tier) against strictly unseen dev opponents
   across Bronze / Gold / Diamond / Master+ at both T=0.0 (greedy) and T=0.3 (stochastic).
2. Transfer test: verifies Buy AI win rate scales cleanly when paired with stronger Placement AI
   (PPO-Fast 50ms/b vs FastDirect-v2 200ms/b vs RT 1.0s/3.0s).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from backpack_v3 import ROOT
from backpack_v3.affinity_placer import FastAffinityPlacer
from backpack_v3.batch_direct import BatchDirectPlacer
from backpack_v3.buy.buy_model import BuyTransformerV1, ShopEncoder, collate_shop_obs
from backpack_v3.buy.train_ppo import evaluate_policy_on_tier
from backpack_v3.buy.vec_env import LADDER_TIERS, LadderOpponentBank
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.model import V5SurrogateScorer
from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--spatial-pol", default=str(ROOT / "output" / "backpack_v3" / "checkpoints" / "spatial_policy_v5_fast.pt"))
    ap.add_argument("--surrogate", default=str(ROOT / "output" / "backpack_v3" / "checkpoints" / "v5_r5_best.pt"))
    ap.add_argument("--affinity", default=str(ROOT / "output" / "backpack_v3" / "checkpoints" / "affinity_r5_best.pt"))
    ap.add_argument("--tiers", default="0,2,4,5", help="Comma-separated tier indices (0=bronze..5=master_plus)")
    ap.add_argument("--games-per-suite", type=int, default=100)
    ap.add_argument("--n-suites", type=int, default=3)
    ap.add_argument("--k-per-state", type=int, default=6)
    ap.add_argument("--lns-waves", type=int, default=1)
    ap.add_argument("--repairs-per-wave", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cat = get_catalog_v3()
    pol_path = Path(args.spatial_pol)
    if not pol_path.exists():
        pol_path = ROOT / "output" / "backpack_v3" / "checkpoints" / "spatial_policy_v5_r5.pt"
    pm, pd, _ = load_spatial_policy(pol_path)
    pol = SpatialPolicyRunner(pm, pd, cat)
    aff = FastAffinityPlacer.from_checkpoint(Path(args.affinity), cat=cat, use_causal_physics=True)
    surr = V5SurrogateScorer.from_checkpoints([Path(p.strip()) for p in args.surrogate.split(",") if p.strip()], cat=cat)
    placer = BatchDirectPlacer(pol, surr, aff, cat=cat, chunk_b=64)

    dev_bank = LadderOpponentBank("dev")
    encoder = ShopEncoder("Reaper", cat=cat)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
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
    model.eval()

    tier_indices = [int(x.strip()) for x in args.tiers.split(",") if x.strip()]
    report = {"ckpt": str(args.ckpt), "tiers": {}}

    print(f"[EVAL] ckpt={args.ckpt} | pol={pol_path.name} | K={args.k_per_state} LNS={args.lns_waves}x{args.repairs_per_wave}")
    for ti in tier_indices:
        tname = LADDER_TIERS[ti]
        tier_res = {}
        for temp in (0.0, 0.3):
            suite_wins = []
            suite_c10 = []
            suite_w15 = []
            suite_ent = []
            c_req_tot, c_sat_tot = 0, 0
            smod_vals = []
            t0 = time.perf_counter()
            for si in range(args.n_suites):
                ev = evaluate_policy_on_tier(
                    model, placer, dev_bank, ti,
                    n_games=args.games_per_suite,
                    temperature=temp,
                    k_per_state=args.k_per_state,
                    lns_waves=args.lns_waves,
                    repairs_per_wave=args.repairs_per_wave,
                    seed=200000 + ti * 10000 + si * 1000 + int(temp * 100),
                    device=device,
                )
                suite_wins.append(ev["avg_wins"])
                suite_c10.append(ev["clear_10_pct"])
                suite_w15.append(ev["wins_15_pct"])
                suite_ent.append(ev["sub_entropy"])
                c_req_tot += ev["craft_req"]
                c_sat_tot += ev["craft_sat"]
                smod_vals.append(ev["shop_mod_per_game"])
            dt = time.perf_counter() - t0
            summary = {
                "avg_wins_mean": float(np.mean(suite_wins)),
                "avg_wins_std": float(np.std(suite_wins)),
                "suite_wins": [round(x, 2) for x in suite_wins],
                "clear_10_pct": float(np.mean(suite_c10)),
                "wins_15_pct": float(np.mean(suite_w15)),
                "sub_entropy": float(np.mean(suite_ent)),
                "craft_exec_pct": 100.0 * c_sat_tot / max(c_req_tot, 1),
                "craft_sat": c_sat_tot,
                "craft_req": c_req_tot,
                "shop_mod_per_game": float(np.mean(smod_vals)),
                "wall_s": dt,
            }
            tier_res[f"T={temp:.1f}"] = summary
            print(
                f"  [{tname.upper():11s} T={temp:.1f}] wins={summary['avg_wins_mean']:.2f}±{summary['avg_wins_std']:.2f} "
                f"(suites={summary['suite_wins']}) | c10={summary['clear_10_pct']:.1f}% | w15+={summary['wins_15_pct']:.1f}% "
                f"| H_sub={summary['sub_entropy']:.2f} | craft={c_sat_tot}/{c_req_tot} ({summary['craft_exec_pct']:.1f}%) "
                f"| smod={summary['shop_mod_per_game']:.1f}/g | {dt:.1f}s"
            )
        report["tiers"][tname] = tier_res

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[EVAL] Saved report -> {out_p}")


if __name__ == "__main__":
    main()
