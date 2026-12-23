"""Final Multi-Seed Unseen Verification & Strong-Placement Transfer Exam for ladder_v3 vs ladder_v2.

Evaluates strictly on unseen `dev_confirm_by_tier.json` (zero leakage) with:
1. Multi-seed REAL5H ranked ladder (3 seeds x 100 games = 300g/tier) on Gold, Platinum, Diamond (bm=True),
   Fair Diamond (bm=False), Master+ (bm=False), plus T=0.3 check on Diamond & Master+.
2. Uncensored IMM18 endgame exam (100g/tier) on Fair Diamond & Master+ comparing ladder_v2 vs ladder_v3
   (4-band WR, per-subclass R15-18 WR, R16 board/storage economy, top items).
3. Strong-Placement Transfer exam (100g/tier) on Diamond (bm=True) & Master+ (bm=False):
   ppo_fast vs fast_direct_v2 vs online_rerank (authentic v0.7.6 rerank).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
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
from backpack_v3.buy.eval_transfer import run_transfer_tier
from backpack_v3.buy.train_ppo import _subclass_entropy
from backpack_v3.buy.vec_env import LadderOpponentBank, VecReaperShopEnv
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.model import V5SurrogateScorer
from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy


def load_buy_model(ckpt_path: Path, encoder: ShopEncoder, device: torch.device) -> BuyTransformerV1:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {"d_model": 256, "n_heads": 8, "n_layers": 6})
    net = BuyTransformerV1(
        encoder.cat.n_items, encoder.feat_table,
        d_model=int(cfg["d_model"]), n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]), d_ff=int(cfg["d_model"]) * 4,
    ).to(device)
    net.load_state_dict(ck["model_state"])
    net.eval()
    return net


@torch.no_grad()
def run_suite_fast(
    model: BuyTransformerV1,
    placer: BatchDirectPlacer,
    dev_bank: LadderOpponentBank,
    tier_idx: int,
    *,
    force_symmetric: bool,
    immortal_18: bool,
    n_games: int = 100,
    temperature: float = 0.0,
    aux_fights: int = 1,
    seed: int = 51000,
    device: torch.device = torch.device("cuda"),
) -> dict:
    env = VecReaperShopEnv(
        n_envs=n_games,
        placer=placer,
        opp_bank=dev_bank,
        tier_idx=tier_idx,
        prior_mix=0.0,
        force_symmetric=force_symmetric,
        k_per_state=6,
        lns_waves=1,
        repairs_per_wave=4,
        late_placement_round=13,
        late_k=8,
        late_waves=1,
        late_repairs=6,
        late_bag_polish=False,
        aux_fights=aux_fights,
        alpha_pbrs=0.0,
        immortal_18=immortal_18,
        forced_subclass_prob=0.0,
        base_seed=seed,
    )
    done_flags = [False] * n_games
    completed: List[dict] = []
    while len(completed) < n_games:
        alive = [i for i in range(n_games) if not done_flags[i]]
        if not alive:
            break
        in_shop = list(alive)
        while in_shop:
            obs_list = [env.encode_env(i) for i in in_shop]
            batch = collate_shop_obs(obs_list, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, _, _, _ = model(batch)
            lf = logits.float()
            if temperature <= 1e-4:
                acts = lf.argmax(dim=-1).cpu().tolist()
            else:
                probs = F.softmax(lf / float(temperature), dim=-1)
                acts = torch.multinomial(probs, num_samples=1).squeeze(-1).cpu().tolist()
            still = []
            for ei, act in zip(in_shop, acts):
                if not env.step_shop_action(ei, int(act)):
                    still.append(ei)
            in_shop = still

        rr, comp, _ = env.resolve_combat_batch(alive)
        for ei in alive:
            if rr[ei]["done"]:
                done_flags[ei] = True
        completed.extend(comp)

    ep = completed[:n_games]
    def mv(k: str) -> float:
        vs = [e[k] for e in ep if e.get(k, -1.0) >= 0.0]
        return 100.0 * float(np.mean(vs)) if vs else 0.0

    subs = Counter(e["subclass"] for e in ep)
    sh, sstr = _subclass_entropy(subs)
    sub_late: Dict[str, List[float]] = {}
    f_items = Counter()
    for e in ep:
        if e.get("wr_r15_18", -1.0) >= 0.0:
            sub_late.setdefault(e["subclass"], []).append(100.0 * e["wr_r15_18"])
        for k, v in (e.get("final_item_counts") or {}).items():
            f_items[k] += v
    sub_late_str = ", ".join(
        f"{k[:5]}:{np.mean(v):.1f}%({len(v)})"
        for k, v in sorted(sub_late.items(), key=lambda x: -len(x[1]))
    )
    c_req = sum(e["craft_req"] for e in ep)
    c_sat = sum(e["craft_sat"] for e in ep)
    return {
        "n_games": len(ep),
        "avg_wins": float(np.mean([e["total_wins"] for e in ep])),
        "survive_18_pct": 100.0 * float(np.mean([e["survived_18"] for e in ep])),
        "clear_10_pct": 100.0 * float(np.mean([e["cleared_10"] for e in ep])),
        "wins_15_pct": 100.0 * float(np.mean([e["wins_15plus"] for e in ep])),
        "r1_5_wr": mv("wr_r1_5"),
        "r6_10_wr": mv("wr_r6_10"),
        "r11_14_wr": mv("wr_r11_14"),
        "r15_18_wr": mv("wr_r15_18"),
        "r10_val": float(np.mean([e["r10_val"] for e in ep if e["r10_val"] > 0] or [0.0])),
        "r16_val": float(np.mean([e["r16_val"] for e in ep if e["r16_val"] > 0] or [0.0])),
        "r10_econ": float(np.mean([e["r10_econ_cnt"] for e in ep])),
        "sells_g": float(np.mean([e["sells"] for e in ep])),
        "sub_entropy": sh,
        "sub_counts": dict(subs),
        "sub_str": sstr,
        "sub_late_str": sub_late_str,
        "top_items": dict(f_items.most_common(10)),
        "craft_sat": c_sat,
        "craft_req": c_req,
        "craft_pct": 100.0 * c_sat / max(c_req, 1),
    }


def agg_seeds(runs: List[dict]) -> dict:
    keys = ["avg_wins", "survive_18_pct", "clear_10_pct", "wins_15_pct", "r1_5_wr", "r6_10_wr", "r11_14_wr", "r15_18_wr", "r10_val", "r16_val", "r10_econ", "sells_g", "sub_entropy"]
    out = {k: float(np.mean([r[k] for r in runs])) for k in keys}
    out["avg_wins_std"] = float(np.std([r["avg_wins"] for r in runs]))
    out["surv18_std"] = float(np.std([r["survive_18_pct"] for r in runs]))
    subs = Counter()
    items = Counter()
    c_sat = sum(r["craft_sat"] for r in runs)
    c_req = sum(r["craft_req"] for r in runs)
    for r in runs:
        subs.update(r["sub_counts"])
        items.update(r["top_items"])
    sh, sstr = _subclass_entropy(subs)
    out["n_games"] = sum(r["n_games"] for r in runs)
    out["sub_entropy_pool"] = sh
    out["sub_str"] = sstr
    out["top_items"] = dict(items.most_common(8))
    out["craft_pct"] = 100.0 * c_sat / max(c_req, 1)
    out["per_seed_wins"] = [round(r["avg_wins"], 2) for r in runs]
    out["per_seed_surv18"] = [round(r["survive_18_pct"], 1) for r in runs]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-ckpt", default=str(ROOT / "output/backpack_v3/buy/checkpoints/ladder_v3/phase2/best_surv18_master.pt"))
    ap.add_argument("--v2-ckpt", default=str(ROOT / "output/backpack_v3/buy/checkpoints/ladder_v2/best_master_plus.pt"))
    ap.add_argument("--out", default=str(ROOT / "output/backpack_v3/buy/eval_ladder_v3_final.json"))
    ap.add_argument("--seeds", default="51000,61000,71000")
    ap.add_argument("--games-per-seed", type=int, default=100)
    ap.add_argument("--transfer-games", type=int, default=100)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cat = get_catalog_v3()
    pm, pd, _ = load_spatial_policy(ROOT / "output/backpack_v3/checkpoints/spatial_policy_v5_fast.pt")
    pol = SpatialPolicyRunner(pm, pd, cat)
    aff = FastAffinityPlacer.from_checkpoint(ROOT / "output/backpack_v3/checkpoints/affinity_r5_best.pt", cat=cat, use_causal_physics=True)
    surr = V5SurrogateScorer.from_checkpoints([
        ROOT / "output/backpack_v3/checkpoints/v5_r4_best.pt",
        ROOT / "output/backpack_v3/checkpoints/v5_r5_best.pt",
    ], cat=cat)
    placer = BatchDirectPlacer(pol, surr, aff, cat=cat, chunk_b=64)
    dev_bank = LadderOpponentBank("dev")
    train_bank = LadderOpponentBank("train")
    encoder = ShopEncoder("Reaper", cat=cat)

    m_v3 = load_buy_model(Path(args.v3_ckpt), encoder, device)
    m_v2 = load_buy_model(Path(args.v2_ckpt), encoder, device)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    report = {"v3_ckpt": args.v3_ckpt, "v2_ckpt": args.v2_ckpt, "real5h": {}, "imm18": {}, "transfer": {}}

    # 1. Multi-seed REAL5H across Gold, Platinum, Diamond (bm=True), Fair Diamond (bm=False), Master+ (bm=False)
    real_specs = [
        ("gold_bm", 2, False, 0.0),
        ("plat_bm", 3, False, 0.0),
        ("diamond_bm", 4, False, 0.0),
        ("diamond_fair", 4, True, 0.0),
        ("master_plus", 5, True, 0.0),
        ("diamond_bm_T03", 4, False, 0.3),
        ("master_plus_T03", 5, True, 0.3),
    ]
    print("=== 1. MULTI-SEED REAL5H UNSEEN EXAM (300g/tier, PPO-Fast) ===")
    for tag, ti, sym, temp in real_specs:
        v3_runs = [run_suite_fast(m_v3, placer, dev_bank, ti, force_symmetric=sym, immortal_18=False, n_games=args.games_per_seed, temperature=temp, aux_fights=1, seed=sd, device=device) for sd in seeds]
        v2_runs = [run_suite_fast(m_v2, placer, dev_bank, ti, force_symmetric=sym, immortal_18=False, n_games=args.games_per_seed, temperature=temp, aux_fights=1, seed=sd, device=device) for sd in seeds]
        a3, a2 = agg_seeds(v3_runs), agg_seeds(v2_runs)
        report["real5h"][tag] = {"v3": a3, "v2": a2}
        print(
            f"[{tag:15s}] v3: wins={a3['avg_wins']:5.2f}±{a3['avg_wins_std']:.2f} s18={a3['survive_18_pct']:4.1f}% c10={a3['clear_10_pct']:4.1f}% "
            f"WR={a3['r1_5_wr']:4.1f}/{a3['r6_10_wr']:4.1f}/{a3['r11_14_wr']:4.1f}/{a3['r15_18_wr']:4.1f}% H={a3['sub_entropy_pool']:.2f} {a3['sub_str']}\n"
            f"                v2: wins={a2['avg_wins']:5.2f}±{a2['avg_wins_std']:.2f} s18={a2['survive_18_pct']:4.1f}% c10={a2['clear_10_pct']:4.1f}% "
            f"WR={a2['r1_5_wr']:4.1f}/{a2['r6_10_wr']:4.1f}/{a2['r11_14_wr']:4.1f}/{a2['r15_18_wr']:4.1f}% H={a2['sub_entropy_pool']:.2f} {a2['sub_str']}"
        )

    # 2. Uncensored IMM18 endgame exam (100g/tier, 4 fights/round)
    print("\n=== 2. UNCENSORED IMM18 ENDGAME EXAM (100g/tier, 4 fights/round) ===")
    for tag, ti in [("diamond_fair_imm18", 4), ("master_plus_imm18", 5)]:
        r3 = run_suite_fast(m_v3, placer, dev_bank, ti, force_symmetric=True, immortal_18=True, n_games=100, temperature=0.0, aux_fights=4, seed=81000 + ti * 100, device=device)
        r2 = run_suite_fast(m_v2, placer, dev_bank, ti, force_symmetric=True, immortal_18=True, n_games=100, temperature=0.0, aux_fights=4, seed=81000 + ti * 100, device=device)
        report["imm18"][tag] = {"v3": r3, "v2": r2}
        print(
            f"[{tag:18s}] v3: WR={r3['r1_5_wr']:4.1f}/{r3['r6_10_wr']:4.1f}/{r3['r11_14_wr']:4.1f}/{r3['r15_18_wr']:4.1f}% "
            f"v16={r3['r16_val']:.0f}g ec={r3['r10_econ']:.1f} sl={r3['sells_g']:.1f} | subR15-18=[{r3['sub_late_str']}]\n"
            f"                   v2: WR={r2['r1_5_wr']:4.1f}/{r2['r6_10_wr']:4.1f}/{r2['r11_14_wr']:4.1f}/{r2['r15_18_wr']:4.1f}% "
            f"v16={r2['r16_val']:.0f}g ec={r2['r10_econ']:.1f} sl={r2['sells_g']:.1f} | subR15-18=[{r2['sub_late_str']}]"
        )

    # 3. Strong-Placement Transfer exam (Diamond bm=True & Master+ bm=False, 100g each)
    print("\n=== 3. STRONG-PLACEMENT TRANSFER EXAM (ladder_v3, 100g/tier) ===")
    for tname, ti in [("diamond_bm", 4), ("master_plus", 5)]:
        report["transfer"][tname] = {}
        for mode in ["ppo_fast", "fast_direct_v2", "online_rerank"]:
            res = run_transfer_tier(
                m_v3, placer, dev_bank, train_bank, ti, mode=mode,
                n_games=args.transfer_games, seed=96000 + ti * 100, device=device,
            )
            report["transfer"][tname][mode] = res
            rc = res.get("round_wr_pct", {})
            def _band(lo, hi):
                vs = [v for r, v in rc.items() if lo <= int(r) <= hi]
                return float(np.mean(vs)) if vs else 0.0
            cr_pct = 100.0 * res["craft_sat"] / max(res["craft_req"], 1)
            print(
                f"[{tname:11s} | {mode:14s}] wins={res['avg_wins']:5.2f} s18={res.get('survive_18_pct', 0.0):4.1f}% c10={res['clear_10_pct']:4.1f}% "
                f"w15={res['wins_15_pct']:4.1f}% | R1-5={_band(1,5):4.1f}% R6-10={_band(6,10):4.1f}% R11+={_band(11,18):4.1f}% "
                f"| cr={cr_pct:.1f}% | {res['place_ms_per_board']:.1f}ms/b"
            )

    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved final report to {out_p} in {report['elapsed_s']}s")


if __name__ == "__main__":
    main()
