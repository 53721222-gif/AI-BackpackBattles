"""Fast multi-worker GPU+CPU parallel benchmark runner for backpack_v3."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time
from typing import Optional

import numpy as np

from backpack_v3 import OUTPUT_V3_DIR
from backpack_v3.affinity_placer import FastAffinityPlacer
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.eval_benchmark import format_summary_table, summarize_benchmark
from backpack_v3.legality import verify_board_against_source
from backpack_v3.model import V5SurrogateScorer, load_v5_checkpoint
from backpack_v3.search import solve_board_v3
from backpack_v3.sim_backend import PackedOpponentCache, evaluate_candidates_batch, get_v3_simulator
from backpack_v3.splits import (
    build_crn_schedule,
    load_benchmark_split,
    match_opponents_v3,
    strip_positions_to_inventory,
)

_W = {}


def _init_worker(split_name: str, surrogate_str: str, affinity_str: str, policy_str: str, sim_threads: int, unc_bonus: float):
    import torch
    torch.set_num_threads(1)
    cat = get_catalog_v3()
    sim = get_v3_simulator()
    split = load_benchmark_split(split_name)
    opp_cache = PackedOpponentCache(sim, cat.bag_keys)

    surr = None
    if surrogate_str:
        ckpts = [Path(p.strip()) for p in surrogate_str.split(",") if p.strip()]
        surr = V5SurrogateScorer.from_checkpoints(ckpts, cat=cat, uncertainty_bonus=unc_bonus)
        _ = surr(split["references"][:2])

    placer = None
    if affinity_str:
        placer = FastAffinityPlacer.from_checkpoint(Path(affinity_str), cat=cat, use_causal_physics=True)

    spol = None
    if policy_str:
        from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy
        pm, pdev, _ = load_spatial_policy(Path(policy_str))
        spol = SpatialPolicyRunner(pm, pdev, cat)

    _W.update({
        "cat": cat,
        "sim": sim,
        "split": split,
        "opp_cache": opp_cache,
        "surr": surr,
        "placer": placer,
        "spol": spol,
        "sim_threads": sim_threads,
    })


def _eval_one(args):
    idx, budget_s, stage_fights, confirm_fights, base_seed, proposals, eval_k = args
    w = _W
    cat, split, opp_cache, surr, placer, spol, nt = w["cat"], w["split"], w["opp_cache"], w["surr"], w["placer"], w["spol"], w["sim_threads"]
    ref = split["references"][idx]
    s_opps = match_opponents_v3(ref, split["search_opponents"], limit=80)
    for o in s_opps:
        opp_cache.get(o)
    c_opps = match_opponents_v3(ref, split["confirm_opponents"], limit=80)
    c_sched = build_crn_schedule(c_opps, confirm_fights, seed=base_seed + idx * 131)

    cold = strip_positions_to_inventory(ref)
    t0 = time.perf_counter()
    res = solve_board_v3(
        cold,
        s_opps,
        seed=base_seed + idx * 977,
        budget_s=budget_s,
        n_threads=nt,
        stage_fights=stage_fights,
        lns_proposals_per_round=proposals,
        lns_eval_k=eval_k,
        surrogate_fn=surr,
        affinity_placer=placer,
        spatial_policy=spol,
        opp_cache=opp_cache,
    )
    elapsed = time.perf_counter() - t0
    cand = res["board"]
    legal, reason = verify_board_against_source(cand, ref, cat, allow_gem_rearrange=True)
    if legal:
        h_eval, a_eval = evaluate_candidates_batch(
            ref, [ref, cand], c_sched, bag_keys=cat.bag_keys, opp_cache=opp_cache, n_threads=nt
        )
    else:
        h_eval = evaluate_candidates_batch(
            ref, [ref], c_sched, bag_keys=cat.bag_keys, opp_cache=opp_cache, n_threads=nt
        )[0]
        a_eval = {"win_rate": 0.0, "hp_margin": -1.0}

    return {
        "idx": idx,
        "name": ref.get("name", f"board_{idx}"),
        "character": ref.get("character", "?"),
        "round": int(ref.get("round") or 0),
        "rating": float(ref.get("rating") or 0.0),
        "n_items": len(ref.get("items") or []),
        "human_wr": h_eval["win_rate"],
        "human_margin": h_eval["hp_margin"],
        "ai_wr": a_eval["win_rate"],
        "ai_margin": a_eval["hp_margin"],
        "delta_pp": (a_eval["win_rate"] - h_eval["win_rate"]) * 100.0,
        "elapsed_s": elapsed,
        "legal": legal,
        "legal_reason": reason,
        "meta": {
            "lns_rounds": res.get("lns_rounds", 0),
            "total_sims": res.get("total_sims", 0),
            "unique_seen": res.get("unique_seen", 0),
            "surr_score": round(float(res.get("surr_score", 0.0)), 4),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev_v3", choices=["dev_v3", "dev_orig", "heldout", "dev_1_1_10", "heldout_1_1_10"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--budget-s", type=float, default=2.5)
    ap.add_argument("--stage-fights", type=str, default="32,64,160")
    ap.add_argument("--confirm-fights", type=int, default=128)
    ap.add_argument("--proposals", type=int, default=64)
    ap.add_argument("--eval-k", type=int, default=24)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sim-threads", type=int, default=10)
    ap.add_argument("--surrogate", type=str, default="")
    ap.add_argument("--affinity", type=str, default="")
    ap.add_argument("--spatial-policy", type=str, default="")
    ap.add_argument("--uncertainty-bonus", type=float, default=0.0)
    ap.add_argument("--min-round", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()

    sf = tuple(int(x.strip()) for x in args.stage_fights.split(","))
    split = load_benchmark_split(args.split)
    idxs = [i for i, r in enumerate(split["references"]) if int(r.get("round") or 0) >= args.min_round]
    n = len(idxs)
    t0 = time.perf_counter()
    rows = []
    tasks = [(i, args.budget_s, sf, args.confirm_fights, args.seed, args.proposals, args.eval_k) for i in idxs]

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(args.split, args.surrogate, args.affinity, args.spatial_policy, args.sim_threads, args.uncertainty_bonus),
    ) as ex:
        futs = [ex.submit(_eval_one, t) for t in tasks]
        for done_i, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if done_i % 25 == 0 or done_i == n:
                r16 = [r for r in rows if r["round"] >= 16]
                r16_s = f"R16-18({len(r16)}): {np.mean([r['delta_pp'] for r in r16]):+.2f}pp" if r16 else "R16-18: n/a"
                all_d = np.mean([r["delta_pp"] for r in rows])
                print(f"[{args.tag}] {done_i:3d}/{n} | ALL={all_d:+.2f}pp | {r16_s} | wall={time.perf_counter()-t0:.1f}s", flush=True)

    rows.sort(key=lambda r: r["idx"])
    summary = summarize_benchmark(rows)
    out_dir = OUTPUT_V3_DIR / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.split}_{args.tag}.json"
    out_path.write_text(
        json.dumps({"tag": args.tag, "split": args.split, "budget_s": args.budget_s, "summary": summary, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print("\n" + format_summary_table(summary, title=f"{args.split} :: {args.tag}"), flush=True)
    print(f"Saved -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
