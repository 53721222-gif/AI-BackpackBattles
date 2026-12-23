"""Unified paired CRN 1.1.10 benchmark evaluator with stratified slicing and bootstrap CI."""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from backpack_v3 import OUTPUT_V3_DIR
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.legality import verify_board_against_source
from backpack_v3.sim_backend import PackedOpponentCache, evaluate_candidates_batch, get_v3_simulator
from backpack_v3.splits import (
    build_crn_schedule,
    load_benchmark_split,
    match_opponents_v3,
    strip_positions_to_inventory,
)


def _bootstrap_ci(deltas: Sequence[float], *, n_boot: int = 2000, seed: int = 2026) -> Tuple[float, float]:
    arr = np.asarray(deltas, dtype=np.float64)
    if len(arr) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize_benchmark(rows: Sequence[dict]) -> dict:
    """Compute stratified human vs AI win rates, deltas (pp), paired 95% CI, and latency stats."""
    slices = {
        "ALL": lambda r: True,
        "R1-12": lambda r: r["round"] <= 12,
        "R13-15": lambda r: 13 <= r["round"] <= 15,
        "R13-18": lambda r: r["round"] >= 13,
        "R16-18": lambda r: r["round"] >= 16,
        "Reaper_ALL": lambda r: r["character"] == "Reaper",
        "Reaper_R13-18": lambda r: r["character"] == "Reaper" and r["round"] >= 13,
        "Reaper_R16-18": lambda r: r["character"] == "Reaper" and r["round"] >= 16,
    }
    summary = {}
    for sname, pred in slices.items():
        sub = [r for r in rows if pred(r)]
        if not sub:
            continue
        h_wr = float(np.mean([r["human_wr"] for r in sub]))
        a_wr = float(np.mean([r["ai_wr"] for r in sub]))
        deltas_pp = [(r["ai_wr"] - r["human_wr"]) * 100.0 for r in sub]
        ci_lo, ci_hi = _bootstrap_ci(deltas_pp)
        lats = [r["elapsed_s"] for r in sub]
        summary[sname] = {
            "n": len(sub),
            "human_wr_pct": round(h_wr * 100.0, 2),
            "ai_wr_pct": round(a_wr * 100.0, 2),
            "delta_pp": round((a_wr - h_wr) * 100.0, 2),
            "ci95_lo_pp": round(ci_lo, 2),
            "ci95_hi_pp": round(ci_hi, 2),
            "win_boards": sum(1 for d in deltas_pp if d > 0.5),
            "tie_boards": sum(1 for d in deltas_pp if abs(d) <= 0.5),
            "loss_boards": sum(1 for d in deltas_pp if d < -0.5),
            "lat_p50_s": round(float(np.median(lats)), 3),
            "lat_p95_s": round(float(np.percentile(lats, 95)), 3),
            "legal_rate": round(float(np.mean([1.0 if r["legal"] else 0.0 for r in sub])), 4),
        }
    return summary


def format_summary_table(summary: dict, title: str = "Benchmark") -> str:
    lines = [
        f"=== {title} ===",
        f"{'Slice':15s} | {'N':>4s} | {'Human%':>7s} | {'AI%':>7s} | {'Delta':>8s} | {'95% CI (pp)':>17s} | {'W/T/L':>11s} | {'p50/p95s':>12s} | {'Legal':>6s}",
        "-" * 108,
    ]
    for k in ("ALL", "R1-12", "R13-15", "R13-18", "R16-18", "Reaper_ALL", "Reaper_R13-18", "Reaper_R16-18"):
        if k not in summary:
            continue
        s = summary[k]
        wtl = f"{s['win_boards']}/{s['tie_boards']}/{s['loss_boards']}"
        lat = f"{s['lat_p50_s']:.2f}/{s['lat_p95_s']:.2f}"
        ci = f"[{s['ci95_lo_pp']:+6.2f}, {s['ci95_hi_pp']:+6.2f}]"
        lines.append(
            f"{k:15s} | {s['n']:4d} | {s['human_wr_pct']:6.2f}% | {s['ai_wr_pct']:6.2f}% | {s['delta_pp']:+7.2f} | {ci:>17s} | {wtl:>11s} | {lat:>12s} | {s['legal_rate']*100:5.1f}%"
        )
    return "\n".join(lines)


def evaluate_solver_on_split(
    split_name: str,
    solver_fn: Optional[Callable[[dict, Sequence[dict], int], dict]],
    *,
    tag: str,
    confirm_fights: int = 128,
    n_threads: int = 16,
    base_seed: int = 20261212,
    limit: Optional[int] = None,
    allow_gem_rearrange: bool = True,
    out_dir: Optional[Path] = None,
    verbose: bool = True,
) -> dict:
    """Run paired CRN confirmation of solver_fn(cold_state, search_opponents, seed) vs human boards.
    If solver_fn is None, evaluates Human Original Boards only (human baseline).
    """
    cat = get_catalog_v3()
    sim = get_v3_simulator()
    split = load_benchmark_split(split_name)
    refs = split["references"][:limit] if limit else split["references"]
    search_pool = split["search_opponents"]
    confirm_pool = split["confirm_opponents"]

    opp_cache = PackedOpponentCache(sim, cat.bag_keys)
    rows: List[dict] = []
    t_all = time.perf_counter()

    for idx, ref in enumerate(refs):
        # Match search & confirmation opponents strictly from their separate panels
        s_opps = match_opponents_v3(ref, search_pool, limit=80)
        c_opps = match_opponents_v3(ref, confirm_pool, limit=80)
        c_sched = build_crn_schedule(c_opps, confirm_fights, seed=base_seed + idx * 131)
        # Pre-pack search opponents into process cache before timing solver (one-time pool prep)
        for o in s_opps:
            opp_cache.get(o)

        t0 = time.perf_counter()
        if solver_fn is None:
            cand = ref
            meta = {}
            elapsed = 0.0
            legal, reason = True, "ok"
        else:
            cold = strip_positions_to_inventory(ref)
            res = solver_fn(cold, s_opps, base_seed + idx * 977)
            elapsed = time.perf_counter() - t0
            cand = res["board"] if isinstance(res, dict) and "board" in res else res
            meta = {k: v for k, v in res.items() if k != "board"} if isinstance(res, dict) else {}
            legal, reason = verify_board_against_source(cand, ref, cat, allow_gem_rearrange=allow_gem_rearrange)
            if not legal:
                # Never silently score an illegal board: record legal=False and score 0.0
                cand = None

        # Evaluate Human vs AI on EXACT same CRN confirmation schedule
        if cand is None:
            h_eval = evaluate_candidates_batch(
                ref, [ref], c_sched, bag_keys=cat.bag_keys, opp_cache=opp_cache, n_threads=n_threads
            )[0]
            a_eval = {"win_rate": 0.0, "hp_margin": -1.0, "wins": 0, "fights": confirm_fights}
        elif solver_fn is None:
            h_eval = evaluate_candidates_batch(
                ref, [ref], c_sched, bag_keys=cat.bag_keys, opp_cache=opp_cache, n_threads=n_threads
            )[0]
            a_eval = h_eval
        else:
            h_eval, a_eval = evaluate_candidates_batch(
                ref, [ref, cand], c_sched, bag_keys=cat.bag_keys, opp_cache=opp_cache, n_threads=n_threads
            )

        rows.append({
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
            "meta": {k: v for k, v in meta.items() if isinstance(v, (int, float, str, bool))},
        })
        if verbose and ((idx + 1) % 25 == 0 or (idx + 1) == len(refs)):
            sub_r16 = [r for r in rows if r["round"] >= 16]
            r16_str = (
                f"R16-18({len(sub_r16)}): {np.mean([r['ai_wr'] - r['human_wr'] for r in sub_r16])*100:+.2f}pp"
                if sub_r16
                else "R16-18: n/a"
            )
            all_d = np.mean([r["ai_wr"] - r["human_wr"] for r in rows]) * 100.0
            print(
                f"[{tag}] {idx+1:3d}/{len(refs)} | ALL={all_d:+.2f}pp | {r16_str} | wall={time.perf_counter()-t_all:.1f}s",
                flush=True,
            )

    summary = summarize_benchmark(rows)
    report = {
        "tag": tag,
        "split": split_name,
        "confirm_fights": confirm_fights,
        "n_boards": len(rows),
        "wall_s": round(time.perf_counter() - t_all, 2),
        "summary": summary,
        "rows": rows,
    }
    save_dir = out_dir or (OUTPUT_V3_DIR / "benchmarks")
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / f"{split_name}_{tag}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        print("\n" + format_summary_table(summary, title=f"{split_name} :: {tag}"), flush=True)
        print(f"Saved report -> {out_path}", flush=True)
    return report
