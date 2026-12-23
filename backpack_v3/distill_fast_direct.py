"""Harvest high-quality 2.5s Champion teacher layouts on pure 1.1.10 (50% Reaper + 50% all-class)
and distill SpatialPolicyV5-Fast for ultra-sharp zero-simulator Fast-Direct placement!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import random
import time
from typing import List

import numpy as np

from backpack_v3 import OUTPUT_V3_DIR
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.legality import is_valid_layout_v3, strip_entry_v3
from backpack_v3.search import solve_board_v3
from backpack_v3.sim_backend import PackedOpponentCache, evaluate_candidates_batch, get_v3_simulator
from backpack_v3.splits import build_crn_schedule, load_train_pool, match_opponents_v3, strip_positions_to_inventory

_W = {}


def _init_w(surr_s: str, aff_s: str, pol_s: str, opp_by_round: dict, opp_pool: list, nt: int):
    import torch
    torch.set_num_threads(1)
    from backpack_v3.affinity_placer import FastAffinityPlacer
    from backpack_v3.model import V5SurrogateScorer
    from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy

    cat = get_catalog_v3()
    sim = get_v3_simulator()
    cache = PackedOpponentCache(sim, cat.bag_keys)
    surr = V5SurrogateScorer.from_checkpoints([Path(p.strip()) for p in surr_s.split(",") if p.strip()], cat=cat)
    aff = FastAffinityPlacer.from_checkpoint(Path(aff_s), cat=cat, use_causal_physics=True)
    pm, pd, _ = load_spatial_policy(Path(pol_s))
    pol = SpatialPolicyRunner(pm, pd, cat)
    _W.update(cat=cat, sim=sim, cache=cache, surr=surr, aff=aff, pol=pol, opp_by_round=opp_by_round, opp_pool=opp_pool, nt=nt)


def _solve_one(args):
    si, st, budget_s, seed = args
    w = _W
    cat = w["cat"]
    r_pool = w["opp_by_round"].get(int(st.get("round") or 1)) or w["opp_pool"]
    opps_all = match_opponents_v3(st, r_pool, limit=80)
    s_opps = opps_all[0::2] if len(opps_all) >= 24 else opps_all
    c_opps = opps_all[1::2] if len(opps_all) >= 24 else opps_all

    cold = strip_positions_to_inventory(st)
    res = solve_board_v3(
        cold, s_opps,
        seed=seed + si * 977,
        budget_s=budget_s,
        n_threads=w["nt"],
        stage_fights=(32, 64, 160),
        lns_proposals_per_round=64,
        lns_eval_k=24,
        surrogate_fn=w["surr"],
        affinity_placer=w["aff"],
        spatial_policy=w["pol"],
        opp_cache=w["cache"],
    )
    ai_b = res["board"]
    if not is_valid_layout_v3(ai_b, cat):
        return None
    ref_b = {
        **st,
        "items": [strip_entry_v3(e, keep_placement=True) for e in st["items"]],
        "storage": [strip_entry_v3(e, keep_placement=False) for e in (st.get("storage") or [])],
    }
    sched = build_crn_schedule(c_opps, 64, seed=seed + si * 313 + 9)
    evs = evaluate_candidates_batch(st, [ref_b, ai_b], sched, bag_keys=cat.bag_keys, opp_cache=w["cache"], n_threads=w["nt"])
    h_wr, a_wr = float(evs[0]["win_rate"]), float(evs[1]["win_rate"])
    row = {
        "state": {
            "name": st.get("name"),
            "character": st.get("character"),
            "round": int(st.get("round") or 1),
            "rating": float(st.get("rating") or 400.0),
            "health_override": st.get("health_override"),
            "base_max_stamina": st.get("base_max_stamina"),
            "snapshot_stamina": st.get("snapshot_stamina"),
            "class_modifiers": st.get("class_modifiers") or {},
        },
        "candidates": [
            {
                "items": [strip_entry_v3(e, keep_placement=True) for e in ref_b["items"]],
                "storage": [strip_entry_v3(e, keep_placement=False) for e in ref_b["storage"]],
                "origin": "human_ref",
                "win_rate": round(h_wr, 5),
                "hp_margin": round(float(evs[0]["hp_margin"]), 5),
            },
            {
                "items": [strip_entry_v3(e, keep_placement=True) for e in ai_b["items"]],
                "storage": [strip_entry_v3(e, keep_placement=False) for e in (ai_b.get("storage") or [])],
                "origin": "champ_teacher",
                "win_rate": round(a_wr, 5),
                "hp_margin": round(float(evs[1]["hp_margin"]), 5),
            },
        ],
    }
    return json.dumps(row, separators=(",", ":")), (a_wr - h_wr) * 100.0, int(a_wr >= h_wr - 1e-6)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-states", type=int, default=1600)
    ap.add_argument("--reaper-frac", type=float, default=0.55)
    ap.add_argument("--budget-s", type=float, default=2.2)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=18)
    ap.add_argument("--seed", type=int, default=20261260)
    ap.add_argument("--out", type=Path, default=OUTPUT_V3_DIR / "datasets" / "train_champ_distill_1110.jsonl")
    args = ap.parse_args()

    pool = load_train_pool(corpus="1110")
    rng = random.Random(args.seed)
    # 55% Reaper across all rounds (heavy R13-18) + 45% other 6 classes (heavy R16-18)
    reaper_b = [b for b in pool["boards"] if b["character"] == "Reaper"]
    other_b = [b for b in pool["boards"] if b["character"] != "Reaper"]

    def _pick_strat(rows, k, w_early, w_mid):
        e = [b for b in rows if b["round"] <= 12]
        m = [b for b in rows if 13 <= b["round"] <= 15]
        l = [b for b in rows if b["round"] >= 16]
        for x in (e, m, l):
            x.sort(key=lambda b: (int(float(b.get("rating") or 0) >= 400.0), rng.random()), reverse=True)
        ne = int(k * w_early); nm = int(k * w_mid); nl = k - ne - nm
        return e[:ne] + m[:nm] + l[:nl]

    n_reap = int(args.n_states * args.reaper_frac)
    chosen = _pick_strat(reaper_b, n_reap, 0.25, 0.25) + _pick_strat(other_b, args.n_states - n_reap, 0.10, 0.20)
    rng.shuffle(chosen)

    ck = OUTPUT_V3_DIR / "checkpoints"
    surr_s = f"{ck / 'v5_r4_best.pt'},{ck / 'v5_r5_best.pt'}"
    aff_s = str(ck / "affinity_r5_best.pt")
    pol_s = str(ck / "spatial_policy_v5_r5.pt")
    sim_t = max(1, args.threads // max(1, args.workers))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    deltas = []
    wins = 0
    done = 0
    tasks = [(i, st, args.budget_s, args.seed) for i, st in enumerate(chosen)]
    with args.out.open("w", encoding="utf-8") as fout:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_w,
            initargs=(surr_s, aff_s, pol_s, pool["opp_by_round"], pool["opponents"], sim_t),
        ) as ex:
            futs = [ex.submit(_solve_one, t) for t in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                done += 1
                if res is not None:
                    ln, dpp, wflag = res
                    fout.write(ln + "\n")
                    deltas.append(dpp)
                    wins += wflag
                if done % 50 == 0 or done == len(chosen):
                    fout.flush()
                    print(
                        f"[distill_harvest] {done:4d}/{len(chosen)} | avg_delta={np.mean(deltas):+.2f}pp (beat_or_tie={wins}/{done}) | wall={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
