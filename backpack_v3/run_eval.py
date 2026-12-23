"""CLI benchmark runner for backpack_v3 models on dev_v3 and (final only) heldout."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from backpack_v3.affinity_placer import FastAffinityPlacer
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.eval_benchmark import evaluate_solver_on_split
from backpack_v3.model import V5SurrogateScorer, load_v5_checkpoint
from backpack_v3.repair_policy import NeuralRepairScorer, load_repair_policy
from backpack_v3.search import solve_board_v3
from backpack_v3.sim_backend import PackedOpponentCache, get_v3_simulator


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev_v3", choices=["dev_v3", "dev_orig", "heldout"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--budget-s", type=float, default=2.5)
    ap.add_argument("--stage-fights", type=str, default="32,64,160")
    ap.add_argument("--confirm-fights", type=int, default=128)
    ap.add_argument("--proposals", type=int, default=72)
    ap.add_argument("--eval-k", type=int, default=24)
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--surrogate", type=Path, default=None)
    ap.add_argument("--affinity", type=Path, default=None)
    ap.add_argument("--repair", type=Path, default=None)
    ap.add_argument("--uncertainty-bonus", type=float, default=0.0)
    ap.add_argument("--record-per-item", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()

    cat = get_catalog_v3()
    sim = get_v3_simulator()
    opp_cache = PackedOpponentCache(sim, cat.bag_keys)

    surrogate_fn = None
    if args.surrogate is not None and args.surrogate.exists():
        model, dev, _ = load_v5_checkpoint(args.surrogate)
        surrogate_fn = V5SurrogateScorer(model, dev, cat, uncertainty_bonus=args.uncertainty_bonus)
        print(f"[run_eval] Loaded V5 surrogate: {args.surrogate} on {dev}", flush=True)

    affinity_placer = None
    if args.affinity is not None and args.affinity.exists():
        affinity_placer = FastAffinityPlacer.from_checkpoint(args.affinity, cat=cat)
        print(f"[run_eval] Loaded CombatAffinityPlacer: {args.affinity}", flush=True)

    repair_model = None
    if args.repair is not None and args.repair.exists():
        repair_model = load_repair_policy(args.repair)
        print(f"[run_eval] Loaded UniversalRepairNet: {args.repair}", flush=True)

    sf = tuple(int(x.strip()) for x in args.stage_fights.split(","))
    assert len(sf) == 3

    def _solver(cold_state, search_opps, seed):
        rep_scorer = None
        if repair_model is not None and affinity_placer is None:
            rep_scorer = NeuralRepairScorer(repair_model, cat, rnd=float(cold_state.get("round") or 16))
        return solve_board_v3(
            cold_state,
            search_opps,
            seed=seed,
            budget_s=args.budget_s,
            n_threads=args.threads,
            stage_fights=sf,
            lns_proposals_per_round=args.proposals,
            lns_eval_k=args.eval_k,
            surrogate_fn=surrogate_fn,
            repair_scorer=rep_scorer,
            affinity_placer=affinity_placer,
            opp_cache=opp_cache,
            record_per_item=args.record_per_item,
        )

    evaluate_solver_on_split(
        args.split,
        _solver,
        tag=args.tag,
        confirm_fights=args.confirm_fights,
        n_threads=args.threads,
        base_seed=args.seed,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
