"""Production 30s-budget anytime Backpack Battles placement solver (v2)."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Optional, Sequence

import torch

from backpack_ai.board import validate_layout
from backpack_ai.provenance import atomic_json
from backpack_ai.joint_benchmark import seeded
from backpack_ai.joint_data import file_digest, match_panel
from backpack_ai.semantics import check_snapshot
from backpack_v2.corpus_v2 import load_sealed_split
from backpack_v2.gems import check_gem_inventory, gem_inventory, prepare_gem_pool, split_gem_pool
from backpack_v2.lns import solve_board_lns
from backpack_v2.policy import CandidatePolicyNet, load_policy
from backpack_v2.semantics import get_catalog
from backpack_v2.surrogate import CKPT_DIR, PlacementValueNet, load_surrogate, pick_device

ACTIVE_RELEASE = CKPT_DIR.parent / "late119b" / "active-release.json"


def approved_release():
    """Read the locally promoted model only when its exact checkpoint bytes still match."""
    if not ACTIVE_RELEASE.exists():
        return None
    row = json.loads(ACTIVE_RELEASE.read_text())
    if row.get("version") != "1.1.9b" or row.get("method") not in ("gems", "geometry", "joint"):
        raise ValueError("invalid late placement release manifest")
    from native_sim.sim import get_simulator

    if file_digest(Path(get_simulator().lib._name)) != row["native_library"]:
        raise ValueError("promoted placement simulator changed")
    for name in ("surrogate", "policy"):
        path = Path(row[name])
        if file_digest(path) != row["checkpoints"][name]:
            raise ValueError(f"promoted placement checkpoint changed: {path}")
    return row


@dataclass
class SolverContext:
    surrogate: Optional[PlacementValueNet] = None
    surr_device: Optional[torch.device] = None
    policy_net: Optional[CandidatePolicyNet] = None
    pol_device: Optional[torch.device] = None
    n_threads: int = 10
    default_method: str = "v3"
    reward_library: object = None
    reward_model: object = None


def load_solver_context(
    *,
    surrogate_ckpt: Optional[Path] = None,
    policy_ckpt: Optional[Path] = None,
    device: Optional[str] = None,
    n_threads: int = 10,
    allow_missing: bool = True,
    relations: Optional[Path] = None,
    reward_policy: Optional[Path] = None,
) -> SolverContext:
    """Load surrogate V(x) and candidate policy checkpoints once for fast batched inference."""
    dev = pick_device(device)
    release = approved_release() if surrogate_ckpt is None and policy_ckpt is None else None
    if release:
        surrogate_ckpt, policy_ckpt = (Path(release[name]) for name in ("surrogate", "policy"))
    s_path = surrogate_ckpt
    if s_path is None:
        v4_s = CKPT_DIR / "surrogate_v4_best.pt"
        v3_s = CKPT_DIR / "surrogate_v3_best.pt"
        s_path = v4_s if v4_s.exists() else (v3_s if v3_s.exists() else (CKPT_DIR / "surrogate_v2_best.pt"))

    p_path = policy_ckpt
    if p_path is None:
        v4_p = CKPT_DIR / "policy_v4.pt"
        v3_p = CKPT_DIR / "policy_v3.pt"
        p_path = v4_p if v4_p.exists() else (v3_p if v3_p.exists() else (CKPT_DIR / "policy_v2.pt"))

    surr: Optional[PlacementValueNet] = None
    s_dev: Optional[torch.device] = None
    if s_path.exists():
        surr, s_dev = load_surrogate(s_path, device=dev)
    if surr is None and not allow_missing:
        raise FileNotFoundError(f"Missing/incompatible surrogate checkpoint: {s_path}")

    # Step-by-step candidate scoring inside construct_layout_policy makes thousands of tiny
    # forward calls; running policy_net on CPU avoids MPS host<->device synchronization stalls.
    pol: Optional[CandidatePolicyNet] = None
    p_dev: Optional[torch.device] = None
    if p_path.exists():
        p_dev = torch.device("cpu")
        pol, _ = load_policy(p_path, device=p_dev)
    if pol is None and not allow_missing:
        raise FileNotFoundError(f"Missing/incompatible policy checkpoint: {p_path}")

    library = reward_model = None
    if relations or reward_policy:
        from backpack_v2.reward_policy import Library, RewardPolicy
        if not relations:
            raise ValueError("reward checkpoint requires a relation library")
        library = Library(json.loads(relations.read_text()))
        if reward_policy:
            reward_model = RewardPolicy()
            reward_model.load_state_dict(torch.load(reward_policy, map_location="cpu", weights_only=True)["model"])
            reward_model.eval()

    return SolverContext(
        surrogate=surr,
        surr_device=s_dev,
        policy_net=pol,
        pol_device=p_dev,
        n_threads=n_threads,
        reward_library=library, reward_model=reward_model,
        default_method=release["method"] if release else "v3",
    )


def solve_state(
    state: dict,
    search_opponents: Sequence[dict],
    *,
    seed: int = 1,
    budget_s: Optional[float] = None,
    ctx: Optional[SolverContext] = None,
    stage_fights: tuple[int, ...] = (8, 20, 44),
    return_trace: bool = False,
    method: Optional[str] = None,
    live_deferred: bool = True,
    simulator=None,
    starting_board: Optional[dict] = None,
    proposal_builder=None,
    late_neighbors=None,
    legacy_stamina=False,
    candidate_audit=None,
    resource_repair: bool | str = False,
    speed: str = "full",
    active_fusions=None,
) -> dict:
    """Solve one BPB state within <=30s using Surrogate + Policy + Hole-Punch Dual-Layer LNS + CRN Racing."""
    solve_started = time.monotonic()
    if speed not in ("quick", "round", "full"):
        raise ValueError("speed must be quick, round or full")
    budget_s = float(budget_s if budget_s is not None else {"quick":1.2,"round":5.0,"full":28.0}[speed])
    if budget_s <= 0:
        raise ValueError("budget_s must be positive")
    if ctx is None:
        ctx = load_solver_context(allow_missing=True)
    if method is None:
        method = ctx.default_method
    public_method = method
    if method in ("reward-B", "reward-C", "reward-D"):
        from backpack_v2.reward_policy import cold_inventory, propose
        state = cold_inventory(state)
        if method != "reward-B":
            if ctx.reward_library is None or (method == "reward-D" and ctx.reward_model is None):
                raise ValueError("missing experiment library or trained policy")
            model = ctx.reward_model if method == "reward-D" else None
            @torch.no_grad()
            def proposal_builder(source, rng, bag_pool):
                return propose(source, rng, ctx.reward_library, model, bag_pool)[0]
        method, live_deferred = "joint", True
    if method not in ("v3", "gems", "geometry", "joint"):
        raise ValueError(f"unknown placement method: {method}")
    rearrange = method in ("gems", "joint")
    enhanced = method in ("geometry", "joint")
    has_pool = "gem_pool" in state
    if rearrange or has_pool:
        gem_inventory(state)
        state = prepare_gem_pool(state)
    incremental = bool(active_fusions) or speed != "full" or (starting_board is not None and method == "v3")
    if incremental and (method != "v3" or resource_repair or proposal_builder is not None or late_neighbors is not None):
        raise ValueError("incremental speed modes currently require v3 and no experimental repair/proposal hooks")
    # Use a 0.5s safety margin under hard budget for outer serialization / setup overhead
    repair_engine = None
    if resource_repair:
        if not live_deferred:
            raise ValueError("resource repair requires aligned live simulation")
        if resource_repair in ("stage2_1", "stage2_2"):
            from backpack_v2.resource_repair21 import ResourceRepair21, ResourceRepair22
            repair_engine = (ResourceRepair22 if resource_repair == "stage2_2" else ResourceRepair21)(seed=seed)
        else:
            from backpack_v2.resource_repair import ResourceRepair
            repair_engine = ResourceRepair(seed=seed)
    inner_budget = max(1.0, float(budget_s) - 0.5 - (time.monotonic() - solve_started))
    if incremental:
        from backpack_v2.warm_start import solve_incremental
        result = solve_incremental(state,search_opponents,previous=starting_board,ctx=ctx,seed=seed,
            deadline=solve_started+budget_s-min(.10,budget_s*.05),budget_s=budget_s,speed=speed,
            live_deferred=live_deferred,simulator=simulator,candidate_audit=candidate_audit,return_trace=return_trace,active_fusions=active_fusions)
    else:
        result = solve_board_lns(
            state,
            search_opponents,
            seed=seed,
            time_budget_s=inner_budget,
            surrogate=ctx.surrogate,
            surr_device=ctx.surr_device,
            policy_net=ctx.policy_net,
            pol_device=ctx.pol_device,
            n_threads=ctx.n_threads,
            stage_fights=stage_fights,
            return_trace=return_trace,
            gem_rearrange=rearrange,
            geometry_plus=enhanced,
            guarded=method != "v3" or live_deferred,
            live_deferred=live_deferred,
            simulator=simulator,
            starting_board=starting_board,
            proposal_builder=proposal_builder,
            late_neighbors=late_neighbors,
            legacy_stamina=legacy_stamina,
            candidate_audit=candidate_audit,
            resource_repair=repair_engine,
        )
    result["method"] = public_method
    result["simulation_mode"] = "live-1.1.9b" if live_deferred else "legacy-no-deferred"
    if repair_engine is not None:
        result["resource_repair"] = repair_engine.export()
    if has_pool or rearrange:
        check_gem_inventory(result["board"], state)
        result["board"] = split_gem_pool(result["board"])
        for entry in result.get("trace", []):
            entry["board"] = split_gem_pool(entry["board"])
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="development", choices=["development", "validation", "test"])
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--budget", type=float, default=28.0)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--surrogate", type=Path, default=None)
    ap.add_argument("--policy", type=Path, default=None)
    ap.add_argument("--method", choices=("v3", "gems", "geometry", "joint","reward-B","reward-C","reward-D"))
    ap.add_argument("--relations", type=Path)
    ap.add_argument("--reward-policy", type=Path)
    ap.add_argument("--input", type=Path)
    ap.add_argument("--opponents", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--seed", type=int, default=1)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", default=True,
                      help="Process game frame-end callbacks (default)")
    mode.add_argument("--legacy-deferred", action="store_false", dest="live",
                      help="Historical experiments only: suppress frame-end callbacks")
    ap.add_argument("--device", choices=("cpu", "mps", "cuda"))
    args = ap.parse_args()

    from engine.data import load_items

    item_db = load_items()
    _ = get_catalog()
    if args.input and not args.opponents:
        ap.error("--input requires --opponents")
    ctx = load_solver_context(
        surrogate_ckpt=args.surrogate,
        policy_ckpt=args.policy,
        n_threads=args.threads,
        device=args.device,
        allow_missing=not bool(args.input),
        relations=args.relations, reward_policy=args.reward_policy,
    )
    print(
        f"[solver] surrogate={'loaded' if ctx.surrogate else 'none'} | "
        f"policy={'loaded' if ctx.policy_net else 'none'} | threads={ctx.n_threads}"
    )

    if args.input:
        source = json.loads(args.input.read_text())
        opponents = json.loads(args.opponents.read_text())
        result = solve_state(source, opponents, seed=args.seed, budget_s=args.budget, ctx=ctx,
                             method=args.method, live_deferred=args.live)
        validation = validate_layout(result["board"]["items"], item_db)
        if not validation.valid:
            raise ValueError(validation.errors)
        if "gem_pool" in source or result["method"] in ("gems", "joint","reward-B","reward-C","reward-D"):
            check_gem_inventory(result["board"], source)
        else:
            check_snapshot(result["board"], source, item_db)
        if args.output:
            atomic_json(args.output, result)
        else:
            print(json.dumps(result, ensure_ascii=False))
        return 0

    split = load_sealed_split(args.role)
    for st in split["inventories"][: args.limit]:
        search_pool, _ = match_panel(st, split["search"], "search")
        s_seed = seeded(1423, st["name"], "search")
        res = solve_state(st, search_pool, seed=s_seed, budget_s=args.budget, ctx=ctx, method=args.method,
                          live_deferred=args.live)
        b = res["board"]
        v = validate_layout(b["items"], item_db)
        if res["method"] in ("gems", "joint","reward-B","reward-C","reward-D"):
            check_gem_inventory(b, st)
        else:
            check_snapshot(b, st, item_db)
        print(
            f"{st['name']} r={st['round']} {st['character']} valid={v.valid} "
            f"search_wr={res['win_rate']:.3f} margin={res['mean_margin']:+.3f} "
            f"n={res['eval_count']} origin={res['origin']} uniq={res['unique_seen']} "
            f"sims={res['total_sims']} t={res['elapsed_s']:.2f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
