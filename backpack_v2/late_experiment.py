"""Resumable, paired late-game ablation and teacher experiments."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import time

import torch

from backpack_ai.board import validate_layout
from backpack_ai.budget import schedule
from backpack_ai.joint_benchmark import boot_delta, seeded
from backpack_ai.joint_data import file_digest, match_panel
from backpack_ai.provenance import atomic_json, digest
from backpack_ai.semantics import check_snapshot
from backpack_v2.board_ops import assemble_for_sim
from backpack_v2.gems import battle_key, check_gem_inventory
from backpack_v2.late_data import METHODS, ROOT, mechanism_tags
from backpack_v2.late_oracle import oracle_games
from backpack_v2.semantics import get_catalog
from backpack_v2.solver import load_solver_context, solve_state
from engine.data import load_items
from native_sim.sim import NativeSimulator, get_simulator


def read(path):
    return json.loads(path.read_text())


def checked_read(frozen, name):
    manifest = read(frozen / "manifest.json")
    path = frozen / name
    if file_digest(path) != manifest["files"][name]:
        raise ValueError(f"frozen file changed: {name}")
    return read(path)


@lru_cache(maxsize=6)
def _context(frozen, threads, surrogate, policy):
    torch.set_num_threads(1)
    return load_solver_context(surrogate_ckpt=surrogate or frozen / "surrogate_v3_best.pt",
                               policy_ckpt=policy or frozen / "policy_v3.pt",
                               device="cpu", n_threads=threads, allow_missing=False)


@lru_cache(maxsize=1)
def _native_baseline(frozen):
    lib = next(frozen.glob("native-v3.*"))
    expected = next(checksum for name, checksum in read(frozen / "manifest.json")["config"]["sources"].items()
                    if name.startswith("native_sim/libgdcore."))
    if file_digest(lib) != expected:
        raise ValueError("frozen v3 library changed")
    return NativeSimulator(lib)


def panel(state, rows, purpose, count, seed):
    pool, _ = match_panel(state, rows, purpose)
    return schedule(pool, count, seed)


def confirm(candidates, plan, *, threads, live, untrusted, output, details=False):
    """Confirm candidates on one ordered panel. Fall back by pair for untrusted mechanics."""
    cat, sim = get_catalog(), get_simulator()
    active = [(board, mechanism_tags(board, cat)) for board in candidates]
    packed_candidates = [sim.pack_side(assemble_for_sim(board, cat)) for board, _ in active]
    packed_opponents = [sim.pack_side(assemble_for_sim(opponent, cat)) for opponent, _ in plan]
    opponent_tags = [mechanism_tags(opp, cat) for opp, _ in plan] if untrusted else []
    oracle_jobs, pairs, order = [], [], []
    usage = [set() for _ in active]
    results = [{k: [None] * len(plan) for k in ("outcomes", "margins", "times", "oos", "acts")}
               for _ in candidates]
    for i, (board, flags) in enumerate(active):
        for j, (opponent, seed) in enumerate(plan):
            if untrusted and any(flags[name] or opponent_tags[j][name] for name in untrusted):
                oracle_jobs.append((f"c{i}-f{j}", board, opponent, seed))
                usage[i].add("oracle-1.1.9b")
            else:
                opt = sim.make_options(seed=seed, round_id=board["round"], below_master=board["rating"] < 400,
                                       live_deferred=live, formal_ev_gate=500000, record_per_item=details)
                pairs.append((packed_candidates[i], packed_opponents[j], opt))
                order.append((i, j))
                usage[i].add("native-live" if live else "native")
    for (i, j), result in zip(order, sim.run_batch(pairs, n_threads=threads) if pairs else [], strict=True):
        if result.timed_out or result.formal_ev_capped:
            board = candidates[i]
            opponent, seed = plan[j]
            oracle_jobs.append((f"c{i}-f{j}", board, opponent, seed))
            usage[i].add("oracle-1.1.9b")
            continue
        row = results[i]
        row["outcomes"][j] = int(result.player_wins)
        row["margins"][j] = result.player_hp / max(1, result.player_max_hp) - result.opponent_hp / max(1, result.opponent_max_hp)
        row["times"][j] = result.combat_time
        row["oos"][j] = result.out_of_stamina_count / max(1, result.combat_time)
        if details:
            row["acts"][j] = list(result.item_activations[:result.n_placed_items])
    if oracle_jobs:
        _, original = oracle_games(oracle_jobs, output, batch=True, live=live)
        for name, row in original.items():
            left, right = name.split("-")
            i, j = int(left[1:]), int(right[1:])
            results[i]["outcomes"][j] = int(row["winner"] == "player")
            results[i]["times"][j] = row["combat_time"]
    schedule_digest = digest([(entry["name"], seed) for entry, seed in plan])
    for i, row in enumerate(results):
        outcomes = row["outcomes"]
        if any(value is None for value in outcomes):
            raise ValueError("incomplete confirmation schedule")
        row.update({"fights": len(outcomes), "win_rate": sum(outcomes) / len(outcomes),
                    "schedule_digest": schedule_digest, "engines": sorted(usage[i])})
    return results


def _solve(board, search, method, budget, seed, ctx, frozen, *, live=False, warm=False, trace=False):
    start = time.monotonic()
    source = board if warm else {**board, "items": [{k: v for k, v in e.items() if k not in ("at", "r")}
                                                    for e in board["items"]]}
    outcome = solve_state(source, search, seed=seed, budget_s=budget, ctx=ctx, method=method,
                          simulator=_native_baseline(frozen) if method == "v3" and not live else None, live_deferred=live,
                          starting_board=board if warm else None, return_trace=trace)
    gear = outcome["board"]
    validation = validate_layout(gear["items"], load_items())
    if not validation.valid:
        raise ValueError(f'{board["name"]}: {validation.errors}')
    if method in ("gems", "joint"):
        check_gem_inventory(gear, source)
    else:
        check_snapshot(gear, source, load_items())
    outcome["end_to_end_s"] = time.monotonic() - start
    return outcome


def _report_delta(rows, method, control):
    paired = []
    for row in rows:
        if method not in row["methods"] or control not in row["methods"]:
            continue
        a, b = (row["methods"][name]["confirmation"] for name in (method, control))
        if a["schedule_digest"] != b["schedule_digest"]:
            raise ValueError("incompatible paired evidence")
        paired.append({"group": row["group"], "delta": a["win_rate"] - b["win_rate"]})
    return boot_delta(paired)


def summarize(rows, methods):
    slices = {"all": rows, "r1_12": [row for row in rows if row["round"] <= 12],
              "r13_15": [row for row in rows if 13 <= row["round"] <= 15],
              "r13_18": [row for row in rows if row["round"] >= 13],
              "r16_18": [row for row in rows if row["round"] >= 16]}
    slices.update({tag: [row for row in rows if row["tags"][tag]]
                   for tag in ("multi_gem", "four_gems", "dense", "cards", "lightsaber", "charge")})
    reports = {}
    for name, subset in slices.items():
        reference = "v3-live" if "v3-live" in methods else "v3"
        reports[name] = {method: {"vs_v3": _report_delta(subset, method, reference),
                                  "vs_human": _report_delta(subset, method, "human")}
                         for method in methods}
        if "joint" in methods and "geometry" in methods:
            reports[name]["joint_vs_geometry"] = _report_delta(subset, "joint", "geometry")
    elapsed = {}
    for method in methods:
        times = sorted(row["methods"][method]["elapsed_s"] for row in slices["r16_18"] if method in row["methods"])
        if times:
            elapsed[method] = {"n": len(times), "p95_s": times[min(len(times) - 1, int(0.95 * len(times)))],
                               "max_s": times[-1], "over_30_s": sum(value > 30 for value in times)}
    return {"n": len(rows), "slices": reports, "r16_18_latency": elapsed}


def _run_state(job):
    board, pools, frozen, output, cfg = job
    round_id, name = board["round"], board["name"]
    output = output / "states" / f"{seeded(name):08x}"
    row_path = output / "state.json"
    if row_path.exists():
        return read(row_path)
    tags = mechanism_tags(board, get_catalog())
    search_pool, _ = match_panel(board, pools["search"], "search")
    search_seed = seeded(1423, name, "search")
    live = bool(cfg["live"])
    ctx = _context(frozen, cfg["threads"], None, None)
    results = {"human": {"board": board, "end_to_end_s": 0}}
    for method, requested, budget, warm in cfg["methods"]:
        checkpoint = output / (method.replace("/", "-") + ".json")
        if checkpoint.exists():
            results[method] = read(checkpoint)
            continue
        experimental = requested != "v3"
        method_ctx = ctx
        if method == "candidate":
            method_ctx = _context(frozen, cfg["threads"], cfg["surrogate"], cfg["policy"])
        if requested == "restarts":
            # Independent in-search selection among multiple v3 60-second starts.
            ends = [_solve(board, search_pool, "v3", budget / 5, seeded(search_seed, index), ctx, frozen)
                    for index in range(5)]
            labels = panel(board, pools["labels"], "labels", 64, seeded(1423, name, "teacher-selection"))
            scores = confirm([e["board"] for e in ends], labels, threads=cfg["threads"], live=live,
                             untrusted=cfg["untrusted"], output=output / "restarts-selection")
            best = max(range(len(ends)), key=lambda index: scores[index]["win_rate"])
            outcome = {**ends[best], "end_to_end_s": sum(e["end_to_end_s"] for e in ends)}
        else:
            outcome = _solve(board, search_pool, requested, budget, search_seed, method_ctx,
                             frozen, live=live and (experimental or method == "v3-live"), warm=warm)
        results[method] = outcome
        atomic_json(checkpoint, outcome)
    confirmation = panel(board, pools["confirmation"], "confirmation", cfg["fights"],
                         seeded(1423, name, "late-confirmation"))
    scored = confirm([x["board"] for x in results.values()], confirmation, threads=cfg["threads"], live=live,
                     untrusted=cfg["untrusted"], output=output / "oracle-confirmation")
    final = {"name": name, "round": round_id, "group": board["group"], "tags": tags, "methods": {}}
    for (method, result), score in zip(results.items(), scored, strict=True):
        final["methods"][method] = {"board": result["board"], "elapsed_s": result["end_to_end_s"],
                                   "origin": result.get("origin"), "confirmation": score}
    atomic_json(row_path, final)
    return final


def _teacher_gate(report):
    late = report["slices"]["r16_18"]
    if late["joint300"]["vs_v3"]["runs"] < 10:
        return {"passed": False, "reason": "fewer than 10 late development groups"}
    for method in ("joint300", "restarts300"):
        score = late[method]["vs_v3"]
        if score["mean"] >= 0.03 and score["ci95"][0] > 0:
            return {"passed": True, "teacher": method, "score": score}
    return {"passed": False, "reason": "neither teacher reached the prespecified R16–18 threshold"}


def benchmark(args):
    frozen, output = args.frozen.resolve(), args.output.resolve()
    oracle = read(args.oracle)
    if oracle.get("library") != file_digest(Path(get_simulator().lib._name)):
        raise ValueError("directed report does not match the active native simulator")
    frozen_manifest = read(frozen / "manifest.json")
    all_untrusted = [family for family, passed in oracle["families"].items() if not passed]
    role = args.role
    records = checked_read(frozen, f"references-{role}.json")
    if args.stage == "teacher":
        # R16–18 carries the gate; other late construction types provide the curve.
        records = sorted((r for r in records if r["round"] >= 13), key=lambda r: (-r["round"], r["name"]))[:16]
    else:
        records.sort(key=lambda r: (r["round"] < 16, r["round"] < 13, r["name"]))
    selected = records[:args.limit] if args.limit else records
    panel_role = "test" if role in ("heldout", "regression") else role
    pools = {purpose: checked_read(frozen, f"{purpose}-{panel_role}.json")
             for purpose in ("search", "confirmation", "labels")}
    if args.stage == "teacher":
        methods = [("v3", "v3", 28, False), ("joint30", "joint", 30, False),
                   ("joint60", "joint", 60, False), ("joint300", "joint", 300, False),
                   ("restarts300", "restarts", 300, False), ("human-start", "joint", 30, True)]
    elif args.stage == "matched":
        methods = [("v3-live", "v3", 28, False), *[(name, name, 28, False) for name in METHODS[1:]]]
    elif args.stage == "candidate":
        methods = [("v3", "v3", 28, False), ("candidate", args.method, 28, False)]
        if panel_role == "test":
            approval = read(args.validation_gate) if args.validation_gate else {}
            if "gate" in approval:
                approval = approval["gate"]
            requested = {str(path.resolve()): file_digest(path) for path in (args.surrogate, args.policy) if path}
            if (not approval.get("passed") or approval.get("candidate_hashes") != requested
                    or approval.get("method") != args.method or not oracle["passed"]
                    or approval.get("split") != frozen_manifest["split_digest"]
                    or approval.get("native_library") != oracle["library"]
                    or approval.get("role") != "validation"
                    or args.fights != 128 or args.limit):
                raise ValueError("formal evaluation requires the validation and oracle gates and all 128 fights")
    else:
        methods = [(name, name, 28, False) for name in METHODS]
    cfg = {"threads": args.threads, "methods": methods, "live": True, "untrusted": all_untrusted,
           "fights": args.fights, "surrogate": args.surrogate, "policy": args.policy}
    run = {"role": role, "stage": args.stage, "split": frozen_manifest["split_digest"], "workers": args.workers,
           "oracle": file_digest(args.oracle), "states": [row["name"] for row in selected],
           "code": {path.name: file_digest(path) for path in (Path(__file__),
                    ROOT / "backpack_v2/lns.py", ROOT / "backpack_v2/solver.py",
                    ROOT / "backpack_v2/gems.py", ROOT / "backpack_v2/late_ops.py",
                    ROOT / "backpack_v2/semantics.py", ROOT / "backpack_v2/surrogate.py",
                    ROOT / "backpack_v2/policy.py")},
           "config": {k: str(v) if isinstance(v, Path) else v for k, v in cfg.items()}}
    run = json.loads(json.dumps(run))
    if (output / "config.json").exists() and read(output / "config.json") != run:
        raise ValueError("experiment configuration changed; use a new output directory")
    atomic_json(output / "config.json", run)
    jobs = ((board, pools, frozen, output, cfg) for board in selected)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for row in workers.map(_run_state, jobs):
            rows.append(row)
            print(f'{len(rows)}/{len(selected)} R{row["round"]} {row["name"]}', flush=True)
    report = summarize(rows, [m[0] for m in methods])
    if args.stage == "teacher":
        report["teacher_gate"] = _teacher_gate(report) if not args.limit and args.fights == 128 else {"passed": False, "reason": "partial run"}
    if args.stage == "candidate":
        from backpack_v2.late_training import release_gate
        report["gate"] = release_gate(report, oracle["passed"], complete=(not args.limit and args.fights == 128))
        report["gate"].update({"method": args.method, "role": role,
                               "split": frozen_manifest["split_digest"], "native_library": oracle["library"]})
        report["gate"]["candidate_hashes"] = {str(path.resolve()): file_digest(path) for path in (args.surrogate, args.policy) if path}
    atomic_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--stage", choices=("ablation", "matched", "teacher", "candidate"), default="ablation")
    parser.add_argument("--role", choices=("development", "validation", "heldout", "regression"), default="development")
    parser.add_argument("--workers", default=3, type=int)
    parser.add_argument("--threads", default=2, type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--fights", default=128, type=int)
    parser.add_argument("--method", choices=METHODS[1:], default="joint")
    parser.add_argument("--surrogate", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--validation-gate", type=Path)
    args = parser.parse_args()
    if args.stage != "candidate" and args.role in ("heldout", "regression"):
        parser.error("formal cohorts are reserved for the frozen candidate")
    benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
