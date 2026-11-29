"""Run a frozen placement exam, observing search without adding proposals or training."""
import argparse
from collections import Counter
import ctypes
import json
from pathlib import Path
import re
import struct
import time

import torch

from backpack_ai.board import validate_layout
from backpack_ai.budget import schedule
from backpack_ai.joint_benchmark import seeded
from backpack_ai.joint_data import file_digest, match_panel
from backpack_ai.provenance import atomic_json, digest
from backpack_v2.board_ops import assemble_for_sim
from backpack_v2.candidate_audit import CandidateAudit
from backpack_v2.gems import check_gem_inventory
from backpack_v2.solver import load_solver_context, solve_state, ACTIVE_RELEASE
from backpack_v2.stage0_benchmark import ROOT, OUT, prepare, check_rules
from engine.data import load_items
from native_sim.sim import get_simulator


def read(path):
    return json.loads(path.read_text())


def event_probe(board, opponent, seed, *, live=False, horizon=15):
    """Use existing serial C++ debug events, outside the online budget and race."""
    from simulator.gd_core_engine import kernel
    const = kernel()["CoreConst"]
    sim = get_simulator()
    lib = sim.lib
    lib.gd_sim_set_dbg_events.argtypes = [ctypes.c_int32]
    lib.gd_sim_dbg_event_count.restype = ctypes.c_int32
    lib.gd_sim_dbg_event_line.argtypes = [ctypes.c_int32]
    lib.gd_sim_dbg_event_line.restype = ctypes.c_char_p
    counts, first = Counter(), {}
    pattern = re.compile(r"ts=f:([0-9a-f]+)\|type=(\d+).*?\|origin=o:item:(.*?)#(-?\d+)\|params=")
    names = {int(v): k for k, v in const.EventType.items()}
    lib.gd_sim_set_dbg_events(1)
    try:
        result = sim.run_one(assemble_for_sim(board), assemble_for_sim(opponent), seed=seed,
                             round_id=board["round"], below_master=board.get("rating", 400) < 400,
                             live_deferred=live, formal_ev_gate=500000, max_time=horizon)
        for i in range(lib.gd_sim_dbg_event_count()):
            line = lib.gd_sim_dbg_event_line(i).decode()
            m = pattern.match(line)
            if not m:
                continue
            stamp, event, source, owner = m.groups()
            seconds = struct.unpack(">d", int(stamp, 16).to_bytes(8, "big"))[0]
            if int(owner) != int(const.Owner.PlayerInventory) or seconds > horizon:
                continue
            key = source+"/"+names.get(int(event), event)
            counts[key] += 1
            first.setdefault(key, seconds)
    finally:
        lib.gd_sim_set_dbg_events(0)
    # max_time intentionally truncates the diagnostic; its winner is never used.
    return dict(horizon_s=horizon, observed_s=min(horizon, result.combat_time),
                counts=dict(counts), first_s=first, formal_ev_capped=bool(result.formal_ev_capped))


def dynamic_checks(board, plan, rules, live):
    probes = [event_probe(board, opp, seed, live=live) for opp, seed in plan] if rules else []
    passed = []
    for probe in probes:
        passed.append(not probe["formal_ev_capped"] and all(
            probe["counts"].get(r["source"]+"/"+r["event"], 0) >= r["minimum"] for r in rules))
    return dict(passed=all(passed), passes=sum(passed), fights=len(passed), probes=probes)


def evaluate(boards, plan, *, threads, live):
    """Independent win-rate panel; incomplete fights are failures of measurement."""
    sim = get_simulator()
    opponents = [sim.pack_side(assemble_for_sim(o)) for o, _ in plan]
    pairs = []
    for board in boards:
        packed = sim.pack_side(assemble_for_sim(board))
        for opp, (_, seed) in zip(opponents, plan, strict=True):
            options = sim.make_options(seed=seed, round_id=board["round"],
                                       below_master=board.get("rating", 400) < 400,
                                       live_deferred=live, formal_ev_gate=500000)
            pairs.append((packed, opp, options))
    rows = sim.run_batch(pairs, n_threads=threads)
    output = []
    for i in range(len(boards)):
        fights = rows[i*len(plan):(i+1)*len(plan)]
        if any(r.timed_out or r.formal_ev_capped for r in fights):
            raise ValueError("Incomplete independent evaluation; do not silently score it")
        outcomes = [int(r.player_wins) for r in fights]
        output.append(dict(outcomes=outcomes, win_rate=sum(outcomes)/len(outcomes)))
    return output


def panels(state, purpose):
    role = "development" if state["split"] == "development" else "train"
    rows = read(ROOT/f"output/backpack_v2/late119b/frozen/{purpose}-{role}.json")
    query = {**state, "split": role}
    # Exclude the entire exam run and group, not only its current board.
    rows = [r for r in rows if r.get("run") != state.get("run") and r.get("group") != state.get("group")]
    pool, info = match_panel(query, rows, purpose)
    return pool, info


def summarize(case, record, *, threads, fights):
    started = time.monotonic()
    rows = record["audit"]["candidates"]
    eligible = []
    invalid = []
    db = load_items()
    for row in rows:
        geometry = check_rules(row["board"], case["rules"])
        row["mechanism_geometry"] = geometry
        if not geometry["passed"] or not row["within_budget"]:
            continue
        check_gem_inventory(row["board"], case["input"])
        if not validate_layout(row["board"]["items"], db).valid:
            invalid.append(row["id"])
            continue
        eligible.append(row)
    pool, panel_meta = panels(case["input"], "confirmation")
    plan = schedule(pool, fights, seeded("stage0-independent", case["id"]))
    # Do not reuse these three opponent identities in win-rate confirmation.
    probe_opps = pool[:3]
    probe_plan = [(o, seeded("stage0-events", case["id"], i)) for i, o in enumerate(probe_opps)]
    excluded_groups = {o["group"] for o in probe_opps}
    confirmation_pool = [o for o in pool if o["group"] not in excluded_groups]
    if not confirmation_pool:
        raise ValueError("No independent opponents after event-probe holdout")
    plan = schedule(confirmation_pool, fights, seeded("stage0-independent", case["id"]))
    live = record["runtime"]["live"]
    dynamics = {}
    for row in eligible:
        signature = digest(row["board"])
        if signature not in dynamics:
            dynamics[signature] = dynamic_checks(row["board"], probe_plan, case["dynamic"], live)
        row["mechanism_dynamic"] = dynamics[signature]
    complete = [r for r in eligible if r["mechanism_dynamic"]["passed"]]
    # Predeclare shortlist by online data/geometry; never pick the best of a 128-fight holdout.
    representatives = []
    for status in ("static_screen_rejected", "race_not_returned", "returned", "selected_unassessed", "deduplicated", "generated_unprocessed"):
        group = [r for r in complete if r["status"] == status]
        group.sort(key=lambda r: (-r.get("selection_score", -1e30), r["id"]))
        if group:
            representatives.append(group[0])
    board_list = [record["result"]["board"], case["reference"], *[r["board"] for r in representatives]]
    scores = evaluate(board_list, plan, threads=threads, live=live)
    winner_dynamic = dynamic_checks(record["result"]["board"], probe_plan, case["dynamic"], live)
    reference_dynamic = dynamic_checks(case["reference"], probe_plan, case["dynamic"], live)
    witness_board = case.get("witness_board")
    witness_dynamic = (reference_dynamic if witness_board == case["reference"] else
                       dynamic_checks(witness_board, probe_plan, case["dynamic"], live) if witness_board else None)
    shadow_live = (dynamic_checks(witness_board, probe_plan, case["dynamic"], True)
                   if witness_board and not live and not witness_dynamic["passed"] else None)
    deltas = []
    for row, score in zip(representatives, scores[2:], strict=True):
        paired = [a-b for a, b in zip(score["outcomes"], scores[0]["outcomes"], strict=True)]
        deltas.append(dict(candidate_id=row["id"], status=row["status"], **score,
                           delta_pp=100*sum(paired)/len(paired)))
    statuses = dict(Counter(r["status"] for r in complete))
    qualified_reference = bool(witness_board and check_rules(witness_board, case["rules"])["passed"] and witness_dynamic["passed"])
    if not complete:
        if shadow_live and shadow_live["passed"]:
            conclusion = "runtime_mode_blocks_witness_check_geometry_recall_separately"
        else:
            conclusion = "recall_miss" if qualified_reference else "no_complete_candidate_witness_unverified"
    elif statuses.get("returned"):
        conclusion = "complete_candidate_returned"
    elif all(r["status"] == "static_screen_rejected" for r in complete):
        conclusion = "complete_candidates_static_screened"
    else:
        conclusion = "complete_candidates_not_returned_see_status_counts"
    return dict(case_id=case["id"], name=case["name"], seed=record["seed"], conclusion=conclusion,
                generated=len(rows), generated_in_budget=sum(r["within_budget"] for r in rows),
                geometry_complete=len(eligible), mechanism_complete=len(complete), invalid_complete=invalid,
                complete_status_counts=statuses, complete_ids=[r["id"] for r in complete],
                first_complete_s=min((r["generated_s"] for r in complete), default=None),
                returned_geometry=check_rules(record["result"]["board"], case["rules"]),
                returned_dynamic=winner_dynamic, reference_dynamic=reference_dynamic,
                witness_dynamic=witness_dynamic, witness_kind=case["witness"],
                witness_shadow_live_dynamic=shadow_live,
                feasible_witness_verified=qualified_reference, online=record["result"],
                returned_independent=scores[0], reference_independent=scores[1],
                representatives= deltas, panel_metadata=panel_meta,
                confirmation_schedule=[(o["name"], s) for o, s in plan],
                event_schedule=[(o["name"], s) for o, s in probe_plan],
                offline_elapsed_s=time.monotonic()-started,
                note="Race not returned is observed selection, not proof of worse true win rate. "
                     "Three event probes must all meet thresholds. A witness failure is not infeasibility.")


def run(args):
    torch.set_num_threads(1)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    exam = prepare(output)
    sim = get_simulator()
    ctx = load_solver_context(device="cpu", n_threads=args.threads, allow_missing=False)
    if args.frozen_v3:
        frozen = ROOT/"output/backpack_v2/late119b/frozen"
        ctx = load_solver_context(surrogate_ckpt=frozen/"surrogate_v3_best.pt", policy_ckpt=frozen/"policy_v3.pt",
                                  device="cpu", n_threads=args.threads, allow_missing=False)
        from backpack_v2.late_experiment import _native_baseline
        sim = _native_baseline(frozen)
    # Resolve the same default paths as load_solver_context, then hash the exact bytes.
    checkpoints = ROOT/"output/backpack_v2/checkpoints"
    release = read(ACTIVE_RELEASE) if ACTIVE_RELEASE.exists() and not args.frozen_v3 else None
    if args.frozen_v3:
        model_paths = [frozen/"surrogate_v3_best.pt", frozen/"policy_v3.pt"]
    elif release:
        model_paths = [Path(release[n]) for n in ("surrogate", "policy")]
    else:
        model_paths = [next(checkpoints/n for n in names if (checkpoints/n).exists()) for names in
                       [("surrogate_v4_best.pt", "surrogate_v3_best.pt", "surrogate_v2_best.pt"),
                        ("policy_v4.pt", "policy_v3.pt", "policy_v2.pt")]]
    config = dict(budget_s=args.budget, threads=args.threads, device="cpu", method=ctx.default_method,
                  live=ctx.default_method != "v3", frozen_v3=args.frozen_v3,
                  simulator=str(sim.lib._name), simulator_sha256=file_digest(Path(sim.lib._name)),
                  models={str(p.relative_to(ROOT)):file_digest(p) for p in model_paths},
                  sources={str(p):file_digest(ROOT/p) for p in [Path("backpack_v2")/n for n in
                            ("solver.py", "lns.py", "semantics.py", "candidate_audit.py", "stage0_benchmark.py", "stage0_diagnose.py")]},
                  exam_digest=digest(exam), independent_fights=args.fights,
                  accounting="Wall solve_state includes opponent packing; model/catalog warmup and offline analysis separate.")
    manifest_path = output/("frozen-v3-manifest.json" if args.frozen_v3 else "manifest.json")
    if manifest_path.exists() and read(manifest_path) != config:
        raise ValueError("Run configuration changed. Use another output folder.")
    atomic_json(manifest_path, config)
    print(json.dumps(config, ensure_ascii=False), flush=True)
    for case in exam["cases"]:
        if args.case and case["id"] not in args.case:
            continue
        opponents, _ = panels(case["input"], "search")
        # Explicitly exclude confirmation/event identities from online opponents.
        confirm_pool, _ = panels(case["input"], "confirmation")
        confirm_groups = {o["group"] for o in confirm_pool}
        opponents = [o for o in opponents if o["group"] not in confirm_groups]
        if not opponents:
            raise ValueError("Search and confirmation pools overlap completely")
        for seed in args.seeds:
            folder = output/("frozen-v3" if args.frozen_v3 else "default")/case["id"]/str(seed)
            folder.mkdir(parents=True, exist_ok=True)
            path, report_path = folder/"search.json", folder/"report.json"
            if not path.exists():
                audit = CandidateAudit()
                start = time.monotonic()
                result = solve_state(case["input"], opponents, seed=seed, budget_s=args.budget,
                                     ctx=ctx, simulator=sim, live_deferred=config["live"], candidate_audit=audit)
                wall = time.monotonic()-start
                check_gem_inventory(result["board"], case["input"])
                if not validate_layout(result["board"]["items"], load_items()).valid:
                    raise ValueError("Illegal returned board")
                atomic_json(path, dict(seed=seed, runtime=config, wall_s=wall, result=result, audit=audit.export()))
                print(f"search {case['id']} seed={seed} candidates={len(audit.rows)} wall={wall:.2f}s", flush=True)
            record = read(path)
            if record["runtime"] != config:
                raise ValueError("Search cache configuration mismatch")
            if not report_path.exists():
                atomic_json(report_path, summarize(case, record, threads=args.threads, fights=args.fights))
            report = read(report_path)
            print(f"report {case['id']} seed={seed} geometry={report['geometry_complete']} complete={report['mechanism_complete']} "
                  f"statuses={report['complete_status_counts']} wr={report['returned_independent']['win_rate']:.3f} "
                  f"ref={report['reference_independent']['win_rate']:.3f}", flush=True)
    reports = [read(p) for p in output.glob(("frozen-v3" if args.frozen_v3 else "default")+"/*/*/report.json")]
    atomic_json(output/("frozen-v3-summary.json" if args.frozen_v3 else "summary.json"), dict(runtime=config, reports=reports))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--case", action="append")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--budget", type=float, default=28)
    parser.add_argument("--fights", type=int, default=128)
    parser.add_argument("--frozen-v3", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
