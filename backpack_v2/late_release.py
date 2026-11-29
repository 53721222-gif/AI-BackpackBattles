"""Choose a trained late-game arm and verify end-to-end latency."""
from __future__ import annotations

import argparse
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
from urllib.request import Request, urlopen

from backpack_ai.board import validate_layout
from backpack_ai.joint_benchmark import seeded
from backpack_ai.joint_data import file_digest, match_panel
from backpack_ai.provenance import atomic_json
from backpack_v2.gems import check_gem_inventory
from backpack_v2.late_data import METHODS, ROOT
from backpack_v2.late_experiment import benchmark, checked_read, read
from backpack_v2.solver import ACTIVE_RELEASE
from engine.data import load_items


def _stage_args(args, output, *, limit=None, surrogate=None, policy=None):
    return argparse.Namespace(frozen=args.frozen, oracle=args.oracle, stage="candidate", role="validation",
                              output=output, limit=limit, fights=128, method=args.method,
                              surrogate=surrogate, policy=policy, validation_gate=None,
                              workers=args.workers, threads=args.threads)


def _score(report):
    return report["slices"]["r16_18"]["candidate"]["vs_v3"]["mean"]


def choose(args):
    models = read(args.models)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    report = benchmark(_stage_args(args, root / "search-only", limit=args.limit))
    successes = [(_score(report), "search-only", None, None)]
    all_rows = [{"arm": "search-only", "r16_18_delta": _score(report)}]
    base_regret = models["baseline"]["top8_regret_pp"]
    for entry in models["models"]:
        seed = entry["seed"]
        surrogate = Path(entry["surrogate"]).resolve()
        for arm, policy in (("value", None), ("distilled", Path(entry["policy"]).resolve())):
            tag = f"{arm}-{seed}"
            report = benchmark(_stage_args(args, root / tag, limit=args.limit, surrogate=surrogate, policy=policy))
            delta = _score(report)
            all_rows.append({"arm": tag, "r16_18_delta": delta, "ranking_regret_pp": entry["ranking"]["top8_regret_pp"]})
            if entry["ranking"]["top8_regret_pp"] <= base_regret:
                successes.append((delta, tag, surrogate, policy))
            atomic_json(root / "comparison.json", all_rows)
    _, tag, surrogate, policy = max(successes, key=lambda entry: entry[0])
    report = benchmark(_stage_args(args, root / "validation-full", surrogate=surrogate, policy=policy))
    result = {"selected": tag, "method": args.method, "surrogate": str(surrogate) if surrogate else None,
              "policy": str(policy) if policy else None, "gate": report["gate"]}
    atomic_json(root / "selection.json", result)
    return result


def _late_sample(references, count):
    rows = [board for board in references if board["round"] >= 13]
    buckets = {}
    for board in sorted(rows, key=lambda row: (-row["round"], seeded("latency", row["name"]))):
        buckets.setdefault(board["character"], []).append(board)
    result = []
    while len(result) < min(count, len(rows)):
        for group in buckets.values():
            if group and len(result) < count:
                result.append(group.pop(0))
    return result


def latency(args):
    selection = read(args.selection)
    if not selection["gate"]["passed"] and not args.limit:
        raise ValueError("latency acceptance requires a validated model or an explicitly limited smoke run")
    method = selection["method"]
    if method not in METHODS[1:]:
        raise ValueError("unsupported candidate")
    checks = {str(Path(selection[name])): file_digest(Path(selection[name]))
              for name in ("surrogate", "policy") if selection.get(name)}
    if selection["gate"]["candidate_hashes"] != checks:
        raise ValueError("candidate checkpoints changed")
    paths = {name: Path(selection[name]) if selection[name] else args.frozen / filename for name, filename in
             (("surrogate", "surrogate_v3_best.pt"), ("policy", "policy_v3.pt"))}
    boards = _late_sample(checked_read(args.frozen, "references-validation.json"), args.limit or 42)
    search_bank = checked_read(args.frozen, "search-validation.json")
    return measure_latency(args, method, paths, boards, search_bank, checks)


def measure_latency(args, method, paths, boards, search_bank, checks):
    from web_tool.server import AppRuntime, FastHTTPServer, VisualizerHandler
    db = load_items()
    runtime = AppRuntime(surrogate_ckpt=paths["surrogate"], policy_ckpt=paths["policy"],
                         placement_method=method, n_threads=args.threads, max_budget_s=args.budget,
                         relations=paths.get("relations"), reward_policy=paths.get("reward_policy"))
    server = FastHTTPServer(("127.0.0.1", 0), partial(VisualizerHandler, runtime=runtime))
    service = threading.Thread(target=server.serve_forever)
    service.start()
    rows = []
    try:
        with TemporaryDirectory(prefix="backpack-late-latency-") as temp:
            work = Path(temp)
            env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            for board in boards:
                inventory = [{k: v for k, v in entry.items() if k not in ("at", "r")} for entry in board["items"]]
                source = {**board, "items": inventory}
                search, _ = match_panel(board, search_bank, "search")
                atomic_json(work / "input.json", source)
                atomic_json(work / "opponents.json", search)
                command = [sys.executable, "-B", "-m", "backpack_v2.solver", "--input", str(work / "input.json"),
                           "--opponents", str(work / "opponents.json"), "--output", str(work / "output.json"),
                           "--method", method, "--live", "--budget", str(args.budget), "--threads", str(args.threads),
                           "--device", "cpu", "--surrogate", str(paths["surrogate"]), "--policy", str(paths["policy"])]
                for key, flag in (("relations", "--relations"), ("reward_policy", "--reward-policy")):
                    if key in paths:
                        command.extend([flag, str(paths[key])])
                cli = {"valid": False}
                start = time.monotonic()
                try:
                    subprocess.run(command, cwd=ROOT, env=env, capture_output=True, check=True, timeout=35)
                    result = read(work / "output.json")
                    check_gem_inventory(result["board"], source)
                    cli["valid"] = validate_layout(result["board"]["items"], db).valid
                except (subprocess.SubprocessError, ValueError, FileNotFoundError) as exc:
                    cli["error"] = str(exc)
                cli["seconds"] = time.monotonic() - start
                # The web entry accepts explicit slots and loose gems, as the browser does.
                payload = {"character": board["character"], "round": board["round"], "budget_s": args.budget,
                           "seed": seeded(board["name"]), "items": inventory}
                request = Request(f"http://127.0.0.1:{server.server_port}/api/solve", method="POST",
                                  data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
                web = {"valid": False}
                start = time.monotonic()
                try:
                    with urlopen(request, timeout=35) as response:
                        result = json.load(response)
                    check_gem_inventory(result["board"], {"items": inventory})
                    web["valid"] = result["valid"] and validate_layout(result["board"]["items"], db).valid
                except (OSError, ValueError, KeyError) as exc:
                    web["error"] = str(exc)
                web["seconds"] = time.monotonic() - start
                rows.append({"round": board["round"], "name": board["name"], "cli": cli, "web": web})
                atomic_json(args.output / "rows.json", rows)
                print(f'{len(rows)}/{len(boards)} R{board["round"]} cli={cli["seconds"]:.2f}s web={web["seconds"]:.2f}s', flush=True)
    finally:
        server.shutdown()
        server.server_close()
        service.join()
    summary = {}
    for channel in ("cli", "web"):
        results = [row[channel] for row in rows]
        times = sorted(result["seconds"] for result in results)
        summary[channel] = {"n": len(results), "p95_s": times[min(len(times) - 1, int(len(times) * 0.95))],
                            "max_s": max(times), "over_30_s": sum(value > 30 for value in times),
                            "invalid": sum(not result["valid"] for result in results)}
    report = {"method": method, "native_library": get_simulator_library(), "split": read(args.frozen / "manifest.json")["split_digest"],
              "candidate_hashes": checks, "passed": not args.limit and len(rows) == 42
              and all(not value["over_30_s"] and not value["invalid"] for value in summary.values()),
              "channels": summary}
    atomic_json(args.output / "report.json", report)
    return report


def promote(args):
    """Point the local default at the tested files after all acceptance checks."""
    selection = read(args.selection)
    validation = selection["gate"]
    formal = read(args.holdout)["gate"]
    regression = read(args.regression)
    timing = read(args.latency)
    required = {"method": selection["method"], "split": validation["split"],
                "candidate_hashes": validation["candidate_hashes"]}
    for gate in (validation, formal, regression["gate"], timing):
        if any(gate.get(k) != value for k, value in required.items()):
            raise ValueError("release reports refer to different artifacts")
    if (not validation["passed"] or not formal["passed"] or not timing["passed"]
            or formal["role"] != "heldout" or regression["gate"]["role"] != "regression"
            or regression["slices"]["r1_12"]["candidate"]["vs_v3"]["ci95"][0] < -0.01
            or regression["r16_18_latency"]["candidate"]["over_30_s"]):
        raise ValueError("acceptance gates did not pass")
    expected = read(args.frozen / "manifest.json")
    version = get_simulator_library()
    if version != formal["native_library"] or version != timing["native_library"] or expected["split_digest"] != formal["split"]:
        raise ValueError("release gates do not match the current simulator or split")
    paths, checksums = {}, {}
    for name, default in (("surrogate", "surrogate_v3_best.pt"), ("policy", "policy_v3.pt")):
        path = Path(selection[name]).resolve() if selection[name] else (args.frozen / default).resolve()
        checksum = file_digest(path)
        saved = formal["candidate_hashes"].get(str(path)) if selection[name] else expected["files"][default]
        if saved != checksum:
            raise ValueError(f"accepted checkpoint changed: {path}")
        paths[name], checksums[name] = str(path), checksum
    manifest = {"version": "1.1.9b", **paths, "method": required["method"], "checkpoints": checksums, "native_library": version,
                "reports": {name: file_digest(getattr(args, name)) for name in ("selection", "holdout", "regression", "latency")}}
    atomic_json(ACTIVE_RELEASE, manifest)
    return manifest


def get_simulator_library():
    from native_sim.sim import get_simulator

    return file_digest(Path(get_simulator().lib._name))

def campaign(args):
    """Resume the training and acceptance stages from completed pilot inputs."""
    from backpack_v2.late_training import harvest, train

    if read(args.ablation)["n"] != 128:
        raise ValueError("the development ablation is incomplete")
    teacher = read(args.teacher)["teacher_gate"]
    if not read(args.pilot / "report.json").get("full") or read(args.pilot / "report.json")["states"] != 320:
        raise ValueError("the 320-state pilot has not completed")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)

    def progress(stage, **details):
        atomic_json(root / "progress.json", {"stage": stage, "teacher_gate": teacher, **details})

    def collect(scope, output):
        if (output / "report.json").exists():
            report = read(output / "report.json")
            expected = {"validation": 256, "expansion": 1680}[scope]
            if report.get("full") and report.get("states") == expected:
                return
            raise ValueError(f"incomplete {scope} artifacts in {output}")
        harvest(argparse.Namespace(frozen=args.frozen, output=output, oracle=args.oracle,
                                  teacher_report=args.teacher, scope=scope, limit=None, budget=args.label_budget,
                                  workers=args.workers, threads=args.threads))

    progress("validation-labels")
    validation = root / "labels-validation"
    collect("validation", validation)
    train_data = args.pilot / "labels.jsonl"
    progress("pilot-training")
    pilot_models = root / "pilot-models"
    train(argparse.Namespace(frozen=args.frozen, output=pilot_models, train=train_data,
                             val=validation / "labels.jsonl", epochs=4, seeds=[17, 29, 43]))
    models = pilot_models
    if teacher["passed"]:
        progress("expansion-labels")
        expansion = root / "labels-expansion"
        collect("expansion", expansion)
        merged = root / "train-2000.jsonl"
        temporary = merged.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            for source in (train_data, expansion / "labels.jsonl"):
                with source.open("rb") as reader:
                    while chunk := reader.read(1024 * 1024):
                        stream.write(chunk)
        temporary.replace(merged)
        progress("expansion-training")
        models = root / "models"
        train(argparse.Namespace(frozen=args.frozen, output=models, train=merged,
                                 val=validation / "labels.jsonl", epochs=4, seeds=[17, 29, 43]))
    progress("model-selection")
    diagnostic = read(args.matched or args.ablation)
    methods = diagnostic["slices"]["r16_18"]
    mode = max(METHODS[1:], key=lambda name: methods[name]["vs_v3"]["mean"])
    selection_dir = root / "selection"
    selection = choose(argparse.Namespace(frozen=args.frozen, output=selection_dir, oracle=args.oracle,
                       models=models / "report.json", method=mode, limit=48, workers=args.workers, threads=args.threads))
    if not selection["gate"]["passed"]:
        progress("stopped-at-validation", selection=selection)
        return read(root / "progress.json")
    progress("latency", selection=selection)
    selected = selection_dir / "selection.json"
    timing = root / "latency"
    timing_args = argparse.Namespace(selection=selected, frozen=args.frozen, output=timing, limit=None, budget=28,
                                    threads=args.threads)
    timing_report = read(timing / "report.json") if (timing / "report.json").exists() else latency(timing_args)
    if not timing_report["passed"]:
        progress("stopped-at-latency", selection=selection)
        return read(root / "progress.json")
    progress("formal", selection=selection)
    for role in ("heldout", "regression"):
        evaluation = argparse.Namespace(frozen=args.frozen, oracle=args.oracle, stage="candidate", role=role,
                         output=root / role, limit=None, fights=128, method=mode,
                         surrogate=Path(selection["surrogate"]) if selection["surrogate"] else None,
                         policy=Path(selection["policy"]) if selection["policy"] else None,
                         validation_gate=selected, workers=args.workers, threads=args.threads)
        report = benchmark(evaluation)
        if role == "heldout" and not report["gate"]["passed"]:
            progress("stopped-at-formal", selection=selection)
            return read(root / "progress.json")
    release = promote(argparse.Namespace(frozen=args.frozen, selection=selected, holdout=root / "heldout/report.json",
                                        regression=root / "regression/report.json", latency=timing / "report.json"))
    progress("promoted", release=release)
    return read(root / "progress.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    selection = phases.add_parser("choose")
    selection.add_argument("--models", type=Path, required=True)
    selection.add_argument("--oracle", type=Path, required=True)
    selection.add_argument("--method", choices=METHODS[1:], required=True)
    selection.add_argument("--workers", default=5, type=int)
    measure = phases.add_parser("latency")
    measure.add_argument("--selection", type=Path, required=True)
    measure.add_argument("--budget", type=float, default=28)
    workflow = phases.add_parser("campaign")
    for name in ("frozen", "output", "oracle", "pilot", "ablation", "teacher"):
        workflow.add_argument("--" + name, type=Path, required=True)
    workflow.add_argument("--matched", type=Path)
    workflow.add_argument("--label-budget", type=float, default=60)
    workflow.add_argument("--workers", type=int, default=6)
    workflow.add_argument("--threads", type=int, default=1)
    release = phases.add_parser("promote")
    for name in ("frozen", "selection", "holdout", "regression", "latency"):
        release.add_argument("--" + name, type=Path, required=True)
    for phase in (selection, measure):
        phase.add_argument("--frozen", type=Path, required=True)
        phase.add_argument("--output", type=Path, required=True)
        phase.add_argument("--limit", type=int)
        phase.add_argument("--threads", default=1, type=int)
    args = parser.parse_args()
    if args.phase == "choose":
        args.limit = args.limit or 48
        report = choose(args)
    elif args.phase == "latency":
        report = latency(args)
    elif args.phase == "promote":
        report = promote(args)
    else:
        report = campaign(args)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
