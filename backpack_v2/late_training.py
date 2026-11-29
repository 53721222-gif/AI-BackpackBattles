"""Independent late-game labels, three-seed distillation, and release gates."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

import numpy as np
import torch

from backpack_ai.joint_benchmark import seeded
from backpack_ai.joint_data import file_digest, match_panel
from backpack_ai.provenance import atomic_json, digest
from backpack_v2.board_ops import assemble_for_sim, is_valid_layout_fast
from backpack_v2.data_gen import _compact_state
from backpack_v2.gems import battle_key, check_gem_inventory, gem_neighbors, prepare_gem_pool, split_gem_pool
from backpack_v2.late_data import ROOT
from backpack_v2.late_experiment import _context, _solve, checked_read, confirm, panel, read
from backpack_v2.late_ops import anchor_repairs
from backpack_v2.policy import train_policy_imitation
from backpack_v2.semantics import get_catalog
from backpack_v2.surrogate import evaluate_gate2, load_cf_groups, load_surrogate, train_surrogate
from native_sim.sim import get_simulator


def _safe_mean(seq, default=0.0):
    available = [value for value in seq if value is not None]
    return float(np.mean(available)) if available else default


def _summary(result):
    acts = [row for row in result["acts"] if row is not None]
    return {"win_rate": result["win_rate"], "hp_margin": _safe_mean(result["margins"]),
            "combat_time": _safe_mean(result["times"]), "oos_rate": _safe_mean(result["oos"]),
            "item_acts": np.mean(acts, axis=0).tolist() if acts else [],
            "eval_count": result["fights"], "outcomes": result["outcomes"], "engines": result["engines"],
            "schedule_digest": result["schedule_digest"]}


def _pairs(a, b):
    size = min(len(a), len(b))
    return np.asarray(a[:size], dtype=np.float64) - np.asarray(b[:size])


def _closest(first, second):
    difference = _pairs(first, second)
    error = difference.std(ddof=1) / np.sqrt(len(difference))
    return difference.mean() <= max(0.04, 1.96 * error)


def _candidates(board, results, cat, seed):
    rng = random.Random(seed)
    candidates = {}
    expected = prepare_gem_pool(board)

    def add(placed, origin):
        valid = is_valid_layout_fast(placed["items"], placed.get("storage") or [], cat)
        if not valid:
            return
        try:
            check_gem_inventory(placed, expected)
        except ValueError:
            return
        ordered = assemble_for_sim(split_gem_pool(placed), cat)
        candidates.setdefault(battle_key(ordered, cat), (origin, ordered))

    for origin, result in results:
        add(result["board"], origin)
    add(board, "human")
    for candidate in gem_neighbors(prepare_gem_pool(results[0][1]["board"]), rng, cat, limit=4):
        add(candidate, "same_geometry_" + candidate["_origin"])
    for candidate in anchor_repairs(results[0][1]["board"], rng, cat, limit=3):
        add(candidate, "same_gems_" + candidate["_origin"])
    traces = [entry for _, result in results for entry in result.get("trace", [])]
    traces.sort(key=lambda entry: (entry["eval_count"], entry["win_rate"]), reverse=True)
    # Add candidates that survived screening and a low-ranked, frequently tested comparison.
    if traces:
        low = min(traces, key=lambda entry: (entry["win_rate"], -entry["eval_count"]))
        add(low["board"], "hard_negative")
    for entry in traces:
        if len(candidates) >= 12:
            break
        add(entry["board"], entry["origin"])
    return list(candidates.values())[:12]


def _label(job):
    board, pools, frozen, output, cfg = job
    name = board["name"]
    folder = output / "states" / f"{seeded(name):08x}"
    path = folder / "labels.json"
    if path.exists():
        return read(path)
    threads, budget, mode = cfg["threads"], cfg["budget"], cfg["teacher"]
    ctx = _context(frozen, threads, None, None)
    seed = seeded(cfg["seed"], name, "search")
    search, _ = match_panel(board, pools["search"], "search")
    results = [("v3", _solve(board, search, "v3", 28, seed, ctx, frozen, trace=True))]
    if mode == "joint300":
        results.append(("teacher", _solve(board, search, "joint", budget, seed, ctx, frozen, live=True, trace=True)))
    else:
        starts = [_solve(board, search, "v3", budget / 5, seeded(seed, i), ctx, frozen, trace=True)
                  for i in range(5)]
        selection = panel(board, pools["search"], "search", 64, seeded(seed, "teacher-selection"))
        ratings = confirm([result["board"] for result in starts], selection, threads=threads, live=True,
                          untrusted=cfg["untrusted"], output=folder / "oracle-search")
        best = max(range(len(starts)), key=lambda i: ratings[i]["win_rate"])
        results.append(("teacher", starts[best]))
        results.append(("joint", _solve(board, search, "joint", min(28, budget), seed, ctx, frozen,
                                        live=True, trace=True)))

    if cfg["scope"] == "validation":
        purpose, source = "confirmation", pools["confirmation"]
    else:
        purpose, source = "labels", pools["labels"]
    labels_seed = seeded(cfg["seed"], name, "independent-labels")
    labels = panel(board, source, purpose, 128, labels_seed)
    full_digest = digest([(opponent["name"], fight_seed) for opponent, fight_seed in labels])
    candidates = _candidates(board, results, get_catalog(), seed)
    placed = [candidate for _, candidate in candidates]
    shallow = confirm(placed, labels[:32], threads=threads, live=True, untrusted=cfg["untrusted"],
                      output=folder / "oracle-initial", details=True)
    best = max(range(len(placed)), key=lambda i: shallow[i]["win_rate"])
    promote = [i for i, (origin, _) in enumerate(candidates) if cfg["scope"] == "validation"
               or origin in ("teacher", "v3") or _closest(shallow[best]["outcomes"], shallow[i]["outcomes"])]
    # Reuse the exact 32-fight prefix and only pay for the 96 added fights.
    deep = confirm([placed[i] for i in promote], labels[32:], threads=threads, live=True,
                   untrusted=cfg["untrusted"], output=folder / "oracle-extended", details=True)
    for result, i in zip(deep, promote, strict=True):
        for key in ("outcomes", "margins", "times", "oos", "acts"):
            shallow[i][key] += result[key]
        shallow[i]["engines"] = sorted(set(shallow[i]["engines"] + result["engines"]))
        shallow[i]["fights"] = 128
        shallow[i]["win_rate"] = sum(shallow[i]["outcomes"]) / 128
        shallow[i]["schedule_digest"] = full_digest
    scores = []
    for (origin, candidate), result in zip(candidates, shallow, strict=True):
        scores.append({"origin": origin, "items": candidate["items"], "storage": candidate["storage"],
                       "gem_pool": candidate.get("gem_pool", []), **_summary(result)})
    best_deep = max(promote, key=lambda i: scores[i]["win_rate"])
    delta = _pairs(scores[best_deep]["outcomes"], scores[0]["outcomes"])
    lift = float(delta.mean())
    stderr = float(delta.std(ddof=1) / np.sqrt(len(delta)))
    lesson = scores[best_deep]["eval_count"] == 128 and lift >= max(2 / 128, 0.5 * stderr)
    row = {"state": _compact_state(board), "candidates": scores, "label_panel": full_digest,
           "schedule": [[opponent["name"], seed] for opponent, seed in labels],
           "label_engine": cfg["engine"], "teacher_idx": best_deep if lesson else None}
    atomic_json(path, row)
    return row


def harvest(args):
    frozen, output = args.frozen.resolve(), args.output.resolve()
    oracle = read(args.oracle)
    engine = file_digest(Path(get_simulator().lib._name))
    if oracle["library"] != engine:
        raise ValueError("oracle gate belongs to another native simulator")
    gate = read(args.teacher_report)["teacher_gate"] if args.teacher_report else {}
    if args.scope == "expansion" and not gate.get("passed"):
        raise ValueError("refusing expansion before the teacher gate passes")
    mode = gate.get("teacher", "joint300")
    records = checked_read(frozen, f"references-{args.scope}.json")
    role = "validation" if args.scope == "validation" else "train"
    pools = {purpose: checked_read(frozen, f"{purpose}-{role}.json")
             for purpose in ("search", "labels", "confirmation")}
    selected = records[:args.limit] if args.limit else records
    untrusted = [family for family, passed in oracle["families"].items() if not passed]
    config = {"scope": args.scope, "seed": 449, "budget": args.budget, "threads": args.threads,
              "teacher": mode, "untrusted": untrusted, "engine": engine}
    fingerprint = {"split": read(frozen / "manifest.json")["split_digest"], "config": config,
                   "states": [row["name"] for row in selected], "workers": args.workers,
                   "oracle": file_digest(args.oracle),
                   "code": {file.name: file_digest(file) for file in (
                       Path(__file__), *(ROOT / "backpack_v2").glob("*.py"))}}
    if (output / "config.json").exists() and read(output / "config.json") != fingerprint:
        raise ValueError("harvest configuration changed; use a new experiment directory")
    atomic_json(output / "config.json", fingerprint)
    jobs = ((board, pools, frozen, output, config) for board in selected)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for row in workers.map(_label, jobs):
            rows.append(row)
            print(f'{len(rows)}/{len(selected)} labels R{row["state"]["round"]} {row["state"]["name"]}', flush=True)
    tmp = output / "labels.jsonl.tmp"
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(output / "labels.jsonl")
    summary = {"scope": args.scope, "states": len(rows),
               "full": not args.limit, "paired_candidates": sum(len(x["candidates"]) for x in rows),
               "policy_labels": sum(x["teacher_idx"] is not None for x in rows)}
    atomic_json(output / "report.json", summary)


def train(args):
    frozen = args.frozen.resolve()
    model_output = args.output.resolve()
    model_output.mkdir(parents=True, exist_ok=True)
    cfg = {"train": file_digest(args.train), "validation": file_digest(args.val),
           "split": read(frozen / "manifest.json")["split_digest"], "seeds": args.seeds,
           "epochs": args.epochs}
    config_file = model_output / "config.json"
    if config_file.exists() and read(config_file) != cfg:
        raise ValueError("model training inputs changed; use a new output directory")
    atomic_json(config_file, cfg)
    torch.set_num_threads(2)
    cat = get_catalog()
    val_groups = load_cf_groups(args.val, cat)
    baseline, device = load_surrogate(frozen / "surrogate_v3_best.pt")
    base_metrics = evaluate_gate2(baseline, val_groups, cat, device)
    champions = []
    with args.train.open() as f:
        for line in f:
            row = json.loads(line)
            idx = row.get("teacher_idx")
            if idx is not None:
                champions.append({**row["state"], **row["candidates"][idx]})
    if not champions:
        raise ValueError("no independently improved placement demonstrations")
    reports = []
    for seed in args.seeds:
        surrogate = model_output / f"value-{seed}.pt"
        policy = model_output / f"policy-{seed}.pt"
        if not surrogate.exists():
            train_surrogate(train_path=args.train, val_path=args.val, epochs=args.epochs,
                            batch_states=4, lr=1e-4, seed=seed,
                            init_ckpt=frozen / "surrogate_v3_best.pt", out_ckpt=surrogate,
                            use_gem_context=True)
        model, device = load_surrogate(surrogate)
        metrics = evaluate_gate2(model, val_groups, cat, device)
        if not policy.exists():
            train_policy_imitation(champions, epochs=args.epochs, lr=1e-4, seed=seed,
                                   init_ckpt=frozen / "policy_v3.pt", out_ckpt=policy, correct_student=True)
        reports.append({"seed": seed, "surrogate": str(surrogate), "policy": str(policy), "ranking": metrics})
        atomic_json(model_output / "report.json", {"baseline": base_metrics, "models": reports})


def release_gate(report, oracle_passed, *, complete):
    if not complete or not oracle_passed:
        return {"passed": False, "reason": "incomplete evaluation or oracle gate"}
    slices = report["slices"]
    r16 = slices["r16_18"]["candidate"]["vs_v3"]
    late = slices["r13_18"]["candidate"]["vs_v3"]
    early = slices["r1_12"]["candidate"]["vs_v3"]
    latency = report["r16_18_latency"].get("candidate") or {"over_30_s": 1}
    checks = {"r16_18": r16["mean"] >= 0.03 and r16["ci95"][0] > 0,
              "r13_18": late["mean"] >= 0.02 and late["ci95"][0] > 0,
              "r1_12": early["ci95"][0] >= -0.01, "solve_latency": latency["over_30_s"] == 0}
    return {"passed": all(checks.values()), "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    label = sub.add_parser("label")
    label.add_argument("--frozen", type=Path, required=True)
    label.add_argument("--output", type=Path, required=True)
    label.add_argument("--oracle", type=Path, required=True)
    label.add_argument("--teacher-report", type=Path)
    label.add_argument("--scope", choices=("pilot", "validation", "expansion"), required=True)
    label.add_argument("--budget", type=float, default=300)
    label.add_argument("--limit", type=int)
    label.add_argument("--threads", type=int, default=1)
    label.add_argument("--workers", type=int, default=4)
    learn = sub.add_parser("train")
    learn.add_argument("--frozen", type=Path, required=True)
    learn.add_argument("--output", type=Path, required=True)
    learn.add_argument("--train", type=Path, required=True)
    learn.add_argument("--val", type=Path, required=True)
    learn.add_argument("--epochs", type=int, default=4)
    learn.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    args = parser.parse_args()
    if args.phase == "label":
        harvest(args)
    else:
        train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
