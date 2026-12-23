"""Compare completed fast-placement DEV runs. Reads existing logs only."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

import torch

from backpack_v2.run_rules import RunProgress, settle_battle
from backpack_v3.buy import BUY_OUT_DIR
from backpack_v3.buy.eval_ranked import paired
from backpack_v3.buy.ladder_rules import episode_rating_deltas


def describe(episodes):
    n = len(episodes)
    if not n or len({e["seed"] for e in episodes}) != n:
        raise ValueError("Empty or duplicate DEV seeds")
    groups = {"before_10": [], "died_after_10": [], "survived": []}
    for e in episodes:
        results = e["results"]
        progress = RunProgress()
        for won in results:
            if progress.terminated:
                raise ValueError("Results extend beyond termination")
            progress, _, _ = settle_battle(progress, won)
        score = episode_rating_deltas(350, results)
        if (
            not progress.terminated
            or e["is_immortal"]
            or e["was_forced_sub"]
            or len(results) != e["rounds_played"]
            or not math.isclose(score["continue_all"], e["net_rt_cont"], abs_tol=1e-8)
        ):
            raise ValueError(f"Unexpected DEV episode at seed {e['seed']}")
        key = "survived" if score["survived_18"] else (
            "died_after_10" if score["reached_10"] else "before_10"
        )
        groups[key].append(e["net_rt_cont"])
    transition = [w for e in episodes for w in e["results"][8:10]]
    return {
        "games": n,
        "avg_wins": mean(sum(e["results"]) for e in episodes),
        "net": mean(e["net_rt_cont"] for e in episodes),
        "reach12": mean(len(e["results"]) >= 12 for e in episodes),
        "r9_10": {"wins": sum(transition), "fights": len(transition)},
        "subclasses_including_early_deaths": dict(Counter(e["subclass"] for e in episodes)),
        "craft": {
            "requested": sum(e["craft_req"] for e in episodes),
            "satisfied": sum(e["craft_sat"] for e in episodes),
        },
        "outcomes": {k: {"n": len(v), "net_contribution": sum(v) / n}
                     for k, v in groups.items()},
    }


def read_run(directory, manifest):
    lines = (directory / "iterations.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    ck = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
    if ck["experiment"]["bank"] != manifest:
        raise ValueError(f"Different opponent pool in {directory}")
    if any(r["iter"] != i for i, r in enumerate(rows, 1)):
        raise ValueError(f"Missing or duplicate iterations in {directory}")
    best = max((r for r in rows if "dev" in r), key=lambda r: r["dev"]["net_rt_cont"])
    if best["iter"] != ck["iter"] or best["dev"] != ck["dev"]:
        raise ValueError(f"Checkpoint and log disagree in {directory}")
    return rows


def summarize(directory, rows, references):
    best = max((r for r in rows if "dev" in r), key=lambda r: r["dev"]["net_rt_cont"])
    records = json.loads((directory / f"dev_{best['iter']:05}.json").read_text())
    result = describe(records)
    if not math.isclose(result["net"], best["dev"]["net_rt_cont"], abs_tol=1e-8):
        raise ValueError(f"DEV score does not match log in {directory}")
    late = sum(r["late_rounds"] for r in rows)
    hours = rows[-1]["elapsed"] / 3600
    result.update(
        hours=hours, updates=len(rows), selected=best["iter"],
        main_late_rounds=late, main_late_per_hour=late / hours,
        paired_vs={k: paired(v, records) for k, v in references.items()},
    )
    calibration = directory / "calibration.json"
    if calibration.exists():
        result["sell_offset"] = json.loads(calibration.read_text())["chosen"]["offset"]
    if any("branch_roots" in r for r in rows):
        sources = set()
        branch_late = 0
        for r in rows:
            if "branch_roots" not in r:
                continue
            for seed, count in zip(r["branch_source_seeds"], r["branch_late_by_root"],
                                   strict=True):
                if count:
                    sources.add(seed)
                    branch_late += count
        result.update(aux_late_rounds=branch_late, aux_late_source_games=len(sources))
    return result, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--reference", type=Path, default=BUY_OUT_DIR / "m2_fast.json")
    parser.add_argument("--hours", type=float, default=10)
    args = parser.parse_args()
    data = json.loads(args.reference.read_text())
    if (data["split"] != "dev" or data["online"] or data["rating"] != 350
            or not data["models"]):
        raise ValueError("Requires 350 DEV fast-placement reference")
    refs = {}
    for model in data["models"]:
        key = model["path"]
        refs[key] = model["episodes"]
        print(json.dumps({key: describe(refs[key])}))
    for directory in args.runs:
        rows = read_run(directory, data["manifest_sha256"])
        eligible = [r for r in rows if r["elapsed"] <= args.hours * 3600]
        if not any("dev" in r for r in eligible):
            raise ValueError(f"No DEV evaluation within budget for {directory}")
        result, records = summarize(directory, eligible, refs)
        print(json.dumps({str(directory): result}, allow_nan=False))
        refs[str(directory)] = records


if __name__ == "__main__":
    main()
