"""Controlled offline deferred-mode replay; never changes the recorded online search."""
import argparse
from pathlib import Path

from backpack_ai.provenance import atomic_json, digest
from backpack_v2.stage0_benchmark import OUT, check_rules
from backpack_v2.stage0_diagnose import read, panels, dynamic_checks, evaluate


def run(output=OUT, threads=10):
    exam = read(output/"exam.json")
    cases = {c["id"]:c for c in exam["cases"]}
    reports = []
    for path in sorted((output/"default").glob("*/*/report.json")):
        report = read(path)
        # Replay all exams: a geometry-only case can also contain deferred cards.
        case = cases[report["case_id"]]
        search = read(path.parent/"search.json")
        pool, _ = panels(case["input"], "confirmation")
        opponents = {o["name"]:o for o in pool}
        plan = [(opponents[name], seed) for name, seed in report["confirmation_schedule"]]
        event_plan = [(opponents[name], seed) for name, seed in report["event_schedule"]]
        eligible = [r for r in search["audit"]["candidates"] if r["within_budget"] and
                    check_rules(r["board"], case["rules"])["passed"]]
        chosen = []
        for status in ("static_screen_rejected", "race_not_returned", "returned", "deduplicated", "selected_unassessed"):
            group = [r for r in eligible if r["status"] == status]
            group.sort(key=lambda r: (-r.get("selection_score", -1e30), r["id"]))
            if group:
                chosen.append(group[0])
        boards = [search["result"]["board"], case["reference"], *[r["board"] for r in chosen]]
        scores = evaluate(boards, plan, threads=threads, live=True)
        events = [dynamic_checks(b, event_plan, case["dynamic"], True) for b in boards]
        row = dict(case_id=case["id"], seed=search["seed"], live_deferred=True,
                   returned=scores[0], human=scores[1], returned_events=events[0], human_events=events[1],
                   geometry_candidates=len(eligible), geometry_status_counts={s:sum(r["status"]==s for r in eligible)
                                 for s in sorted({r["status"] for r in eligible})},
                   representatives=[dict(id=r["id"], status=r["status"], evaluation=score, events=event,
                        delta_pp=100*(score["win_rate"]-scores[0]["win_rate"]))
                        for r, score, event in zip(chosen, scores[2:], events[2:], strict=True)],
                   confirmation_schedule_digest=digest(report["confirmation_schedule"]),
                   note="Offline replay of exactly the recorded boards and opponent seeds. Changes only deferred mode. "
                        "Representative selection uses status and online score, not independent outcomes.")
        atomic_json(path.parent/"shadow-live.json", row)
        reports.append(row)
        print(case["id"], search["seed"], "live final/human",scores[0]["win_rate"],scores[1]["win_rate"],
              "representatives",[(r["id"],r["delta_pp"]) for r in row["representatives"]],flush=True)
    atomic_json(output/"shadow-live-summary.json",dict(reports=reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--threads", type=int, default=10)
    args = parser.parse_args()
    run(args.output,args.threads)
