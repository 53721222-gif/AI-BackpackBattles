"""Evaluate conditional card routes inside the existing v3 race."""
from pathlib import Path
import argparse
import json
import random
import time

from backpack_ai.joint_benchmark import boot_delta, seeded
from backpack_ai.joint_data import file_digest, match_panel
from backpack_ai.provenance import atomic_json, digest
from backpack_v2.card_route_experiment import card_count
from backpack_v2.card_routes import card_candidates
from backpack_v2.gems import check_gem_inventory
from backpack_v2.late_experiment import _context, checked_read, confirm, panel
from backpack_v2.reward_data import BASE, FROZEN, OUT
from backpack_v2.reward_policy import cold_inventory
from backpack_v2.reward_train import read
from backpack_v2.semantics import get_catalog
from backpack_v2.solver import solve_state
from native_sim.sim import get_simulator

OUTPUT = OUT / "card-routes" / "integrated"


class CardRepair:
    """Spend a small number of candidate slots when a single-deck parent is incomplete."""

    def __init__(self, state, seed):
        cat = get_catalog()
        specs = [cat.spec_of(e["id"]) for e in state["items"] + state.get("storage", [])]
        self.cards = sum(s.is_card for s in specs) if sum(s.is_deck for s in specs) == 1 else 0
        self.rng = random.Random(seeded("conditional-card-edit", seed))
        self.attempted = set()
        self.offered = 0
        self.parent_lengths = []

    def __call__(self, board, deadline):
        if self.cards < 2 or len(self.attempted) >= 2 or time.monotonic() >= deadline:
            return
        old = card_count(board)
        if old >= self.cards:
            return
        layout = digest([board["items"], board["storage"]])
        if layout in self.attempted:
            return
        self.attempted.add(layout)
        self.parent_lengths.append(old)
        for candidate, length, mode, _ in card_candidates(board, self.rng, limit=6):
            if time.monotonic() >= deadline:
                return
            if length > old and mode == "priority":
                self.offered += 1
                yield {**candidate, "_origin": "conditional_card_route"}


def cohort():
    """Freeze a structural challenge slice without looking at winning outcomes."""
    snapshots = {b["name"]: b for role in ("pilot", "expansion")
                 for b in checked_read(FROZEN, "references-"+role+".json")}
    groups = {"short": [], "equal": [], "mid": []}
    for line in (BASE/"campaign/train-2000.jsonl").open():
        row = json.loads(line)
        state = snapshots[row["state"]["name"]]
        if state["round"] < 13 or CardRepair(state, 0).cards < 2:
            continue
        candidates = {c["origin"]: c for c in row["candidates"]}
        if "v3" not in candidates or "human" not in candidates:
            continue
        previous = card_count(candidates["v3"])
        observed = card_count(candidates["human"])
        kind = "mid" if state["round"] < 16 else "short" if previous < observed else "equal"
        groups[kind].append((state, kind, previous, observed))
    chosen = []
    seen = set()
    for kind, quota in (("short", 8), ("equal", 4), ("mid", 4)):
        subset = sorted(groups[kind], key=lambda r: seeded("integrated-card-cohort", r[0]["name"]))
        for record in subset:
            if record[0]["group"] in seen:
                continue
            chosen.append(record)
            seen.add(record[0]["group"])
            quota -= 1
            if quota <= 0:
                break
    return chosen


def measure(record, ctx, source_digests):
    state, kind, cached_v3, cached_human = record
    path = OUTPUT/state["name"].replace(":", "_")/"row.json"
    fingerprint = digest([state, kind, cached_v3, cached_human, ctx.n_threads, source_digests])
    if path.exists():
        previous = read(path)
        if previous["identity"] != fingerprint:
            raise ValueError("saved card comparison uses different inputs")
        return previous
    seed = seeded("integrated-card-solver", state["name"])
    search, _ = match_panel(state, checked_read(FROZEN, "search-train.json"), "search")
    independent = panel(state, checked_read(FROZEN, "confirmation-train.json"), "confirmation", 128,
                        seeded("integrated-card-confirm", state["name"]))
    inventory = cold_inventory(state)
    repair = CardRepair(state, seed)
    finals = {"human":state}
    stats = {}
    for tag, extension in (("v3", None), ("integrated", repair)):
        started = time.monotonic()
        result = solve_state(inventory, search, seed=seed, budget_s=28, ctx=ctx, method="v3",
                             live_deferred=True, late_neighbors=extension, return_trace=True)
        elapsed = time.monotonic() - started
        finals[tag] = result["board"]
        stats[tag] = {"seconds": elapsed, "winner_origin": result["origin"], "search_fights": result["total_sims"],
                      "evaluated_route_candidates": sum(c["origin"]=="conditional_card_route"
                                                        for c in result["trace"])}
    for board in finals.values():
        check_gem_inventory(board, state)
    scores = confirm(list(finals.values()), independent, threads=ctx.n_threads, live=True, untrusted=[],
                     output=path.parent/"oracle")
    row = {"identity": fingerprint, "state": state["name"], "round": state["round"], "group": state["group"],
           "cohort": kind, "cached_v3_length": cached_v3, "cached_human_length": cached_human,
           "tracked_parent_lengths": repair.parent_lengths, "route_proposals": repair.offered, "stats": stats,
           "counts": {tag:card_count(board) for tag,board in finals.items()},
           "outcomes": {tag:r["outcomes"] for tag,r in zip(finals, scores, strict=True)},
           "schedule": scores[0]["schedule_digest"]}
    atomic_json(path, row)
    return row


def summarize(rows, condition):
    sample = [r for r in rows if condition(r)]
    counts = {arm:sum(r["counts"][arm] for r in sample)/len(sample) for arm in ("v3","integrated","human")} if sample else {}
    summary = {"inventories":len(sample), "connected_cards":counts,
               "route_triggered":sum(bool(r["tracked_parent_lengths"]) for r in sample),
               "route_competed":sum(r["stats"]["integrated"]["evaluated_route_candidates"]>0 for r in sample),
               "route_won":sum(r["stats"]["integrated"]["winner_origin"]=="conditional_card_route" for r in sample)}
    for arm, baseline in (("integrated","v3"), ("integrated","human"), ("human","v3")):
        summary[f"{arm} vs {baseline}"] = boot_delta([{
            "group":r["group"], "delta":(sum(r["outcomes"][arm])-sum(r["outcomes"][baseline]))/128}
            for r in sample])
    return summary


def run(threads):
    paths = [Path(__file__), *(Path(__file__).with_name(s+".py") for s in ("solver", "lns", "card_routes")),
             FROZEN/"manifest.json", Path(get_simulator().lib._name)]
    source_digests = {str(p.name):file_digest(p) for p in paths}
    ctx = _context(FROZEN,threads,None,None)
    selected = cohort()
    atomic_json(OUTPUT/"cohort.json",[{"name":s["name"],"group":s["group"],"round":s["round"],
            "cohort":kind,"cached_v3_length":v3,"cached_human_length":human} for s,kind,v3,human in selected])
    rows = []
    for record in selected:
        rows.append(measure(record,ctx,source_digests))
        print(f"{len(rows)}/{len(selected)}",flush=True)
    report = {"scope":"archived training inventories stratified by cached structural shortfall",
              "R13-18":summarize(rows,lambda r: True),
              "R16-18":summarize(rows,lambda r:r["round"]>=16),
              "archived_shortfall":summarize(rows,lambda r:r["cohort"]=="short"),
              "runtime_shortfall":summarize(rows,lambda r:r["counts"]["v3"]<r["counts"]["human"]),
              "seconds_max":{a:max(r["stats"][a]["seconds"] for r in rows) for a in ("v3","integrated")}}
    atomic_json(OUTPUT/"report.json",report)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,default=8)
    args = parser.parse_args()
    run(args.threads)
