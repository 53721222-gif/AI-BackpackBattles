"""Compare Holy Spear repair with the existing v3 search under the same deadline."""
from functools import lru_cache
from pathlib import Path
import random
import time

from backpack_ai.joint_benchmark import boot_delta, seeded
from backpack_ai.joint_data import file_digest, match_panel
from backpack_ai.provenance import atomic_json, digest
from backpack_v2.gems import battle_key, check_gem_inventory
from backpack_v2.late_experiment import _context, checked_read, confirm, panel
from backpack_v2.reward_data import FROZEN, OUT
from backpack_v2.reward_policy import cold_inventory
from backpack_v2.reward_train import read
from backpack_v2.semantics import get_catalog
from backpack_v2.solver import solve_state
from backpack_v2.spear_repair import spear_candidates, spear_slots
from native_sim.sim import get_simulator

OUTPUT = OUT / "spear-repair" / "online"


class OnlineSpearRepair:
    """Add up to two candidates from one already evaluated active spear layout."""

    def __init__(self, seed):
        self.rng = random.Random(seeded("online-spear-repair", seed))
        self.attempted = False
        self.spent_seconds = 0.

    def __call__(self, parent, deadline):
        if self.attempted or not any(e["id"]=="Holy Spear" for e in parent["items"]):
            return
        started = time.monotonic()
        if deadline-started < .55:
            return
        self.attempted = True
        candidates = list(spear_candidates(parent, self.rng, limit=2, deadline=min(deadline, started+1.35)))
        self.spent_seconds = time.monotonic()-started
        yield from candidates


def cohort():
    sources = (("fresh", OUT/"core-repair/future-development.json"),
               ("previous-development", OUT/"independent-development.json"))
    seen = set()
    for split, path in sources:
        for board in sorted(read(path), key=lambda b: seeded("online-spear-sample",b["name"])):
            if board["round"]<13 or board["group"] in seen:
                continue
            if any(e["id"]=="Holy Spear" for e in board["items"]+board.get("storage", [])):
                seen.add(board["group"])
                yield split, board


@lru_cache(None)
def opponents(role, purpose):
    return checked_read(FROZEN,f"{purpose}-{role}.json")


def active_slots(board):
    return max((spear_slots(board,i) for i,e in enumerate(board["items"]) if e["id"]=="Holy Spear"),default=0)


def measure(partition, state, ctx, version):
    identity = digest([partition,state,ctx.n_threads,version])
    path = OUTPUT/state["name"].replace(":","_")/"row.json"
    if path.exists():
        existing = read(path)
        if existing["identity"]!=identity:
            raise ValueError("saved comparison uses different solver inputs")
        return existing
    source = cold_inventory(state)
    role = state["split"]
    seed = seeded("online-spear-solver",state["name"])
    search, _ = match_panel(state, opponents(role,"search"),"search")
    repair = OnlineSpearRepair(seed)
    stats, finalists, patches = {}, {"human":state}, []
    for tag, extension in (("v3",None),("repair",repair)):
        started = time.monotonic()
        result = solve_state(source,search,seed=seed,budget_s=28,ctx=ctx,method="v3",
                             live_deferred=True,late_neighbors=extension,return_trace=True)
        candidates = [r for r in result["trace"] if r["origin"]=="holy_spear_patch"]
        stats[tag] = {"seconds":time.monotonic()-started,"origin":result["origin"],
                      "search_fights":result["total_sims"],"patches_tested":len(candidates),
                      "patch_fights":[r["eval_count"] for r in candidates]}
        finalists[tag] = result["board"]
        patches.extend(r["board"] for r in candidates)
    for b in (*finalists.values(), *patches):
        check_gem_inventory(b,state)
    if patches:
        # Measure whether a fixed candidate cache contains upside with a separate
        # 32-match selector. Its work is diagnostic and does not count as online.
        selector = panel(state,opponents(role,"labels"),"labels",32,seeded("online-spear-select",state["name"]))
        pool = [finalists["v3"],*patches]
        scores = confirm(pool,selector,threads=ctx.n_threads,live=True,untrusted=[],output=path.parent/"selector")
        finalists["offline_selector"] = pool[max(range(len(pool)),key=lambda i:scores[i]["win_rate"])]
    else:
        finalists["offline_selector"] = finalists["v3"]
    confirm_plan = panel(state,opponents(role,"confirmation"),"confirmation",128,
                         seeded("online-spear-confirm",state["name"]))
    cat = get_catalog()
    unique = {battle_key(board,cat):board for board in finalists.values()}
    results = confirm(list(unique.values()),confirm_plan,threads=ctx.n_threads,live=True,untrusted=[],
                      output=path.parent/"confirm")
    outcomes = dict(zip(unique, (r["outcomes"] for r in results),strict=True))
    row = {"identity":identity,"partition":partition,"group":state["group"],"round":state["round"],
           "stats":stats,"spent_seconds":repair.spent_seconds,"attempted":repair.attempted,
           "slots":{k:active_slots(b) for k,b in finalists.items()},
           "schedule":results[0]["schedule_digest"],
           "outcomes":{k:outcomes[battle_key(b,cat)] for k,b in finalists.items()}}
    atomic_json(path,row)
    return row


def band_summary(rows):
    pairs = (("repair","v3"),("repair","human"),("human","v3"),("offline_selector","v3"))
    records = {f"{a} vs {b}":boot_delta([{"group":r["group"],"delta":
               (sum(r["outcomes"][a])-sum(r["outcomes"][b]))/128} for r in rows]) for a,b in pairs}
    return {"inventories":len(rows),"patch_competed":sum(r["stats"]["repair"]["patches_tested"]>0 for r in rows),
            "patch_won":sum(r["stats"]["repair"]["origin"]=="holy_spear_patch" for r in rows),
            "slots":{k:sum(r["slots"][k] for r in rows)/len(rows) for k in rows[0]["slots"]} if rows else {},
            **records}


def run():
    paths = [Path(__file__),*(Path(__file__).with_name(n+".py") for n in ("spear_repair","solver","lns")),
             Path(get_simulator().lib._name), FROZEN/"manifest.json"]
    version = {p.name:file_digest(p) for p in paths}
    ctx = _context(FROZEN,8,None,None)
    selected = list(cohort())
    atomic_json(OUTPUT/"cohort.json",[{"name":s["name"],"group":s["group"],"round":s["round"],"partition":p}
                                     for p,s in selected])
    rows = []
    for partition, state in selected:
        rows.append(measure(partition,state,ctx,version))
        print(f"{len(rows)}/{len(selected)}  {partition}  R{state['round']}",flush=True)
    report = {"R13-18":band_summary(rows),"R16-18":band_summary([r for r in rows if r["round"]>=16]),
              "fresh":band_summary([r for r in rows if r["partition"]=="fresh"]),
              "maximum_seconds":{k:max(r["stats"][k]["seconds"] for r in rows) for k in ("v3","repair")}}
    atomic_json(OUTPUT/"report.json",report)


if __name__=="__main__":
    run()
