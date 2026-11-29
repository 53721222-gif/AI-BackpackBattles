"""Compare v3 with a late single-deck repair under the same 28-second cap."""
from pathlib import Path
import random
import time

from backpack_ai.budget import schedule
from backpack_ai.joint_benchmark import boot_delta, seeded
from backpack_ai.joint_data import file_digest, match_panel
from backpack_ai.provenance import atomic_json, digest
from backpack_v2.board_ops import assemble_for_sim
from backpack_v2.card_route_experiment import card_count
from backpack_v2.card_routes import card_candidates
from backpack_v2.gems import check_gem_inventory
from backpack_v2.late_experiment import _context, checked_read, confirm, panel
from backpack_v2.late_portfolio import race
from backpack_v2.reward_data import FROZEN, OUT
from backpack_v2.reward_policy import cold_inventory
from backpack_v2.reward_train import read
from backpack_v2.solver import solve_state
from native_sim.sim import get_simulator

OUTPUT = OUT / "card-routes" / "online"


def repair_with_deadline(source, search, judges, ctx, seed, *, seconds=28):
    """Return an already-evaluated legal result when generation or racing exhausts the budget."""
    started = time.monotonic()
    deadline = started + max(0., seconds - .5)
    prefix_budget = min(seconds, max(1., seconds - 4.5))
    result = solve_state(source, search, seed=seed, budget_s=prefix_budget, ctx=ctx, method="v3", live_deferred=True)
    prefix = result["board"]
    if seconds < 12 or time.monotonic() >= deadline - 1:
        return prefix, prefix, {"candidates":0,"shared_fights":0}
    sim = get_simulator()
    judges = [(sim.pack_side(assemble_for_sim(o)),s) for o,s in schedule(judges,80,seed)]
    choices = [prefix]
    for option,_,_,_ in card_candidates(prefix,random.Random(seed),limit=6):
        choices.append(option)
        if time.monotonic() >= deadline - 1:
            break
    chosen, stats = race(choices,judges,deadline)
    return chosen, prefix, stats


def inventories():
    data = [*read(OUT/"independent-development.json")]
    for role in ("development","validation"):
        data.extend(checked_read(FROZEN,"references-"+role+".json"))
    used = set()
    for row in data:
        owned = row["items"] + row["storage"]
        if row["round"] >= 13 and sum(e["id"]=="Deck of Cards" for e in owned)==1 and row["group"] not in used:
            used.add(row["group"])
            yield row


def run():
    pilot = read(OUTPUT.parent/"report.json")["protected vs v3"]
    if pilot["mean"] < .03 or pilot["ci95"][0]<=0:
        raise ValueError("offline route comparison has not met the pilot gate")
    state_files = [Path(__file__),*(Path(__file__).with_name(n+".py") for n in
                   ("card_routes","solver","lns","late_portfolio")),
                   Path(get_simulator().lib._name),FROZEN/"manifest.json"]
    version = [file_digest(p) for p in state_files]
    ctx = _context(FROZEN,8,None,None)
    rows = []
    for state in inventories():
        identity = digest([state,version])
        target = OUTPUT / state["name"].replace(":","_") / "row.json"
        if target.exists():
            row = read(target)
            if row["identity"]!=identity:
                raise ValueError("saved card layout provenance changed")
            rows.append(row)
            continue
        source = cold_inventory(state)
        role = state["split"]
        search, _ = match_panel(state,checked_read(FROZEN,f"search-{role}.json"),"search")
        judges, _ = match_panel(state,checked_read(FROZEN,f"labels-{role}.json"),"labels")
        confirmation = panel(state,checked_read(FROZEN,f"confirmation-{role}.json"),"confirmation",128,
                             seeded("online-card-confirm",state["name"]))
        seed = seeded("online-card",state["name"])
        timings, finals = {}, {"human":state}
        start = time.monotonic()
        finals["v3"] = solve_state(source,search,seed=seed,budget_s=28,ctx=ctx,method="v3",live_deferred=True)["board"]
        timings["v3"] = time.monotonic()-start
        start = time.monotonic()
        finals["repair"], finals["prefix"], stats = repair_with_deadline(source,search,judges,ctx,seed)
        timings["repair"] = time.monotonic()-start
        for board in finals.values():
            check_gem_inventory(board,state)
        scores = confirm(list(finals.values()),confirmation,threads=8,live=True,untrusted=[],output=target.parent/"confirmation")
        row = {"identity":identity,"group":state["group"],"round":state["round"],"seconds":timings,"stats":stats,
               "counts":{k:card_count(b) for k,b in finals.items()},
               "outcomes":{k:s["outcomes"] for k,s in zip(finals,scores,strict=True)},
               "schedule":scores[0]["schedule_digest"]}
        atomic_json(target,row)
        rows.append(row)
    report = {}
    for start in (13,16):
        compare = {}
        for a,b in (("repair","v3"),("repair","prefix"),("human","v3"),("repair","human")):
            paired = [{"group":r["group"],"delta":(sum(r["outcomes"][a])-sum(r["outcomes"][b]))/128}
                      for r in rows if r["round"]>=start]
            compare[f"{a} vs {b}"] = boot_delta(paired)
        report[f"R{start}-18"] = compare
    report["seconds_max"] = {k:max(r["seconds"][k] for r in rows) for k in ("v3","repair")}
    report["scope"] = "previously used development and validation single-deck inventories"
    atomic_json(OUTPUT/"report.json",report)


if __name__=="__main__":
    run()
