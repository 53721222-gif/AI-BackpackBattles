"""Paired training diagnostics for extra Holy Spear slots with fixed active inventory."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import random
import time

from backpack_ai.joint_benchmark import boot_delta, seeded
from backpack_ai.joint_data import file_digest
from backpack_ai.provenance import atomic_json, digest
from backpack_v2.late_experiment import checked_read, confirm, panel
from backpack_v2.reward_data import BASE, FROZEN, OUT
from backpack_v2.reward_train import read
from backpack_v2.spear_repair import spear_candidates, spear_slots
from native_sim.sim import get_simulator

OUTPUT = OUT / "spear-repair"


@lru_cache(None)
def pools():
    return {k:checked_read(FROZEN,k+"-train.json") for k in ("labels","confirmation")}


@lru_cache(None)
def input_version():
    paths = (Path(__file__), Path(__file__).with_name("spear_repair.py"), FROZEN/"manifest.json",
             Path(get_simulator().lib._name))
    return [file_digest(p) for p in paths]


def slots(board):
    return max((spear_slots(board,i) for i,e in enumerate(board["items"]) if e["id"]=="Holy Spear"),default=0)


def collect():
    refs = {b["name"]:b for role in ("pilot","expansion")
            for b in checked_read(FROZEN,"references-"+role+".json")}
    picked = []
    for line in (BASE/"campaign/train-2000.jsonl").open():
        row = json.loads(line)
        stub = row["state"]
        if stub["round"] < 13:
            continue
        candidates = {c["origin"]:c for c in row["candidates"]}
        if not {"human","v3"} <= candidates.keys():
            continue
        baseline, human = candidates["v3"], candidates["human"]
        if not any(e["id"]=="Holy Spear" for e in baseline["items"]):
            continue
        state = refs[stub["name"]]
        baseline = {**state, **{k:baseline[k] for k in ("items","storage","gem_pool")}}
        n_v3, n_human = slots(baseline), slots(human)
        band = "mid" if state["round"]<16 else "short" if n_human>n_v3 else "equal"
        picked.append((state,baseline,band,n_v3,n_human))
    picked.sort(key=lambda r: seeded("spear-cohort",r[0]["name"]))
    cohort = []
    seen = set()
    quotas = {"short":20,"equal":12,"mid":8}
    for state,baseline,band,n_v3,n_human in picked:
        if quotas[band] and state["group"] not in seen:
            seen.add(state["group"])
            quotas[band] -= 1
            cohort.append((state,baseline,band,n_v3,n_human))
    return cohort


def measure(record):
    state, baseline, band, n_v3, n_human = record
    path = OUTPUT/state["name"].replace(":","_")/"row.json"
    version = digest([state, baseline, band, input_version()])
    if path.exists():
        cached = read(path)
        if cached["version"]!=version:
            raise ValueError("saved spear comparison uses different inputs")
        return cached
    start = time.monotonic()
    proposals = list(spear_candidates(baseline, random.Random(seeded("spear-repair",state["name"]))))
    generation_seconds = time.monotonic()-start
    labels = panel(state, pools()["labels"], "labels", 32, seeded("spear-select",state["name"]))
    trial = confirm([baseline,*proposals],labels,threads=1,live=True,untrusted=[],output=path.parent/"selection")
    best = max(range(len(trial)),key=lambda i:trial[i]["win_rate"])
    selected = ([baseline,*proposals])[best]
    ref = {"v3":baseline,"guarded":selected,"human":state}
    if proposals:
        ref["forced"] = proposals[max(range(len(proposals)),key=lambda i:trial[i+1]["win_rate"])]
    else:
        ref["forced"] = baseline
    confirmation = panel(state,pools()["confirmation"],"confirmation",128,seeded("spear-confirm",state["name"]))
    scores = confirm(list(ref.values()),confirmation,threads=1,live=True,untrusted=[],output=path.parent/"oracle")
    row = {"version":version,"group":state["group"],"name":state["name"],"round":state["round"],"cohort":band,
           "choice":best,"candidate_count":len(proposals),"generation_seconds":generation_seconds,
           "slots":{k:slots(b) for k,b in ref.items()},
           "outcomes":{k:b["outcomes"] for k,b in zip(ref,scores,strict=True)},
           "schedule":scores[0]["schedule_digest"]}
    atomic_json(path,row)
    return row


def summarize(rows):
    pairs = [("guarded","v3"),("forced","v3"),("human","v3"),("guarded","human")]
    return {
        "inventories":len(rows),
        "candidate_found":sum(r["candidate_count"]>0 for r in rows),
        "selected":sum(r["choice"]>0 for r in rows),
        "slot_means":{k:sum(r["slots"][k] for r in rows)/len(rows) for k in ("v3","guarded","forced","human")},
        **{f"{a} vs {b}":boot_delta([{"group":r["group"],"delta":
                        (sum(r["outcomes"][a])-sum(r["outcomes"][b]))/128} for r in rows]) for a,b in pairs}}


def run():
    selected = collect()
    atomic_json(OUTPUT/"cohort.json",[{"name":s["name"],"cohort":b,"v3":v3,"human":h}
                                     for s,_,b,v3,h in selected])
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = []
        for row in pool.map(measure,selected):
            rows.append(row)
            print(f"{len(rows)}/{len(selected)}",flush=True)
    report = {"scope":"archived training inventories with cached v3 geometry and fixed active inventory",
              "R13-18":summarize(rows),"R16-18":summarize([r for r in rows if r["round"]>=16]),
              "short":summarize([r for r in rows if r["cohort"]=="short"]),
              "max_generation_seconds":max(r["generation_seconds"] for r in rows)}
    atomic_json(OUTPUT/"report.json",report)


if __name__=="__main__":
    run()
