"""Test deck reachability and order on previously labeled training inventories."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import random

from backpack_ai.joint_benchmark import boot_delta, seeded
from backpack_ai.joint_data import file_digest
from backpack_ai.provenance import atomic_json, digest
from backpack_v2.card_routes import card_candidates
from backpack_v2.gems import check_gem_inventory
from backpack_v2.late_experiment import checked_read, confirm, panel
from backpack_v2.reward_data import BASE, FROZEN, OUT
from backpack_v2.reward_train import read
from backpack_v2.semantics import get_catalog
from native_sim.sim import get_simulator

OUTPUT = OUT / "card-routes"


@lru_cache(None)
def panels():
    return {role: checked_read(FROZEN, role+"-train.json") for role in ("labels","confirmation")}


@lru_cache(None)
def version():
    files = [Path(__file__),Path(__file__).with_name("card_routes.py"),
             Path(get_simulator().lib._name),FROZEN/"manifest.json"]
    return digest([file_digest(f) for f in files])


def card_count(board):
    cat = get_catalog()
    graph = cat.compile_board(board)
    return sum(bool(graph.node_struct[i,0]) for i,e in enumerate(board["items"])
               if cat.spec_of(e["id"]).is_card)


def shorten(board, count):
    cat = get_catalog()
    graph = cat.compile_board(board)
    to_storage = {i for i,e in enumerate(board["items"]) if cat.spec_of(e["id"]).is_card
                  and graph.node_struct[i,0] and graph.node_struct[i,1]*8>=count}
    active = [e for i,e in enumerate(board["items"]) if i not in to_storage]
    storage = list(board["storage"]) + [{k:v for k,v in e.items() if k not in ("at","r")}
                                       for i,e in enumerate(board["items"]) if i in to_storage]
    result = {**board, "items":active, "storage":storage}
    check_gem_inventory(result,board)
    return result


def measure(job):
    state, human, baseline = job
    path = OUTPUT / state["name"].replace(":", "_") / "row.json"
    fingerprint = digest([version(),state,human,baseline])
    if path.exists():
        saved = read(path)
        if saved["version"]!=fingerprint:
            raise ValueError("card snapshot or implementation changed")
        return saved
    old_count = card_count(baseline)
    pool = list(card_candidates(baseline,random.Random(seeded("card-route",state["name"]))))
    labels = panel(state,panels()["labels"],"labels",32,seeded("card-route-select",state["name"]))
    selected = confirm([baseline,*(p[0] for p in pool)],labels,threads=1,live=True,
                       untrusted=[],output=path.parent/"select")
    winner = max(range(len(selected)),key=lambda i:selected[i]["win_rate"])
    geometric, route_index = baseline, None
    if pool:
        geometric, _, _, route_index = pool[max(range(len(pool)),key=lambda i:selected[i+1]["win_rate"])]
    full = baseline if not winner else pool[winner-1][0]
    alternatives = {"v3":baseline,"human":human,"protected":full,"best_route":geometric,
                    "shortened_route":shorten(geometric,old_count)}
    # Hold occupancy and the ordered route fixed when isolating the assigned card order.
    orderings = {mode:b for b,_,mode,k in pool if k==route_index}
    for mode in ("priority","shuffle"):
        alternatives[mode] = orderings.get(mode,geometric)
    plays = panel(state,panels()["confirmation"],"confirmation",128,
                  seeded("card-route-confirm",state["name"]))
    results = confirm(list(alternatives.values()),plays,threads=1,live=True,untrusted=[],output=path.parent/"confirm")
    data = {"version":fingerprint,"group":state["group"],"round":state["round"],
            "name":state["name"],"pool_size":len(pool),"both_orders":len(orderings)==2,
            "schedule":results[0]["schedule_digest"],
            "counts":{k:card_count(b) for k,b in alternatives.items()},
            "outcomes":{k:r["outcomes"] for k,r in zip(alternatives,results,strict=True)}}
    atomic_json(path,data)
    return data


def run():
    references = {b["name"]:b for role in ("pilot","expansion")
                  for b in checked_read(FROZEN,"references-"+role+".json")}
    jobs = []
    for line in (BASE/"campaign/train-2000.jsonl").open():
        row = json.loads(line)
        state = references[row["state"]["name"]]
        if state["round"]<16:
            continue
        boards = {c["origin"]:{**state,**{k:c[k] for k in ("items","storage","gem_pool")}} for c in row["candidates"]}
        if "human" in boards and "v3" in boards:
            human = boards["human"]
            deck_count = sum(e["id"]=="Deck of Cards" for e in human["items"]+human["storage"])
            if deck_count==1:
                jobs.append((state,human,boards["v3"]))
    with ProcessPoolExecutor(max_workers=5) as workers:
        rows = list(workers.map(measure,jobs))
    comparison = [("protected","v3"),("best_route","v3"),("human","v3"),
                  ("best_route","shortened_route"),("priority","shuffle")]
    report = {f"{a} vs {b}":boot_delta([{"group":r["group"],"delta":
               (sum(r["outcomes"][a])-sum(r["outcomes"][b]))/128} for r in rows]) for a,b in comparison}
    report["connected_cards_mean"] = {k:sum(r["counts"][k] for r in rows)/len(rows) for k in rows[0]["counts"]}
    report["priority_vs_shuffle_distinct"] = boot_delta([{"group":r["group"],"delta":
        (sum(r["outcomes"]["priority"])-sum(r["outcomes"]["shuffle"]))/128} for r in rows if r["both_orders"]])
    report["candidates_mean"] = sum(r["pool_size"] for r in rows)/len(rows)
    atomic_json(OUTPUT/"report.json",report)


if __name__=="__main__":
    run()
