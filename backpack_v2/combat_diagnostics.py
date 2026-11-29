"""Optional resource telemetry for a supplied board; never changes or selects a layout."""
import argparse
import hashlib
import json
from pathlib import Path

from backpack_ai.joint_data import file_digest
from backpack_ai.provenance import atomic_json,digest
from backpack_v2.board_ops import assemble_for_sim
from backpack_v2.gems import gem_id
from backpack_v2.resource_profiles import OUTPUT,RESOURCES,build,socket_profile
from backpack_v2.resource_profiles import ROOT
from native_sim.sim import get_simulator
from native_sim.diagnostics import MAX_ITEMS,MAX_GROUPS,RESOURCES as NATIVE_RESOURCES

assert RESOURCES==NATIVE_RESOURCES


def load_profiles(path=OUTPUT):
    data=json.loads(path.read_text()) if path.exists() else build(path)
    sources=dict(data["inputs_sha256"])
    for item in data["items"].values():
        sources.update(item["source_sha256"])
        sources.update(item["mirror_sha256"])
    for relative,expected in sources.items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=expected:
            raise ValueError("Stale resource profiles; rebuild before diagnosing: "+relative)
    return data


def diagnose(board,opponent,*,seed=1,horizon_s=15,table=None,simulator=None):
    table=table or load_profiles()
    sim=simulator or get_simulator()
    player=assemble_for_sim(board)
    enemy=assemble_for_sim(opponent)
    entries=[e for e in player["items"] if "at" in e and not e.get("storage")]
    groups=[];unresolved=[]
    for index,entry in enumerate(entries[:MAX_ITEMS]):
        profile=table["items"][entry["id"]]
        context="loose" if profile["is_gem"] else "equipped"
        groups.extend(dict(g,item_index=index,item_id=entry["id"]) for g in profile["consume_groups"] if g["context"]==context)
        unresolved.extend(dict(item_index=index,item_id=entry["id"],effect=e) for e in profile["effects"] if
                          e["context"]==context and e["operation"]=="Consume" and
                          (e["amount"]["base_value"] is None or e["target"] not in ("self","opponent")))
    if len(groups)>MAX_GROUPS:raise ValueError("Too many cost groups for diagnostic ABI; do not silently drop them")
    result,stats=sim.run_diagnostic(player,enemy,groups=groups,horizon_s=horizon_s,seed=seed,
                                   round_id=board["round"],below_master=board.get("rating",400)<400,
                                   formal_ev_gate=500000,record_per_item=True)
    for item,entry in zip(stats["items"],entries,strict=stats["truncated_items"]==0):
        profile=table["items"][entry["id"]]
        item.update(id=entry["id"],at=entry.get("at"),rotation=entry.get("r",0),
                    mechanism_primitives=profile["mechanism_primitives"],gems=entry.get("gems",[]))
        item["socket_effects"]=[socket_profile(table,gem_id(g),entry["id"]) for g in entry.get("gems",[]) if g]
    return dict(schema=1,version="1.1.9b",seed=seed,layout_digest=digest(board),opponent_digest=digest(opponent),
                native_sha256=file_digest(Path(sim.lib._name)),profiles_digest=digest(table),
                trusted_complete_fight=not (result.timed_out or result.formal_ev_capped),
                battle=dict(player_wins=bool(result.player_wins),combat_time=result.combat_time,
                            player_hp=result.player_hp,opponent_hp=result.opponent_hp,
                            out_of_stamina_count=result.out_of_stamina_count,
                            timed_out=bool(result.timed_out),formal_ev_capped=bool(result.formal_ev_capped)),
                telemetry=stats,unresolved_conditional_costs=unresolved,
                interpretation="Activation/mini-activation, costs, damage and failure ticks are measured. "
                    "Resource shortfalls are conditional base-cost estimates; flags, randomness and modifiers still matter. "
                    "An availability threshold may be met and consumed within one tick, so zero sampled sufficient time "
                    "does not prove an item never fired. No search action or layout change is performed.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",required=True,type=Path)
    parser.add_argument("--opponent",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--profiles",type=Path,default=OUTPUT)
    parser.add_argument("--seed",type=int,default=1)
    parser.add_argument("--horizon",type=float,default=15)
    args=parser.parse_args()
    atomic_json(args.output,diagnose(json.loads(args.input.read_text()),json.loads(args.opponent.read_text()),
                seed=args.seed,horizon_s=args.horizon,table=load_profiles(args.profiles)))
