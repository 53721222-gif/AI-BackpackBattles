"""Verify telemetry passivity and write measured examples for all ten exams."""
import json
from pathlib import Path
from backpack_ai.provenance import atomic_json
from backpack_ai.joint_data import file_digest
from backpack_v2.board_ops import assemble_for_sim
from backpack_v2.combat_diagnostics import diagnose,load_profiles
from backpack_v2.stage0_diagnose import panels
from native_sim.sim import get_simulator

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"output/backpack_v2/stage1"


def run():
    sim=get_simulator()
    games=json.loads((OUT/"default-alignment/games.json").read_text())
    checks=[]
    for name,player,opponent,seed in games:
        a,b=assemble_for_sim(player),assemble_for_sim(opponent)
        for live in (True,False):
            options=dict(seed=seed,round_id=player["round"],below_master=player["rating"]<400,
                         record_per_item=True,formal_ev_gate=500000,live_deferred=live)
            before=sim.run_one(a,b,**options)
            during,stats=sim.run_diagnostic(a,b,horizon_s=15,**options)
            after=sim.run_one(a,b,**options)
            passed=bytes(before)==bytes(during)==bytes(after)
            checks.append(dict(name=name,live=live,passed=passed,items=len(stats["items"]),observed_s=stats["observed_s"]))
            if not passed:raise ValueError("Telemetry changed battle result: "+name)
    atomic_json(OUT/"passive-diagnostics.json",dict(passed=True,comparisons=len(checks),checks=checks,
                native_sha256=file_digest(Path(sim.lib._name))))
    table=load_profiles()
    exam=json.loads((ROOT/"output/backpack_v2/stage0/exam.json").read_text())["cases"]
    summary=[]
    for case in exam:
        previous=json.loads((ROOT/"output/backpack_v2/stage0/default"/case["id"]/"17/report.json").read_text())
        pool,_=panels(case["input"],"confirmation")
        by_name={o["name"]:o for o in pool}
        opponent_name,seed=previous["event_schedule"][0]
        opponent=by_name[opponent_name]
        if case==exam[0]:
            atomic_json(OUT/"example-input.json",case["reference"])
            atomic_json(OUT/"example-opponent.json",opponent)
        for label,board in (("human",case["reference"]),("stage0-returned",previous["online"]["board"])):
            log=diagnose(board,opponent,seed=seed,table=table)
            path=OUT/"diagnostics"/case["id"]/(label+".json")
            atomic_json(path,log)
            notable=[{k:i[k] for k in ("id","activations","mini_activations","damage_buff_events","invulnerability_start_events","damage","stamina_failure_seconds","consumed","gem_produced")}
                     for i in log["telemetry"]["items"] if i["damage_buff_events"] or i["mini_activations"] or i["stamina_failure_seconds"] or i["gem_produced"]]
            summary.append(dict(case_id=case["id"],label=label,path=str(path.relative_to(ROOT)),notable_items=notable))
            print(case["id"],label,"items",len(log["telemetry"]["items"]),"observed",log["telemetry"]["observed_s"],flush=True)
    atomic_json(OUT/"diagnostic-examples.json",summary)


if __name__=="__main__":run()
