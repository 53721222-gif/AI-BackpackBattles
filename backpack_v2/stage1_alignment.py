"""Original-game controls for default simulation semantics, without search/training."""
import argparse
import ctypes
import json
from pathlib import Path

from backpack_ai.joint_benchmark import seeded
from backpack_ai.joint_data import file_digest
from backpack_ai.provenance import atomic_json, digest
from backpack_v2.board_ops import assemble_for_sim
from backpack_v2.late_oracle import oracle_games
from backpack_v2.stage0_diagnose import panels
from native_sim.sim import get_simulator

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"output/backpack_v2/stage1/default-alignment"


def run(output=OUT):
    cases=json.loads((ROOT/"output/backpack_v2/stage0/exam.json").read_text())["cases"]
    refs=[(c["id"],c["reference"]) for c in cases]
    train=json.loads((ROOT/"output/backpack_v2/corpus/train_boards.json").read_text())
    for rnd in (1,3,6,8,10,12):
        ref=min((b for b in train if b["round"]==rnd),key=lambda b:digest(["stage1-early",b["name"]]))
        refs.append((f"early-r{rnd}",ref))
    games=[]
    for name,board in refs:
        pool,_=panels(board,"confirmation")
        for i in range(2):
            games.append((name+f"-s{i}",board,pool[i],seeded("stage1-oracle",name,i)))
    atomic_json(output/"games.json",games)
    _,truth=oracle_games(games,output/"oracle",batch=True,live=True)
    sim=get_simulator()
    rows=[]
    for name,player,opponent,seed in games:
        a,b=assemble_for_sim(player),assemble_for_sim(opponent)
        kw=dict(seed=seed,round_id=player["round"],below_master=player["rating"]<400,formal_ev_gate=500000)
        default=sim.run_one(a,b,**kw)
        explicit=sim.run_one(a,b,live_deferred=True,**kw)
        assert bytes(default)==bytes(explicit), "default differs from explicit live"
        info=truth[name]
        win="player" if default.player_wins else "opponent"
        time_diff=abs(default.combat_time-info["combat_time"])
        rows.append(dict(name=name,round=player["round"],passed=win==info["winner"] and
                         time_diff <= 1/60+1e-5 and not default.timed_out and not default.formal_ev_capped,
                         oracle_winner=info["winner"],native_winner=win,
                         oracle_time=info["combat_time"],native_time=default.combat_time,
                         time_difference_s=time_diff))
        print(name,rows[-1]["passed"],win,round(time_diff,6),flush=True)
    report=dict(passed=all(r["passed"] for r in rows),cases=rows,
                native_sha256=file_digest(Path(sim.lib._name)),default_live=bool(sim.make_options().live_deferred),
                models_updated=False,formal_test_read=False,
                note="Original blocking harness restores game frame-end callbacks. Default equals explicit live bitwise. "
                     "Win and combat time checked; targeted event-sequence controls are separate.")
    atomic_json(output/"report.json",report)
    if not report["passed"]:
        raise SystemExit("Original-game alignment failures; inspect report before proceeding")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=OUT)
    run(parser.parse_args().output)
