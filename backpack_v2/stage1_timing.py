"""Small default-mode latency checks; no candidate-generation changes or training."""
import json
from pathlib import Path
import time
import torch
from backpack_ai.provenance import atomic_json,digest
from backpack_v2.stage0_benchmark import cold_exam
from backpack_v2.stage0_diagnose import panels
from backpack_v2.solver import load_solver_context,solve_state
from backpack_v2.gems import check_gem_inventory

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"output/backpack_v2/stage1"


def run():
    torch.set_num_threads(1)
    exam=json.loads((ROOT/"output/backpack_v2/stage0/exam.json").read_text())["cases"]
    data=json.loads((ROOT/"output/backpack_v2/corpus/train_boards.json").read_text())
    early=[min((b for b in data if b["round"]==r),key=lambda b:digest(["stage1-timing",b["name"]])) for r in (6,12)]
    trials=[("cpu",b) for b in early+[exam[0]["reference"],exam[1]["reference"]]]
    trials += [(None,exam[i]["reference"]) for i in (0,1)]
    rows=[]
    for device,board in trials:
        ctx=load_solver_context(device=device,n_threads=10,allow_missing=False)
        source=cold_exam(board)
        pool,_=panels(source,"search")
        start=time.monotonic()
        result=solve_state(source,pool,seed=17,budget_s=28,ctx=ctx)
        wall=time.monotonic()-start
        check_gem_inventory(result["board"],source)
        rows.append(dict(name=board["name"],round=board["round"],device=str(ctx.surr_device),
                         wall_s=wall,simulation_mode=result["simulation_mode"],result=result))
        atomic_json(OUT/"default-timing.json",rows)
        print(board["round"],device,wall,result["simulation_mode"],flush=True)


if __name__=="__main__":run()
