"""Small stage-0 controls using existing search modes, engines, and oracle only."""
import argparse
from copy import deepcopy
from pathlib import Path
import time

import torch

from backpack_ai.joint_data import file_digest
from backpack_ai.provenance import atomic_json
from backpack_v2.candidate_audit import CandidateAudit
from backpack_v2.gems import check_gem_inventory
from backpack_v2.late_oracle import oracle_games
from backpack_v2.solver import load_solver_context, solve_state
from backpack_v2.stage0_benchmark import OUT, prepare
from backpack_v2.stage0_diagnose import run, read, panels, summarize, dynamic_checks, evaluate
from backpack_v2.stage0_shadow import run as shadow_run


def controls(output=OUT):
    auto_cpu_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    # Exact frozen-v3 weights/library, original v3 deadline behavior, same current entry.
    try:
        run(argparse.Namespace(output=output, frozen_v3=True, budget=28.0, threads=10, fights=128,
                               seeds=[17], case=["01-snake-scythe"]))
        print("FROZEN CONTROLS COMPLETE",flush=True)
    except FileNotFoundError as error:
        atomic_json(output/"frozen-v3-unavailable.json",dict(error=str(error),
            note="Legacy checkpoint dimensions are incompatible with the current semantic compiler. "
                 "allow_missing=False prevented a heuristic fallback from being reported as frozen v3. "
                 "Historical documented baseline is unchanged; no network adaptation or training attempted."))
        print("FROZEN CONTROL UNAVAILABLE",str(error),flush=True)
    exam = prepare(output)
    config = read(output/"manifest.json")
    ctx = load_solver_context(device="cpu", n_threads=10, allow_missing=False)
    # Reproduce automatic device choice and default Torch CPU thread count as well.
    torch.set_num_threads(auto_cpu_threads)
    auto_ctx = load_solver_context(n_threads=10, allow_missing=False)
    auto_config = dict(config, device=str(auto_ctx.surr_device), cpu_inference_threads=auto_cpu_threads,
                       control="Automatic device and normal Torch CPU threads",
                       control_source_sha256=file_digest(__file__))
    atomic_json(output/"default-auto-manifest.json", auto_config)
    for case in exam["cases"]:
        auto_pool, _ = panels(case["input"], "search")
        confirmation, _ = panels(case["input"], "confirmation")
        groups = {o["group"] for o in confirmation}
        auto_pool = [o for o in auto_pool if o["group"] not in groups]
        for seed in ([17,29,43] if case["id"]=="01-snake-scythe" else [17]):
            folder=output/"default-auto"/case["id"]/str(seed)
            folder.mkdir(parents=True,exist_ok=True)
            path=folder/"search.json"
            if not path.exists():
                audit=CandidateAudit()
                start=time.monotonic()
                result=solve_state(case["input"],auto_pool,seed=seed,budget_s=28,ctx=auto_ctx,live_deferred=config["live"],candidate_audit=audit)
                wall=time.monotonic()-start
                check_gem_inventory(result["board"],case["input"])
                atomic_json(path,dict(seed=seed,runtime=auto_config,wall_s=wall,result=result,audit=audit.export()))
                print("AUTO SEARCH",case["id"],seed,len(audit.rows),wall,flush=True)
            if not (folder/"report.json").exists():
                atomic_json(folder/"report.json",summarize(case,read(path),threads=10,fights=128))
            report=read(folder/"report.json")
            print("AUTO REPORT",case["id"],seed,report["geometry_complete"],report["mechanism_complete"],
                  report["returned_independent"]["win_rate"],flush=True)
    del auto_ctx
    torch.set_num_threads(1)
    snake = exam["cases"][0]
    search_pool, _ = panels(snake["input"], "search")
    confirm_pool, _ = panels(snake["input"], "confirmation")
    groups = {o["group"] for o in confirm_pool}
    search_pool = [o for o in search_pool if o["group"] not in groups]
    joint_config = dict(config, method="joint", live=True, control="Existing gem+geometry mode, no new generator",
                        control_source_sha256=file_digest(__file__))
    atomic_json(output/"joint-diagnostic-manifest.json",joint_config)
    for seed in (17,29,43):
        folder = output/"joint-diagnostic"/snake["id"]/str(seed)
        folder.mkdir(parents=True,exist_ok=True)
        path = folder/"search.json"
        if not path.exists():
            audit = CandidateAudit()
            start = time.monotonic()
            result = solve_state(snake["input"], search_pool, seed=seed, budget_s=28,
                                 ctx=ctx, method="joint", live_deferred=True, candidate_audit=audit)
            wall = time.monotonic()-start
            check_gem_inventory(result["board"],snake["input"])
            atomic_json(path,dict(seed=seed,runtime=joint_config,wall_s=wall,result=result,audit=audit.export()))
        if not (folder/"report.json").exists():
            atomic_json(folder/"report.json",summarize(snake,read(path),threads=10,fights=128))
        report = read(folder/"report.json")
        print("JOINT",seed,report["geometry_complete"],report["mechanism_complete"],
              report["returned_independent"]["win_rate"],flush=True)
    # A warm wall-clock control with observation disabled, matching snake seed 17.
    plain_path = output/"observer-disabled-snake.json"
    if not plain_path.exists():
        start = time.monotonic()
        result = solve_state(snake["input"],search_pool,seed=17,budget_s=28,ctx=ctx,live_deferred=False)
        atomic_json(plain_path,dict(wall_s=time.monotonic()-start,result=result,
                                   note="Wall-clock workload can vary; fixed-workload equivalence is tested separately."))
    print("OBSERVER WALL CONTROL COMPLETE",flush=True)
    shadow_run(output,10)
    # Verify the deferred-mode finding against the original game, not an assumed interpretation.
    cards = exam["cases"][1]
    report = read(output/"default"/cards["id"]/"17/report.json")
    pool,_ = panels(cards["input"],"confirmation")
    by_name = {o["name"]:o for o in pool}
    plan = [(by_name[name],seed) for name,seed in report["event_schedule"]]
    oracle_output=output/"oracle-card-reference"
    _, truth=oracle_games([("card-reference",cards["reference"],plan[0][0],plan[0][1])],oracle_output,batch=True,live=True,match_player_rating=False)
    native_default=dynamic_checks(cards["reference"],plan[:1],cards["dynamic"],False)
    native_live=dynamic_checks(cards["reference"],plan[:1],cards["dynamic"],True)
    actual = truth["card-reference"]
    events = [e for e in actual["events"] if e.get("timestamp",99)<=15 and e.get("type")==0 and
              (e.get("origin") or {}).get("owner_type")==1 and
              (e.get("origin") or {}).get("identifier") in ["Darkest Lotus","Frog Prince"]]
    atomic_json(output/"oracle-mode-control.json",dict(oracle_activation_events=events,
                 native_default=native_default,native_live=native_live,
                 player=cards["reference"]["name"],opponent=plan[0][0]["name"],seed=plan[0][1]))
    print("ORACLE CONTROL COMPLETE",len(events),flush=True)
    witness_scores=[]
    for case in exam["cases"]:
        if case["witness"]!="offline_geometric":
            continue
        report=read(output/"default"/case["id"]/"17/report.json")
        pool,_=panels(case["input"],"confirmation")
        by_name={o["name"]:o for o in pool}
        plan=[(by_name[name],seed) for name,seed in report["confirmation_schedule"]]
        score=evaluate([case["witness_board"]],plan,threads=10,live=False)[0]
        witness_scores.append(dict(case_id=case["id"],witness=score,
                                   human=report["reference_independent"],
                                   note="A legal geometry witness proves feasibility, not combat superiority."))
    atomic_json(output/"offline-witness-scores.json",witness_scores)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=OUT)
    controls(parser.parse_args().output)
