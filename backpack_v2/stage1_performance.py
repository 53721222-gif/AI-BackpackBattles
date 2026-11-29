"""Measure disabled telemetry against an otherwise identical aligned native build."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from backpack_ai.provenance import atomic_json
from backpack_v2.board_ops import assemble_for_sim
from native_sim.sim import NativeSimulator
from native_sim.build import CXX_BIN

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"output/backpack_v2/stage1"


def baseline():
    source=OUT/"sources-before/native_sim/engine_wrapper.cpp"
    obj=OUT/"performance-baseline.o"
    lib=OUT/"performance-baseline.dylib"
    subprocess.run([CXX_BIN,"-O3","-std=c++20","-march=native","-fPIC","-ffp-contract=off",
                    "-Wno-unused-variable","-I",str(ROOT/"native_sim"),"-c",str(source),"-o",str(obj)],check=True)
    objects=[ROOT/"native_sim/obj"/(name+".o") for name in ("gd_rt","sym_ids","register_all")]
    objects += [ROOT/"native_sim/obj"/(p.stem+".o") for p in sorted((ROOT/"native_sim/gen/shards").glob("*.cpp"))]
    subprocess.run([CXX_BIN,"-shared","-o",str(lib),str(obj),*[str(p) for p in objects]],check=True)
    return lib


def measure(library,output):
    sim=NativeSimulator(library)
    games=json.loads((OUT/"default-alignment/games.json").read_text())
    pairs=[]
    for name,a,b,seed in games:
        opts=sim.make_options(seed=seed,round_id=a["round"],below_master=a["rating"]<400,
                              formal_ev_gate=500000,record_per_item=True)
        pairs.append((sim.pack_side(assemble_for_sim(a)),sim.pack_side(assemble_for_sim(b)),opts))
    pairs*=4
    sim.run_batch(pairs,n_threads=4)
    times=[];fingerprints=[]
    for _ in range(2):
        start=time.perf_counter()
        results=sim.run_batch(pairs,n_threads=4)
        times.append(time.perf_counter()-start)
        fingerprints.append(hashlib.sha256(b"".join(bytes(r) for r in results)).hexdigest())
    atomic_json(output,dict(library=str(library),times=times,results_sha256=fingerprints,fights=len(pairs),threads=4))


def run():
    old=baseline()
    new=ROOT/"native_sim/libgdcore.dylib"
    rows={"without_telemetry_code":[],"telemetry_disabled":[]}
    fingerprints=set()
    for order in ((old,new),(new,old),(old,new),(new,old)):
        for lib in order:
            label="without_telemetry_code" if lib==old else "telemetry_disabled"
            path=OUT/"performance-last.json"
            subprocess.run([sys.executable,"-m","backpack_v2.stage1_performance","--lib",str(lib),"--output",str(path)],check=True,cwd=ROOT)
            result=json.loads(path.read_text())
            rows[label].extend(result["times"])
            fingerprints.update(result["results_sha256"])
    medians={k:statistics.median(v) for k,v in rows.items()}
    if len(fingerprints)!=1:raise ValueError("Aligned baseline and disabled telemetry changed battle results")
    report=dict(samples=rows,medians_s=medians,
                disabled_change_percent=100*(medians["telemetry_disabled"]/medians["without_telemetry_code"]-1),
                identical_battle_results=True,fights_per_batch=128,threads=4,
                note="Separate processes in alternating order, warmed batches. Baseline uses the same aligned generated core "
                     "with the pre-telemetry wrapper. Timing is an observed median, not a zero-overhead theorem.")
    atomic_json(OUT/"performance.json",report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--lib",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.lib:measure(args.lib,args.output)
    else:run()
