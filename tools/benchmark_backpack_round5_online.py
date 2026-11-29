"""Isolated CLI latency across all classes, including startup and pool shutdown."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backpack_ai.provenance import atomic_json,digest,inventory


def main():
    import numpy as np
    from engine.data import load_items
    from backpack_ai.stage4 import sources
    from backpack_ai.board import validate_layout
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--value-checkpoint')
    p.add_argument('--experiment',default='output/backpack_ai/round5/experiment');p.add_argument('--output',required=True)
    p.add_argument('--seconds',type=float,default=28);p.add_argument('--combat-workers',type=int,default=4)
    args=p.parse_args();m,pool=sources(args.experiment);out=Path(args.output);root=out.with_suffix('.requests');root.mkdir(parents=True,exist_ok=True)
    opponents=[o for o in pool if o['split']=='train']
    pool_path=root/'online-opponents.json'
    atomic_json(pool_path,{'audit':{'schema':2},'signature':digest(opponents),'snapshots':opponents})
    states=[s for s in m['states'] if s['split']=='development'];selected=[]
    for character in sorted({s['character'] for s in states}):
        available=sorted((s for s in states if s['character']==character),key=lambda s:s['round'])
        selected += [available[0],available[-1]]
    config={'split_digest':m['split_digest'],'policy_digest':hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        'value_digest':hashlib.sha256(Path(args.value_checkpoint).read_bytes()).hexdigest() if args.value_checkpoint else None,
        'seconds':args.seconds,'workers':args.combat_workers,'states':[s['name'] for s in selected]}
    signature=digest(config);lock=root/'signature.json'
    if lock.exists() and json.loads(lock.read_text())!=signature:raise ValueError('online benchmark resume configuration mismatch')
    atomic_json(lock,signature);db=load_items();rows=[]
    for i,s in enumerate(selected):
        saved=root/f'{i:02d}.measurement.json'
        if saved.exists():rows.append(json.loads(saved.read_text()));continue
        input_path=root/f'{i:02d}.input.json';output_path=root/f'{i:02d}.result.json';atomic_json(input_path,s)
        cmd=[sys.executable,'-m','backpack_ai','solve','--input',str(input_path),'--output',str(output_path),
             '--checkpoint',args.checkpoint,'--opponents',str(pool_path),'--time-budget',str(args.seconds),
             '--combat-workers',str(args.combat_workers),'--seed',str(751+i)]
        if args.value_checkpoint:cmd += ['--value-checkpoint',args.value_checkpoint]
        start=time.monotonic();completed=subprocess.run(cmd,capture_output=True,text=True,timeout=args.seconds+60)
        wall=time.monotonic()-start
        if completed.returncode:raise RuntimeError(completed.stderr[-1500:])
        result=json.loads(output_path.read_text())
        if result['fingerprints'].get('split')!=m['split_digest']:
            raise ValueError('online output did not preserve the model training split provenance')
        valid=validate_layout(result['layout'],db).valid
        conserved=inventory(s['items'])==inventory(result['layout']+result['storage'])
        if not valid or not conserved:raise ValueError('online result failed independent legality/inventory validation')
        row={'name':s['name'],'character':s['character'],'round':s['round'],'cli_wall_seconds':wall,
             'solver_seconds':result['search']['elapsed_seconds'],'confirmation_fights':result['evaluation']['fights'],
             'selection_fights':result['search']['selection']['combat_calls'],'legal':valid,'inventory_conserved':conserved,
             'command':cmd,'result':str(output_path)}
        atomic_json(saved,row);rows.append(row)
        print(json.dumps({'phase':'online_latency','completed':len(rows),'total':len(selected),'seconds':wall}),flush=True)
    report={'config':config,'requests':len(rows),'successful':len(rows),'all_legal':all(r['legal'] for r in rows),
        'cli_wall_latency':{'p50':float(np.percentile([r['cli_wall_seconds'] for r in rows],50)),
                            'p95':float(np.percentile([r['cli_wall_seconds'] for r in rows],95))},
        'solver_latency':{'p50':float(np.percentile([r['solver_seconds'] for r in rows],50)),
                          'p95':float(np.percentile([r['solver_seconds'] for r in rows],95))},
        'scope':'14 stratified development requests, one early and one late per class; isolated sequential CLI execution; latency diagnostic, not a deployment win-rate evaluation',
        'rows':rows}
    atomic_json(out,report);print(json.dumps({k:v for k,v in report.items() if k not in ('rows','config')}))


if __name__=='__main__':main()
