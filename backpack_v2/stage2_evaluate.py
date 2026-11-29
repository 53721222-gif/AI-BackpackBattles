"""Paired 28s placement controls. Exam first; freeze implementation before development.

Only this evaluation module imports named exam predicates. They never guide an
online repair or rank its candidates. Confirmation opponents are never searched.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import torch

from backpack_ai.board import validate_layout
from backpack_ai.budget import schedule
from backpack_ai.joint_benchmark import boot_delta,seeded
from backpack_ai.provenance import atomic_json,digest
from backpack_v2.board_ops import is_valid_layout_fast
from backpack_v2.candidate_audit import CandidateAudit
from backpack_v2.gems import check_gem_inventory
from backpack_v2.resource_repair import profiles
from backpack_v2.solver import load_solver_context,solve_state
from backpack_v2.stage0_benchmark import cold_exam,check_rules
from backpack_v2.stage0_diagnose import panels,evaluate,dynamic_checks

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/backpack_v2/stage2'
SOURCES=['backpack_v2/resource_repair.py','backpack_v2/solver.py','backpack_v2/lns.py',
         'backpack_v2/stage2_evaluate.py','backpack_v2/semantics.py',
         'output/backpack_v2/stage1/resource-profiles.json','native_sim/libgdcore.dylib',
         'output/backpack_v2/checkpoints/surrogate_v4_best.pt',
         'output/backpack_v2/checkpoints/policy_v4.pt']
SOURCES += ['backpack_v2/resource_profiles.py','backpack_v2/combat_diagnostics.py',
            'backpack_v2/stage0_diagnose.py','backpack_v2/stage0_benchmark.py',
            'backpack_v2/candidate_audit.py','backpack_v2/gems.py','backpack_v2/board_ops.py',
            'native_sim/sim.py','native_sim/diagnostics.py',
            'output/backpack_v2/stage0/exam.json',
            'output/backpack_v2/direct119b/independent-development.json',
            'output/backpack_v2/direct119b/independent-development-meta.json']
SOURCES += [f'output/backpack_v2/late119b/frozen/{p}-{r}.json'
            for p in ('search','confirmation') for r in ('train','development')]


def read(path):return json.loads(path.read_text())


def hashes():return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES}


def exam_recall(case,audit,probes):
    qualified=[];seen=set();origins={};invalid=[]
    for row in audit['candidates']:
        if not is_valid_layout_fast(row['board']['items'],row['board'].get('storage',[])):invalid.append(row['id'])
        check_gem_inventory(row['board'],case['input'])
        signature=digest(row['board'])
        if not row['within_budget'] or signature in seen:continue
        seen.add(signature)
        check=check_rules(row['board'],case['rules'])
        origins[row['origin']]=origins.get(row['origin'],0)+1
        if check['passed']:
            dynamic=dynamic_checks(row['board'],probes,case['dynamic'],True)
            qualified.append(dict(id=row['id'],origin=row['origin'],status=row['status'],
                 eval_count=row['eval_count'],selected=row['selected'],dynamic=dynamic))
    return dict(complete_proposals=len(audit['candidates']),unique_proposals=len(seen),origins=origins,
                invalid=invalid,geometry_recalled=bool(qualified),
                geometry_candidates=len(qualified),
                mechanism_recalled=any(not case['dynamic'] or x['dynamic']['passes']>0 for x in qualified),
                mechanism_all_probes=any(not case['dynamic'] or x['dynamic']['passed'] for x in qualified),
                qualified=qualified)


def measure(job):
    case,mode,seed,threads,source_hashes,folder=job
    torch.set_num_threads(1)
    state=case['input'] if mode=='exam' else case
    name=case['id'] if mode=='exam' else digest(state['name'])[:20]
    path=Path(folder)/name/str(seed)/'result.json'
    fingerprint=digest([state,mode,seed,threads,source_hashes])
    if path.exists():
        old=read(path)
        if old['identity']!=fingerprint:raise ValueError('Incompatible cached stage2 result: '+str(path))
        return old
    ctx=load_solver_context(device='cpu',n_threads=threads,allow_missing=False)
    profiles()  # Same as one-time model/catalog warmup; no fight results cached.
    search,search_meta=panels(state,'search')
    confirmation,confirm_meta=panels(state,'confirmation')
    probe_opponents=confirmation[:3]
    probes=[(o,seeded('stage2-events',name,i)) for i,o in enumerate(probe_opponents)]
    excluded={o['group'] for o in probe_opponents} if mode=='exam' else set()
    confirmation=[o for o in confirmation if o['group'] not in excluded]
    plan=schedule(confirmation,128,seeded('stage2-confirm',name))
    source=cold_exam(state)
    order=sorted(('control','resource'),key=lambda arm:seeded('stage2-arm-order',name,seed,arm))
    solved={};stats={};recall={};audits={}
    for arm in order:
        audit=CandidateAudit() if mode=='exam' else None
        start=time.monotonic()
        result=solve_state(source,search,seed=seed,budget_s=28,ctx=ctx,method='v3',
                           live_deferred=True,resource_repair=arm=='resource',
                           candidate_audit=audit,return_trace=True)
        wall=time.monotonic()-start
        solved[arm]=result['board']
        check_gem_inventory(solved[arm],source)
        if not is_valid_layout_fast(solved[arm]['items'],solved[arm].get('storage',[])):raise ValueError('Illegal online output')
        traces=result.pop('trace')
        stats[arm]={k:v for k,v in result.items() if k!='board'}
        stats[arm].update(wall_s=wall,resource_evaluated=sum(t['origin']=='resource_joint' for t in traces),
                         evaluated_candidates=len(traces),within_28s=wall<=28.)
        atomic_json(path.parent/(arm+'-solve.json'),dict(result=result,trace=traces,wall_s=wall))
        if audit is not None:
            audits[arm]=audit.export()
            atomic_json(path.parent/(arm+'-audit.json'),audits[arm])
        print(mode,name,seed,arm,'wall',round(wall,3),'origin',result['origin'],flush=True)
    # Offline checks happen only after both timed arms have finished.
    if mode=='exam':
        for arm in order:
            recall[arm]=exam_recall(case,audits[arm],probes)
            recall[arm]['returned_geometry']=check_rules(solved[arm],case['rules'])
            recall[arm]['returned_dynamic']=dynamic_checks(solved[arm],probes,case['dynamic'],True)
        solved['human']=case['reference']
    else:solved['human']=state
    scores=evaluate(list(solved.values()),plan,threads=threads,live=True)
    row=dict(identity=fingerprint,name=name,state=state['name'],run=state['run'],group=state['group'],
             round=state['round'],seed=seed,mode=mode,stats=stats,recall=recall,
             outcomes={tag:s['outcomes'] for tag,s in zip(solved,scores,strict=True)},
             boards=solved,schedule_digest=digest([(o['name'],s) for o,s in plan]),
             search_meta=search_meta,confirmation_meta=confirm_meta)
    atomic_json(path,row)
    return row


def summarize(rows):
    report={}
    for name,lo,hi in [('R1-12',1,12),('R13-18',13,18),('R16-18',16,18),('all',1,18)]:
        subset=[r for r in rows if lo<=r['round']<=hi]
        if not subset:continue
        delta=boot_delta([dict(group=r['group'],delta=(sum(r['outcomes']['resource'])-sum(r['outcomes']['control']))/128) for r in subset])
        if delta['runs']<2:delta['ci95']=None
        report[name]=dict(inventories=len(subset),wins={a:sum(sum(r['outcomes'][a]) for r in subset)/(128*len(subset)) for a in ('control','resource','human')},paired_delta=delta)
    report['timing']={arm:dict(max_s=max(r['stats'][arm]['wall_s'] for r in rows),
                             over_budget=sum(not r['stats'][arm]['within_28s'] for r in rows)) for arm in ('control','resource')}
    report['repairs']=dict(inventories_offered=sum(r['stats']['resource'].get('resource_repair',{}).get('offered',0)>0 for r in rows),
              offered=sum(r['stats']['resource'].get('resource_repair',{}).get('offered',0) for r in rows),
              evaluated=sum(r['stats']['resource']['resource_evaluated'] for r in rows),
              direct_winners=sum(r['stats']['resource']['origin']=='resource_joint' for r in rows))
    if rows[0]['mode']=='exam':
        report['exam']={arm:{key:sum(bool(r['recall'][arm][key]) for r in rows) for key in
                       ('geometry_recalled','mechanism_recalled','mechanism_all_probes')} for arm in ('control','resource')}
    return report


def run(args):
    output=OUT/args.mode
    source_hashes=hashes()
    if args.mode=='exam':cases=read(ROOT/'output/backpack_v2/stage0/exam.json')['cases']
    else:
        frozen=read(OUT/'development-freeze.json')
        if frozen['source_hashes']!=source_hashes:raise ValueError('Implementation changed after development freeze')
        cases=read(ROOT/'output/backpack_v2/direct119b/independent-development.json')
        # The exam contains development witnesses. Exclude their entire runs from
        # the untouched comparison; report removed groups and sample size.
        exam_runs={c['input']['run'] for c in read(ROOT/'output/backpack_v2/stage0/exam.json')['cases']}
        cases=[c for c in cases if c['run'] not in exam_runs]
        if len({c['group'] for c in cases})!=len(cases):raise ValueError('Development inventories must have distinct games')
    if args.limit:cases=cases[:args.limit]
    atomic_json(output/'protocol.json',dict(mode=args.mode,budget_s=28,confirmation_fights=128,
          seeds=args.seeds,workers=args.workers,threads=args.threads,torch_threads=1,device='cpu',
          sources=source_hashes,formal_holdout_used=False,
          groups=[c['input']['group'] if args.mode=='exam' else c['group'] for c in cases],
          note='Both arms same CPU resources and wall budget; frozen v4 weights, method v3, corrected live mode. Original-family candidates remain in the shared native race.'))
    jobs=[(c,args.mode,seed,args.threads,source_hashes,str(output)) for c in cases for seed in args.seeds]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(measure,job) for job in jobs]
        for future in as_completed(futures):
            rows.append(future.result())
            atomic_json(output/'summary.json',summarize(rows))
            print('COMPLETED',len(rows),'/',len(jobs),flush=True)
    atomic_json(output/'rows.json',rows)
    print(json.dumps(summarize(rows),ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['exam','development'],required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seeds',type=int,nargs='+',default=[17])
    p.add_argument('--limit',type=int,default=0)
    run(p.parse_args())
