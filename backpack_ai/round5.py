"""Ranked warm-start training teachers; all deployment evaluation stays cold."""
from __future__ import annotations

import collections
import json
import math
import time
from pathlib import Path

from .provenance import digest, atomic_json, fingerprints, layout_key


def paired_evidence(a,b):
    if len(a)!=len(b):raise ValueError('paired evidence requires the same completed schedule')
    wins=sum(x>y for x,y in zip(a,b));losses=sum(x<y for x,y in zip(a,b));n=wins+losses
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
    return {'difference':(wins-losses)/len(a) if a else 0.,'discordant':n,
            'wins':wins,'losses':losses,'p_two_sided':p,
            'supported':len(a)>=8 and p<=.05}


def warm_teacher_job(job):
    from . import stage4
    from .lns import improve, Geometry, shortlist
    from .repair_policy import PolicyAdapter
    from .budget import race
    from .semantics import check_snapshot
    state,pool,config=job
    if state['split']!='train' or not config.get('training_reference'):
        raise ValueError('human warm starts are restricted to isolated training inventories')
    start=time.monotonic();seed=config['seed']+int(digest(state['name'])[:7],16)
    context={k:v for k,v in state.items() if k not in ('items','storage')}
    reference={**context,**config['training_reference'],'method':'training_human','proposal_family':'human'}
    geo=Geometry(stage4.DB,stage4.RUNTIME);check_snapshot(reference,state,stage4.DB,geo.required)
    policy=PolicyAdapter(config['policy'],stage4.DB,stage4.RUNTIME,state,split_digest=config['split_digest']) if config['policy'] else None
    candidates,search=improve(state,stage4.DB,stage4.RUNTIME,seed=seed,count=max(16,config['candidates']),
        seconds=max(.01,start+config['seconds']*.20-time.monotonic()),max_operations=config['operations'],
        policy=policy,initial_layouts=[reference])
    selected=shortlist(candidates,geo,max(1,config['candidates']-1),seed+73)
    candidates=[reference]+[candidates[i] for i in selected if layout_key(candidates[i])!=layout_key(reference)]
    selected_layout,discovery=race(candidates,pool,stage4.DB,stage4.CHARS,seed=seed,
        deadline=start+config['seconds']*.55,stages=(8,24,64))
    # Choose the proposed improvement BEFORE seeing the independent labels.
    proposed=next(i for i,c in enumerate(candidates) if layout_key(c)==layout_key(selected_layout))
    _,labels=race(candidates,pool,stage4.DB,stage4.CHARS,seed=seed+2000003,
        deadline=start+config['seconds'],stages=(64,))
    records=labels['results']
    if not records[0]['fights']:raise RuntimeError('no independent warm teacher labels completed')
    evidence=paired_evidence(records[proposed]['outcomes'],records[0]['outcomes'])
    promoted=proposed!=0 and evidence['supported'] and evidence['difference']>0
    teacher_index=proposed if promoted else 0
    search.pop('traces',None)
    search.update(cold_start=False,training_only=True,selection=discovery,
                  elapsed_seconds=time.monotonic()-start)
    return {'run':state['run'],'group':state['group'],'name':state['name'],'split':'train',
        'split_digest':config['split_digest'],'results':records,'seconds':time.monotonic()-start,
        'search':search,'fingerprints':fingerprints(),'label_schedule':labels['schedule_digest'],
        'teacher_index':teacher_index,'teacher_floor':{'reference_index':0,'proposed_index':proposed,
             'promoted':promoted,'evidence':evidence,'independent_of_discovery':True}}


def replay_report(replay,experiment,output):
    from .stage4 import audit_teacher
    report=audit_teacher(replay,experiment)
    manifest=json.loads((Path(replay)/'manifest.json').read_text())
    promoted=0;floors=0;counts=collections.Counter();pairs=significant=0
    for i,s in enumerate(manifest['states']):
        row=json.loads((Path(replay)/f'state-{i:05d}.json').read_text())
        if 'teacher_floor' in row:
            floors+=1;promoted+=row['teacher_floor']['promoted']
        for r in row['results']:counts[r['fights']]+=1
        for j,a in enumerate(row['results']):
            for b in row['results'][:j]:
                pairs+=1;significant+=paired_evidence(a['outcomes'],b['outcomes'])['supported']
    report.update(human_floor_states=floors,promoted=promoted,candidate_fight_counts=dict(counts),
                  paired_comparisons=pairs,supported_pairs=significant)
    atomic_json(output,report);return report


def cmd(args):
    from .cli import _maps
    from engine.data import load_items
    from .round5_data import extend_experiment,prepare_ranked,audit_extension
    if args.action=='extend':
        m=extend_experiment(args.corpus,args.parent_experiment,args.experiment,load_items(),_maps())
        print(json.dumps({'split_digest':m['split_digest'],**m['extension']}));return
    if args.action=='audit':
        report=audit_extension(args.experiment);print(json.dumps(report))
        if not report['passed']:raise ValueError('extension audit failed')
        return
    if args.action=='prepare':
        print(json.dumps(prepare_ranked(args.corpus,args.cache,args.experiment,load_items(),_maps())));return
    if args.action=='refresh-opponents':
        from .round5_opponents import refresh_training_opponents
        print(json.dumps(refresh_training_opponents(args.experiment,args.corpus,load_items(),_maps())));return
    if args.action=='train-policy':
        from .joint_policy import train_joint
        train_joint(args.cache,args.checkpoint,epochs=args.epochs,batch_size=args.batch_size,
            device=args.device,seed=args.seed,examples_per_epoch=args.examples_per_epoch,
            ranked=not args.unweighted,teacher_fraction=args.teacher_fraction,
            init_checkpoint=args.init_checkpoint,resume=args.resume,max_seconds=args.max_training_seconds,
            network_variant=args.network_variant,manual_prior=args.manual_prior,
            allow_voluntary_storage=args.voluntary_storage);return
    if args.action=='teacher':
        from .stage4 import generate_teacher
        generate_teacher(args.experiment,args.output,args.gate,policy=args.checkpoint,
            workers=args.workers,candidates=args.candidates,seconds=args.time_budget,
            operations=args.max_operations,seed=args.seed,train_limit=args.train_states,
            validation_limit=args.validation_states,diagnostic=True,teacher_init='human_train')
        print(json.dumps(replay_report(args.output,args.experiment,Path(args.output)/'audit.json')));return
    if args.action=='distill':
        from .stage4 import distill_cache
        print(json.dumps({'teacher_layouts':distill_cache(args.replay,args.cache,args.output)}));return
    if args.action=='train-value':
        from .stage4 import audit_teacher
        from .combat_training import train_value
        audit=audit_teacher(args.replay,args.experiment)
        if not audit['passed']:raise ValueError('teacher replay audit failed')
        m=json.loads((Path(args.experiment)/'manifest.json').read_text())
        train_value(args.replay,args.value_checkpoint,epochs=args.epochs,batch_size=args.batch_size,
            device=args.device,seed=args.seed,resume=args.resume,feature_version=3,
            split_digest=m['split_digest'],paired_ranking=True);return
    if args.action=='evaluate':
        from .stage4 import evaluate_search
        report=evaluate_search(args.experiment,args.output,role='development',policy=args.checkpoint,
            value=args.value_checkpoint,workers=args.workers,seconds=args.time_budget,
            fights=args.fights,seed=args.seed,limit=args.limit_states,
            legacy_checkpoint=args.legacy_checkpoint,legacy_value_checkpoint=args.legacy_value_checkpoint,
            baseline_report=args.baseline_report)
        print(json.dumps({k:v for k,v in report.items() if k not in ('rows','methods')},ensure_ascii=False));return


def add_parser(sub):
    p=sub.add_parser('round5',help='新增数据、最高段位加权、联合背包策略与训练原盘教师')
    p.add_argument('action',choices=['extend','audit','prepare','refresh-opponents','train-policy','teacher','distill','train-value','evaluate'])
    p.add_argument('--corpus',default='shards')
    p.add_argument('--parent-experiment',default='output/backpack_ai/stage4/experiment')
    p.add_argument('--experiment',default='output/backpack_ai/round5/experiment')
    p.add_argument('--cache',default='output/backpack_ai/round5/repair-pretrain.jsonl')
    p.add_argument('--output',default='output/backpack_ai/round5/result.json')
    p.add_argument('--checkpoint');p.add_argument('--init-checkpoint');p.add_argument('--value-checkpoint');p.add_argument('--replay')
    p.add_argument('--gate',default='output/backpack_ai/stage4/scorer-gate.json')
    p.add_argument('--seed',type=int,default=701);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--device',choices=['auto','mps','cpu'],default='mps')
    p.add_argument('--examples-per-epoch',type=int,default=24000)
    p.add_argument('--teacher-fraction',type=float,default=.25);p.add_argument('--unweighted',action='store_true')
    p.add_argument('--network-variant',choices=['anchor','action'],default='anchor')
    p.add_argument('--manual-prior',type=float,default=.22,help='inference-only rule prior; 0 disables it for ablation')
    p.add_argument('--voluntary-storage',action='store_true',help='enable all optional storage actions, matching the training mask')
    p.add_argument('--resume',action='store_true');p.add_argument('--max-training-seconds',type=float,default=14400)
    p.add_argument('--train-states',type=int,default=128);p.add_argument('--validation-states',type=int,default=32)
    p.add_argument('--candidates',type=int,default=8);p.add_argument('--max-operations',type=int,default=256)
    p.add_argument('--time-budget',type=float,default=120);p.add_argument('--fights',type=int,default=128)
    p.add_argument('--limit-states',type=int);p.add_argument('--legacy-checkpoint')
    p.add_argument('--baseline-report',help='复用相同划分/种子/对手/规则的独立人类与v4参考结果')
    p.add_argument('--legacy-value-checkpoint',default='output/backpack_ai/checkpoints/layout-value-stage3-cold-v4.pt')
    p.set_defaults(func=cmd)
