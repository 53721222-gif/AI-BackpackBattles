"""Resumable isolated teacher replay, distillation and paired search evaluation."""
from __future__ import annotations
import copy
import hashlib
import json
import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .provenance import atomic_json,digest,fingerprints,unpositioned,layout_key
from .experiment import audit_manifest


def require_gate(path):
    gate=json.loads(Path(path).read_text());current=fingerprints()
    if not gate.get('passed') or gate.get('fingerprints',{}).get('rules')!=current['rules']:
        raise ValueError('a passing scorer gate for the CURRENT rules is required')
    if gate.get('fingerprints',{}).get('oracle')!=current['oracle']:
        raise ValueError('a passing scorer gate for the CURRENT oracle source is required')
    if not gate.get('original_oracle_passed'):
        raise ValueError('full original-oracle gate has not passed; no large teacher replay allowed')
    return gate


def sources(root):
    if not audit_manifest(root)['passed']:raise ValueError('experiment audit failed')
    root=Path(root);m=json.loads((root/'manifest.json').read_text())
    pool=json.loads((root/'opponents.json').read_text())['snapshots']
    training_path=root/'training-opponents.json'
    if training_path.exists():
        fresh=json.loads(training_path.read_text());excluded={s['group'] for s in m['states']}
        if fresh['split_digest']!=m['split_digest'] or fresh['signature']!=digest(fresh['snapshots']):
            raise ValueError('training opponent pool signature mismatch')
        if any(s['split']!='train' or m['run_roles'].get(s['run'])!='train' or s['group'] in excluded
               or m['run_groups'].get(s['run'])!=s['group'] for s in fresh['snapshots']):
            raise ValueError('training opponent pool role/inventory contamination')
        pool=[s for s in pool if s['split']!='train']+fresh['snapshots']
        m['training_pool_signature']=fresh['signature']
    return m,pool


def initialize():
    import torch
    torch.set_num_threads(1)
    from engine.data import load_items,load_characters
    from simulator.gd_core_engine import runtime_data
    global DB,CHARS,RUNTIME
    DB=load_items();CHARS=load_characters();RUNTIME=runtime_data()


def teacher_job(job):
    from .inference import solve_lns
    from .budget import race
    state,pool,config=job;start=time.monotonic()
    if config.get('teacher_init')=='human_train' and state['split']=='train':
        from .round5 import warm_teacher_job
        return warm_teacher_job(job)
    seed=config['seed']+int(digest(state['name'])[:7],16)
    result=solve_lns(state,DB,CHARS,policy_checkpoint=config['policy'],
        value_checkpoint=config['value'],opponents=pool,count=config['candidates'],
        combat_candidates=config['candidates'],fights=64,seconds=config['seconds']*.75,
        max_operations=config['operations'],seed=seed,split_digest=config['split_digest'],record_traces=True)
    # Discovery/confirmation outcomes of solve never become candidate training
    # labels. A separate shared schedule relabels all compared candidates.
    discovery=result['search']['selection']['results']
    candidates=[r['layout'] for r in discovery]
    _,confirmed=race(candidates,pool,DB,CHARS,seed=seed+2000003,
        deadline=start+config['seconds'],stages=(64,))
    records=[r for r in confirmed['results'] if r['fights']>0]
    if not records:raise RuntimeError('no independent teacher labels completed: '+state['name'])
    return {'run':state['run'],'group':state['group'],'name':state['name'],
        'split':state['split'],'split_digest':config['split_digest'],
        'results':records,'seconds':time.monotonic()-start,
        'search':result['search'],'fingerprints':result['fingerprints'],
        'label_schedule':confirmed['schedule_digest']}


def generate_teacher(experiment,output,gate,*,policy=None,value=None,workers=4,
                     candidates=8,seconds=120,operations=256,seed=631,
                     train_limit=512,validation_limit=128,milestone_report=None,
                     diagnostic=False,teacher_init='cold'):
    gate_data=require_gate(gate);m,pool=sources(experiment)
    if workers<1 or candidates<1 or seconds<=0:raise ValueError('invalid teacher budget')
    if teacher_init not in ('cold','human_train'):raise ValueError('invalid teacher initialization')
    if diagnostic and (train_limit>256 or validation_limit>64):raise ValueError('diagnostic teacher is capped at 256/64 inventories')
    if train_limit>32 and not diagnostic:
        if not milestone_report:raise ValueError('扩大教师训练前需要完整开发集通过 +5pp 门槛的 --milestone-report')
        quality=json.loads(Path(milestone_report).read_text())
        current=fingerprints()
        if (not quality.get('teacher_milestone_passed') or quality.get('role')!='development'
                or quality.get('states')!=128 or quality['config']['split_digest']!=m['split_digest']
                or any(quality['config']['fingerprints'].get(k)!=current[k] for k in ('rules','search'))):
            raise ValueError('development milestone is absent, failed or stale; retain pilot scale')
        for name,checkpoint in [('policy',policy),('value',value)]:
            expected=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() if checkpoint else None
            if quality['config']['model_digests'].get(name)!=expected:
                raise ValueError('milestone was measured with different '+name+' weights')
    def checkpoint_hash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest() if p else None
    config={'policy':policy,'value':value,'policy_digest':checkpoint_hash(policy),
        'value_digest':checkpoint_hash(value),'candidates':candidates,'seconds':seconds,
        'operations':operations,'seed':seed,'split_digest':m['split_digest'],
        'training_pool_signature':m.get('training_pool_signature'),
        'fingerprints':fingerprints(),'train_limit':train_limit,'validation_limit':validation_limit,
        'diagnostic':diagnostic,'teacher_init':teacher_init,
        'protocol':__import__('backpack_ai.protocol',fromlist=['PROTOCOL']).PROTOCOL}
    states=[]
    for role,limit in [('train',train_limit),('validation',validation_limit)]:
        available=[s for s in m['states'] if s['split']==role]
        if limit>len(available):raise ValueError(f'locked manifest has only {len(available)} {role} states')
        states.extend(available[:limit])
    if not all(any(s['split']==r for s in states) for r in ('train','validation')):
        raise ValueError('teacher replay needs both train and validation states')
    root=Path(output);path=root/'manifest.json';root.mkdir(parents=True,exist_ok=True)
    manifest={'schema':3,'config':{**config,'cold_start':teacher_init=='cold',
                                'validation_cold_start':True},'split_digest':m['split_digest'],
              'gate':gate_data,'states':states,'pool_signature':m['pool_signature']}
    if path.exists():
        old=json.loads(path.read_text())
        if old!=manifest:raise ValueError('teacher resume source/config mismatch; use a new directory')
    else:atomic_json(path,manifest)
    jobs=[]
    train_references=None
    if teacher_init=='human_train':
        reference_data=json.loads((Path(experiment)/'references-train.json').read_text())
        if reference_data['split_digest']!=m['split_digest']:raise ValueError('teacher reference signature mismatch')
        train_references=reference_data['references']
    for i,s in enumerate(states):
        target=root/f'state-{i:05d}.json'
        if target.exists():
            row=json.loads(target.read_text())
            if row['name']!=s['name'] or row['split_digest']!=m['split_digest']:
                raise ValueError('corrupt resumed state')
            continue
        opponents=[o for o in pool if o['split']==s['split'] and o['round']==s['round']]
        job_config=dict(config)
        if train_references is not None and s['split']=='train':
            job_config['training_reference']=train_references[s['name']]
        jobs.append((i,(s,opponents,job_config)))
    # Bounded submissions keep live memory independent of dataset size.
    from concurrent.futures import wait,FIRST_COMPLETED
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn'),initializer=initialize) as executor:
        iterator=iter(jobs);pending={}
        def submit():
            row=next(iterator,None)
            if row is not None:pending[executor.submit(teacher_job,row[1])]=row[0]
        for _ in range(workers):submit()
        completed=0
        while pending:
            ready,_=wait(pending,timeout=30,return_when=FIRST_COMPLETED)
            if not ready:print(json.dumps({'phase':'teacher','completed':completed,'pending':len(pending)}),flush=True)
            for future in ready:
                i=pending.pop(future);atomic_json(root/f'state-{i:05d}.json',future.result())
                completed+=1;submit()
                print(json.dumps({'phase':'teacher','completed':completed,'total':len(jobs)}),flush=True)
    return manifest


def distill_cache(replay,base_cache,output):
    """Mix human recovery examples with confirmed teacher winner/elite layouts."""
    manifest=json.loads((Path(replay)/'manifest.json').read_text())
    meta=json.loads(Path(str(base_cache)+'.meta.json').read_text())
    audited=audit_teacher(replay,meta['experiment'])
    if not audited['passed']:raise ValueError('teacher audit failed: '+str(audited['errors']))
    if meta['split_digest']!=manifest['split_digest']:raise ValueError('distillation split mismatch')
    index=meta['item_to_idx'];out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    count=0
    joint=meta.get('kind')=='repair-corpus-v2'
    ratings=json.loads((Path(meta['experiment'])/'manifest.json').read_text()).get('run_ratings',{})
    from .snapshots import CLASS_NAMES
    with out.open('w') as f:
        with Path(base_cache).open() as base:
            for line in base:f.write(line)
        for i,s in enumerate(manifest['states']):
            row=json.loads((Path(replay)/f'state-{i:05d}.json').read_text())
            if row['split'] not in ('train','validation'):raise ValueError('test in distillation source')
            # All labels came from independent post-search shared schedules.
            if joint and row['split']!='train':continue
            # Equal-evidence ties are common at 64 fights; HP margin is the
            # secondary signal (never a substitute for win rate).
            ordered=([row['results'][row['teacher_index']]] if joint and 'teacher_index' in row else
                     sorted(row['results'],
                            key=lambda r:(r['win_rate'],r.get('mean_margin') or 0.0),
                            reverse=True)[:2])
            for r in ordered:
                layout=r['layout'];active=layout['items'];storage=layout.get('storage',[])
                es=active+storage
                record={'run':s['run'],'class':CLASS_NAMES.index(s['character'])+1,'round':s['round'],
                    'items':[index[e['id']] for e in es],
                    'entries':[unpositioned(e) for e in es],
                    'targets':[[*e['at'],e.get('r',0)//90] for e in active]+[[0,0,0] for _ in storage],
                    'target_storage':list(range(len(active),len(es))),
                    'context':{k:v for k,v in s.items() if k not in ('items','storage')},
                    'split':s['split'],'split_digest':meta['split_digest'],
                    'teacher_win_rate':r['win_rate'],'teacher_fights':r['fights'],
                    'source':'teacher','rating':ratings.get(s['run'],300)}
                # Oversample the small strong-layout corpus while retaining
                # original human data. Never oversample formal test states.
                for _ in range(1 if joint else 16):f.write(json.dumps(record,separators=(',',':'))+'\n')
                count+=1
    atomic_json(str(output)+'.meta.json',{**meta,'teacher_layouts':count,'teacher_replay':str(replay)})
    return count


def audit_teacher(replay,experiment):
    from .board import validate_layout
    from .provenance import inventory
    from .budget import schedule
    from engine.data import load_items
    root=Path(replay);manifest=json.loads((root/'manifest.json').read_text())
    m,pool=sources(experiment);errors=[];db=load_items();groups=set();checked=0
    warm=manifest['config'].get('teacher_init')=='human_train'
    train_refs=json.loads((Path(experiment)/'references-train.json').read_text())['references'] if warm else {}
    if manifest['split_digest']!=m['split_digest']:errors.append('manifest split mismatch')
    if manifest['config']['fingerprints']['rules']!=fingerprints()['rules']:errors.append('stale rules')
    for i,s in enumerate(manifest['states']):
        if s['split'] not in ('train','validation') or m['run_roles'].get(s['run'])!=s['split']:
            errors.append(f'{i}: unexpected training role')
        if s['group'] in groups:errors.append(f'{i}: duplicate independent group')
        groups.add(s['group']);path=root/f'state-{i:05d}.json'
        if not path.exists():errors.append(f'{i}: missing state');continue
        row=json.loads(path.read_text())
        if row['split']!=s['split'] or row['run']!=s['run'] or row['split_digest']!=m['split_digest']:
            errors.append(f'{i}: row identity mismatch')
        if warm and s['split']=='train':
            floor=row.get('teacher_floor',{});proposal=floor.get('proposed_index',-1)
            if not row['results'] or row['results'][0]['layout']['items']!=train_refs[s['name']]['items']:
                errors.append(f'{i}: missing exact human teacher floor')
            elif not 0<=proposal<len(row['results']):errors.append(f'{i}: invalid preselected teacher')
            else:
                from .round5 import paired_evidence
                e=paired_evidence(row['results'][proposal]['outcomes'],row['results'][0]['outcomes'])
                expected=proposal if e['supported'] and e['difference']>0 else 0
                if row.get('teacher_index')!=expected or floor.get('evidence')!=e:
                    errors.append(f'{i}: unsupported teacher promotion')
                discovery=row['search']['selection']
                if layout_key(row['results'][proposal]['layout'])!=layout_key(discovery['results'][discovery['selected_index']]['layout']):
                    errors.append(f'{i}: teacher proposal was not preselected before independent labels')
        if s['split']=='validation' and not row['search'].get('cold_start'):
            errors.append(f'{i}: warm-start validation contamination')
        opponents=[o for o in pool if o['split']==s['split'] and o['round']==s['round']]
        label_seed=manifest['config']['seed']+int(digest(s['name'])[:7],16)+2000003
        expected=digest([(o.get('name',o.get('run')),seed) for o,seed in schedule(opponents,64,label_seed)])
        if row.get('label_schedule')!=expected:errors.append(f'{i}: independent label schedule mismatch')
        counts={r['fights'] for r in row['results']}
        if len(counts)!=1 or not counts or min(counts)<1:errors.append(f'{i}: unequal or empty paired labels')
        for r in row['results']:
            l=r['layout'];checked+=1
            if l.get('human_reference') or inventory(l['items']+l.get('storage',[]))!=inventory(s['items']):
                errors.append(f'{i}: inventory/reference contamination')
            if not validate_layout(l['items'],db).valid:errors.append(f'{i}: illegal geometry')
            if len(r['outcomes'])!=r['fights'] or sum(r['outcomes'])!=r['wins']:
                errors.append(f'{i}: result totals inconsistent')
            if any(v not in (0,1) for v in r['outcomes']):errors.append(f'{i}: non-binary combat labels')
    return {'passed':not errors,'errors':errors,'states':len(manifest['states']),
            'candidates':checked,'split_digest':m['split_digest']}


def evaluation_job(job):
    from .inference import solve_lns
    from .budget import confirm
    from .combat_training import cold_start_candidates_for
    from .relations import features
    from .search import score_candidates
    state,pool,reference,config=job
    seed=config['seed']+int(digest(state['name'])[:7],16)
    output=solve_lns(state,DB,CHARS,policy_checkpoint=config['policy'],value_checkpoint=config['value'],
        opponents=pool,count=16,combat_candidates=8,fights=64,seed=seed,seconds=config['seconds'],
        split_digest=config['split_digest'],ops_budget=config.get('ops'))
    context={k:v for k,v in state.items() if k not in ('items','storage')}
    ai={**context,'items':output['layout'],'storage':output['storage'],'method':'ai_search'}
    human={**context,**reference,'method':'human_reference'}
    cached=config.get('cached_baselines',[])
    cached_methods={r['layout']['method'] for r in cached}
    layouts=[ai]+([human] if 'human_reference' not in cached_methods else [])
    if config.get('legacy_checkpoint') and 'legacy_v4' not in cached_methods:
        from .cli import _policy
        from .inference import solve_layout
        index={n:i+1 for i,n in enumerate(sorted(DB))}
        p=_policy(config['legacy_checkpoint'],state,index,DB,device_name='cpu')
        old=solve_layout(state,DB,CHARS,policy=p,value_checkpoint=config.get('legacy_value_checkpoint'),
                         opponents=pool,count=16,combat_candidates=4,fights=24,seed=seed)
        layouts.append({**context,'items':old['layout'],'storage':old['storage'],'method':'legacy_v4'})
    results=copy.deepcopy(cached)
    for layout in layouts:
        r=confirm(layout,pool,DB,CHARS,seed=seed+4000007,fights=config['fights'])
        results.append({'layout':layout,**r})
    # Candidate generation and final inference use no reference coordinates.
    return {'run':state['run'],'group':state['group'],'name':state['name'],
            'round':state['round'],'character':state['character'],'results':results,
            'inference_seconds':output['search']['elapsed_seconds'],
            'legal':True,'search':output['search'],'reused_baselines':sorted(cached_methods)}


def evaluate_search(experiment,output,*,role='development',policy=None,value=None,
                    workers=4,seconds=30,fights=128,seed=647,limit=None,
                    legacy_checkpoint=None,legacy_value_checkpoint=None,baseline_report=None,
                    ops=None):
    m,pool=sources(experiment)
    if role not in ('development','validation','test'):raise ValueError('invalid evaluation role')
    if role=='test' and (limit is not None or fights<128 or legacy_checkpoint):
        raise ValueError('formal test requires complete locked set, >=128 fights, and no legacy pretraining exposure')
    states=[s for s in m['states'] if s['split']==role]
    if limit:states=states[:limit]
    ref_path=Path(experiment)/f'references-{role}.json'
    if not ref_path.exists():ref_path=Path(experiment)/'references.json'
    reference_data=json.loads(ref_path.read_text())
    if reference_data['split_digest']!=m['split_digest']:raise ValueError('reference split mismatch')
    refs=reference_data['references']
    config={'policy':policy,'value':value,'seconds':seconds,'fights':fights,'seed':seed,
             'ops':ops,'split_digest':m['split_digest'],'legacy_checkpoint':legacy_checkpoint,
             'legacy_value_checkpoint':legacy_value_checkpoint if legacy_checkpoint else None,
             'fingerprints':fingerprints(),
             'opponent_digest':digest([o for o in pool if o['split']==role]),
             'inventory_workers':workers,'combat_workers_per_inventory':1,
             'protocol':__import__('backpack_ai.protocol',fromlist=['PROTOCOL']).PROTOCOL,
             'model_digests':{k:hashlib.sha256(Path(p).read_bytes()).hexdigest() if p else None
                              for k,p in [('policy',policy),('value',value),('legacy',legacy_checkpoint),
                                          ('legacy_value',legacy_value_checkpoint if legacy_checkpoint else None)]}}
    baseline_rows={}
    if baseline_report:
        if role=='test':raise ValueError('formal test does not accept cached development baselines')
        baseline=json.loads(Path(baseline_report).read_text());bc=baseline['config']
        if baseline['role']!=role or any(bc.get(k)!=config[k] for k in ('seed','fights','split_digest')):
            raise ValueError('cached baseline role/schedule mismatch')
        if any(bc['fingerprints'].get(k)!=config['fingerprints'][k] for k in ('items','rules','oracle')):
            raise ValueError('cached baseline item/rule mismatch')
        if bc.get('opponent_digest',config['opponent_digest'])!=config['opponent_digest']:
            raise ValueError('cached baseline opponent mismatch')
        if legacy_checkpoint and any(bc['model_digests'].get(k)!=config['model_digests'][k] for k in ('legacy','legacy_value')):
            raise ValueError('cached legacy checkpoint mismatch')
        source={r['name']:r for r in baseline['rows']}
        for s in states:
            if s['name'] not in source:continue
            row=source[s['name']]
            if (row['run'],row['group'],row['round'],row['character'])!=(s['run'],s['group'],s['round'],s['character']):
                raise ValueError('cached baseline inventory mismatch')
            allowed={'human_reference'}|({'legacy_v4'} if legacy_checkpoint else set())
            saved=[r for r in row['results'] if r['layout']['method'] in allowed]
            for r in saved:
                if r['fights']!=fights:raise ValueError('cached baseline fight count mismatch')
                if r['layout']['method']=='human_reference' and (r['layout']['items']!=refs[s['name']]['items'] or r['layout'].get('storage',[])!=refs[s['name']].get('storage',[])):
                    raise ValueError('cached human baseline reference mismatch')
            baseline_rows[s['name']]=saved
        config['baseline_report_digest']=hashlib.sha256(Path(baseline_report).read_bytes()).hexdigest()
    target=Path(output);parts=target.with_suffix('.states');parts.mkdir(parents=True,exist_ok=True)
    signature=digest([config,states])
    signature_file=parts/'signature.json'
    if signature_file.exists() and json.loads(signature_file.read_text())!=signature:
        raise ValueError('evaluation resume source/config mismatch')
    atomic_json(signature_file,signature)
    jobs=[]
    for i,s in enumerate(states):
        if not (parts/f'{i:05d}.json').exists():
            job_config={**config,'cached_baselines':baseline_rows.get(s['name'],[])}
            jobs.append((i,(s,[o for o in pool if o['split']==role and o['round']==s['round']],refs[s['name']],job_config)))
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn'),initializer=initialize) as executor:
        # Bounded jobs avoid retaining hundreds of full opponent pools in futures.
        from concurrent.futures import wait,FIRST_COMPLETED
        iterator=iter(jobs);pending={}
        def submit():
            row=next(iterator,None)
            if row is not None:pending[executor.submit(evaluation_job,row[1])]=row[0]
        for _ in range(workers):submit()
        while pending:
            ready,_=wait(pending,timeout=30,return_when=FIRST_COMPLETED)
            if not ready:print(json.dumps({'phase':'search_evaluation','remaining':len(pending)}),flush=True)
            for future in ready:
                i=pending.pop(future);atomic_json(parts/f'{i:05d}.json',future.result());submit()
                print(json.dumps({'phase':'search_evaluation','state':i+1,'total':len(states)}),flush=True)
    rows=[json.loads((parts/f'{i:05d}.json').read_text()) for i in range(len(states))]
    from .combat_evaluation import summarize,bootstrap_mean
    import numpy as np
    summary=summarize(rows);paired={}
    for baseline in ('human_reference','legacy_v4'):
        values=[]
        for row in rows:
            by={r['layout']['method']:r['win_rate'] for r in row['results']}
            if baseline in by:values.append(by['ai_search']-by[baseline])
        if values:paired['ai_search - '+baseline]={'mean_difference':sum(values)/len(values),
                  'group_bootstrap_95':bootstrap_mean(values),'groups':len(values)}
    times=[r['inference_seconds'] for r in rows]
    report={'schema':1,'role':role,'config':config,'states':len(rows),**summary,'paired':paired,
        'latency':{'p50':float(np.percentile(times,50)),'p95':float(np.percentile(times,95))},
        'scope':'same-inventory simulator comparison; legacy baseline allowed only in development/validation',
        'rows':rows}
    delta=paired.get('ai_search - human_reference',{})
    report['human_noninferiority_passed']=bool(delta) and delta['group_bootstrap_95'][0]>-.03
    improvement=paired.get('ai_search - legacy_v4',{})
    report['teacher_milestone_passed']=bool(improvement) and improvement['mean_difference']>=.05 and improvement['group_bootstrap_95'][0]>0
    atomic_json(target,report);return report


def benchmark_job(job):
    import os,resource,sys
    from .budget import battle
    layout,opponent,seed=job
    won,_=battle(layout,opponent,DB,CHARS,seed)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return won,os.getpid(),int(rss if sys.platform=='darwin' else rss*1024)


def benchmark_workers(experiment,output,*,seed=653):
    from engine.data import load_items
    from simulator.gd_core_engine import runtime_data
    from .lns import improve
    from .budget import schedule
    m,pool=sources(experiment);db=load_items();runtime=runtime_data();jobs=[]
    for i,s in enumerate([s for s in m['states'] if s['split']=='development'][:14]):
        layouts,_=improve(s,db,runtime,seconds=2,max_operations=8,count=1,seed=seed+i)
        opponents=[o for o in pool if o['split']=='development' and o['round']==s['round']]
        jobs += [(layouts[0],o,k) for o,k in schedule(opponents,4,seed+i*101)]
    rows=[];reference=None
    for workers in (4,6):
        start=time.monotonic()
        with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn'),initializer=initialize) as executor:
            results=list(executor.map(benchmark_job,jobs,chunksize=1))
        elapsed=time.monotonic()-start;outcomes=[r[0] for r in results];peaks={}
        for _,pid,rss in results:peaks[pid]=max(peaks.get(pid,0),rss)
        if reference is None:reference=outcomes
        if outcomes!=reference:raise ValueError('worker count changed deterministic battle outcomes')
        rows.append({'workers':workers,'seconds':elapsed,'fights':len(jobs),
                     'fights_per_second':len(jobs)/elapsed,'sum_worker_peak_rss_bytes':sum(peaks.values())})
    eligible=[r for r in rows if r['sum_worker_peak_rss_bytes']<16*1024**3]
    report={'benchmarks':rows,'recommended_workers':max(eligible,key=lambda r:r['fights_per_second'])['workers'],
            'scope':'fixed 56-fight development microbenchmark; summed per-worker peaks are a conservative memory estimate'}
    atomic_json(output,report);return report
