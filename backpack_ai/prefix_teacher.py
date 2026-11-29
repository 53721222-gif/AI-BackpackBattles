"""On-policy student prefixes, constrained teachers, independently paired labels.

No human coordinates enter a rollout. Original instance indices survive every
repair, including duplicate items and their sockets/effects.
"""
from __future__ import annotations
import copy
import json
import random
import time
from pathlib import Path
from .board import is_bag
from .provenance import atomic_json,digest,fingerprints,unpositioned,layout_key

KIND='student-prefix-repair-v1'


def select_states(manifest,n=128):
    available=[s for s in manifest['states'] if s['split']=='train']
    chosen=[];runs=set()
    # Round and class quotas apply to the first 128; a smoke run is its prefix.
    for late in (True,False):
        bucket=[s for s in available if (13<=s['round']<=18 if late else s['round']<=12)]
        classes=['Engineer','Ranger','Reaper','Berserker','Pyromancer','Mage','Adventurer','Engineer']
        count=0
        while count<64:
            progress=False
            for c in classes:
                s=next((s for s in bucket if s['character']==c and s['run'] not in runs),None)
                if s is not None:
                    chosen.append(s);runs.add(s['run']);count+=1;progress=True
                if count==64:break
            if not progress:raise ValueError('not enough unique train runs for round/class quotas')
    # Interleave late/early and preserve the fixed inventory list across smoke/full.
    ordered=[s for pair in zip(chosen[:64],chosen[64:]) for s in pair]
    if not 1<=n<=128:raise ValueError('first prefix batch is capped at 128')
    return ordered[:n]


class Capture:
    def __init__(self,policy,geo):
        self.policy=policy;self.geo=geo;self.prefixes=[];self.phases=set()
        self.joint_bags=getattr(policy,'joint_bags',False)
    def choose_next(self,entries,active,stored,remaining,options,rng):
        if not any(is_bag(self.geo.db,entries[i]['id']) for i in remaining):
            core=any(not is_bag(self.geo.db,e['id']) and
                     (self.geo.position(e).mask.bit_count()>=3 or e['id']=='Deck of Cards')
                     for e in active.values())
            phase='core_placed' if core else 'bags_complete'
            if phase not in self.phases:
                self.phases.add(phase)
                self.prefixes.append({'phase':phase,'active':copy.deepcopy(active),'stored':list(stored)})
        return self.policy.choose_next(entries,active,stored,remaining,options,rng)


def validate_completion(state,entries,active,stored,geo,fixed=(),locked_storage=()):
    from .semantics import check_snapshot
    from .board import validate_layout
    from .lns import _serialize
    if set(active)&set(stored) or set(active)|set(stored)!=set(range(len(entries))):
        raise ValueError('incomplete instance partition')
    for i,e in active.items():
        if unpositioned(e)!=entries[i]:raise ValueError('changed instance attributes')
    for i,e in stored.items():
        if unpositioned(e)!=entries[i]:raise ValueError('changed stored attributes')
    if any(active.get(i)!=e for i,e in dict(fixed).items()):raise ValueError('changed fixed prefix')
    if not set(locked_storage)<=set(stored):raise ValueError('changed fixed storage')
    layout=_serialize(state,entries,active,stored,'prefix_teacher')
    if not validate_layout(layout['items'],geo.db).valid:raise ValueError('illegal completed geometry')
    check_snapshot(layout,{**state,'items':state['items']+state.get('storage',[])},geo.db,geo.required)
    return layout


def repair_prefix(entries,prefix,geo,rng,deadline,policy=None):
    from .lns import repair
    fixed=dict(prefix['active']);removed=[]
    first_deadline=time.monotonic()+max(0,deadline-time.monotonic())*.65
    result=repair(entries,geo,rng,first_deadline,fixed=fixed,force_storage=prefix['stored'],policy=policy)
    if result is not None:return result,fixed,removed
    # Release one related bag/ordinary cluster; a new training input explicitly
    # records these removals. Never teach an action incompatible with its input.
    if time.monotonic()>=deadline:return None,fixed,removed
    bags=[i for i,e in fixed.items() if is_bag(geo.db,e['id'])]
    if bags:
        i=rng.choice(bags);mask=geo.position(fixed[i]).mask
        removed=[j for j,e in fixed.items() if j==i or
                 (not is_bag(geo.db,e['id']) and geo.position(e).mask&mask)]
        fixed={j:e for j,e in fixed.items() if j not in removed}
        result=repair(entries,geo,rng,deadline,fixed=fixed,force_storage=prefix['stored'],policy=policy)
    return result,fixed,removed


def prefix_job(job):
    from . import stage4
    from .lns import Geometry,repair
    from .repair_policy import PolicyAdapter
    from .budget import race
    from .round5 import paired_evidence
    from .protocol import PROTOCOL
    state,pool,config=job
    if state['split']!='train':raise ValueError('prefix teachers are TRAIN only')
    start=time.monotonic();deadline=start+config['seconds']
    seed=config['seed']+int(digest(state['name'])[:7],16);rng=random.Random(seed)
    geo=Geometry(stage4.DB,stage4.RUNTIME)
    entries=[unpositioned(e) for e in state['items']+state.get('storage',[])]
    policy=PolicyAdapter(config['policy'],stage4.DB,stage4.RUNTIME,state,split_digest=config['split_digest'])
    records=[];failures=[];rollouts=[]
    for rollout in range(2):
        capture=Capture(policy,geo)
        result=repair(entries,geo,rng,min(deadline,start+config['seconds']*.12*(rollout+1)),policy=capture)
        if result is None:
            failures.append({'rollout':rollout,'reason':'student_could_not_pack','prefixes':capture.prefixes});continue
        baseline=validate_completion(state,entries,*result,geo)
        rollouts.append((rollout,baseline,capture.prefixes))
    total=sum(len(p) for _,_,p in rollouts);slot=0
    for rollout,baseline,prefixes in rollouts:
        for prefix in prefixes:
            slot+=1;end=start+config['seconds']*(.24+.76*slot/max(1,total))
            generate_end=time.monotonic()+max(0,end-time.monotonic())*.25
            candidates=[baseline];indexed=[None];fixed=dict(prefix['active']);removed=[];attempts=0
            while attempts<12 and time.monotonic()<generate_end:
                answer,locked,released=repair_prefix(entries,prefix,geo,rng,generate_end,
                                                    policy=policy if attempts%2 else None)
                attempts+=1
                if answer is None:continue
                # One prefix task has one immutable lock set. Mixing different
                # release sets would confound both battle evidence and targets.
                if len(candidates)>1 and (locked!=fixed or released!=removed):continue
                candidate=validate_completion(state,entries,*answer,geo,locked,prefix['stored'])
                if layout_key(candidate) in {layout_key(c) for c in candidates}:continue
                if len(candidates)==1:fixed=locked;removed=released
                candidates.append(candidate);indexed.append(answer)
                if len(candidates)>=6:break
            if len(candidates)==1:
                failures.append({'rollout':rollout,'phase':prefix['phase'],'reason':'no_distinct_repair'});continue
            _,discovery=race(candidates,pool,stage4.DB,stage4.CHARS,seed=seed+1009*slot,
                deadline=time.monotonic()+max(0,end-time.monotonic())*.4,stages=(8,24))
            proposed=discovery['selected_index']
            # Pick once, then confirm only that choice vs the student on a fresh
            # common schedule. Never select using independent confirmation.
            _,confirmation=race([baseline,candidates[proposed]],pool,stage4.DB,stage4.CHARS,
                seed=seed+2000003+1009*slot,deadline=end,stages=(64,))
            a,b=confirmation['results'];evidence=paired_evidence(b['outcomes'],a['outcomes'])
            accepted=(proposed!=0 and a['fights']==b['fights']==64 and
                      evidence['supported'] and evidence['difference']>0)
            record={'phase':prefix['phase'],'rollout':rollout,'original_prefix':prefix,
                'fixed':fixed,'removed':removed,'prefix_stored':prefix['stored'],
                'discovery':discovery,'confirmation':confirmation,'evidence':evidence,
                'accepted':accepted,'proposed_index':proposed,'attempts':attempts}
            if accepted:
                active,stored=indexed[proposed]
                targets=[[*active[i]['at'],active[i]['r']//90] if i in active else [0,0,0] for i in range(len(entries))]
                from .snapshots import CLASS_NAMES
                record['supervision']={'source':'teacher','teacher_kind':KIND,'run':state['run'],
                    'group':state['group'],'split':'train','split_digest':config['split_digest'],
                    'class':CLASS_NAMES.index(state['character'])+1,'round':state['round'],
                    'context':{k:v for k,v in state.items() if k not in ('items','storage')},
                    'entries':entries,'targets':targets,'target_storage':sorted(stored),
                    'prefix_active':fixed,'prefix_stored':prefix['stored'],'removed':removed,
                    'rating':config.get('rating',300),'evidence':evidence}
            records.append(record)
    return {'kind':KIND,'name':state['name'],'run':state['run'],'group':state['group'],
        'split':'train','split_digest':config['split_digest'],'records':records,'failures':failures,
        'student_rollouts':len(rollouts),'seconds':time.monotonic()-start,'protocol':PROTOCOL,
        'fingerprints':fingerprints()}


def generate(experiment,output,gate,policy,*,limit=8,seconds=120,workers=4,seed=811):
    from .stage4 import sources,require_gate,initialize
    from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
    import multiprocessing as mp
    require_gate(gate);m,pool=sources(experiment);states=select_states(m,limit)
    config={'kind':KIND,'policy':str(policy),'policy_digest':__import__('hashlib').sha256(Path(policy).read_bytes()).hexdigest(),
        'seconds':seconds,'seed':seed,'split_digest':m['split_digest'],'fingerprints':fingerprints(),
        'pool_digest':digest([o for o in pool if o['split']=='train']),'workers':workers,'combat_workers':1}
    if seconds<=0 or seconds>120 or workers!=4:raise ValueError('prefix batch requires 4 workers and <=120 seconds per inventory')
    root=Path(output);root.mkdir(parents=True,exist_ok=True);manifest={'config':config,'states':states,'split_digest':m['split_digest']}
    path=root/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest:raise ValueError('prefix resume config mismatch')
    atomic_json(path,manifest)
    jobs=[(i,(s,[o for o in pool if o['split']=='train' and o['round']==s['round']],
                {**config,'rating':m.get('run_ratings',{}).get(s['run'],300)}))
          for i,s in enumerate(states) if not (root/f'state-{i:05d}.json').exists()]
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn'),initializer=initialize) as executor:
        iterator=iter(jobs);pending={}
        def submit():
            row=next(iterator,None)
            if row is not None:pending[executor.submit(prefix_job,row[1])]=row[0]
        for _ in range(workers):submit()
        while pending:
            done,_=wait(pending,timeout=30,return_when=FIRST_COMPLETED)
            if not done:print(json.dumps({'phase':'prefix_teacher','pending':len(pending)}),flush=True)
            for future in done:
                i=pending.pop(future);row=future.result();atomic_json(root/f'state-{i:05d}.json',row);submit()
                print(json.dumps({'phase':'prefix_teacher','state':i,'accepted':sum(r['accepted'] for r in row['records'])}),flush=True)
    return manifest


def distill(replay,base_cache,output):
    from .stage4 import sources
    root=Path(replay);m=json.loads((root/'manifest.json').read_text())
    meta=json.loads(Path(str(base_cache)+'.meta.json').read_text());experiment,pool=sources(meta['experiment'])
    checked=audit(replay,meta['experiment'])
    if not checked['passed']:raise ValueError('prefix replay audit failed: '+str(checked['errors']))
    if meta['split_digest']!=m['split_digest']:raise ValueError('prefix cache split mismatch')
    records=[]
    for i,s in enumerate(m['states']):
        row=json.loads((root/f'state-{i:05d}.json').read_text())
        if row['fingerprints']!=m['config']['fingerprints'] or row['split']!='train' or experiment['run_roles'][row['run']]!='train':
            raise ValueError('prefix replay source/role mismatch')
        for r in row['records']:
            if r['accepted']:records.append(r['supervision'])
    if not records:raise ValueError('no supported prefix improvements; do not train a fake teacher control')
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w') as f,Path(base_cache).open() as base:
        for line in base:
            if json.loads(line).get('source','human')=='human':f.write(line)
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    atomic_json(str(out)+'.meta.json',{**meta,'teacher_kind':KIND,'teacher_records':len(records),
        'prefix_manifest_digest':digest(m)})
    return len(records)


def audit(replay,experiment):
    from .stage4 import sources
    from .round5 import paired_evidence
    from engine.data import load_items
    from simulator.gd_core_engine import runtime_data
    from .lns import Geometry
    from collections import Counter
    root=Path(replay);manifest=json.loads((root/'manifest.json').read_text());m,_=sources(experiment)
    errors=[];rows=[];accepted=prefixes=0;fights=Counter();failures=Counter()
    geo=Geometry(load_items(),runtime_data())
    if manifest['split_digest']!=m['split_digest']:errors.append('split mismatch')
    if len({s['run'] for s in manifest['states']})!=len(manifest['states']):errors.append('duplicate training runs')
    for i,s in enumerate(manifest['states']):
        path=root/f'state-{i:05d}.json'
        if not path.exists():errors.append('missing '+path.name);continue
        row=json.loads(path.read_text());rows.append(row)
        if (row['name'],row['run'],row['group'])!=(s['name'],s['run'],s['group']):errors.append('inventory identity mismatch')
        if row['split']!='train' or m['run_roles'].get(row['run'])!='train':errors.append('non-training source')
        if row['fingerprints']!=manifest['config']['fingerprints']:errors.append('mixed source versions')
        entries=[unpositioned(e) for e in s['items']+s.get('storage',[])]
        for f in row['failures']:failures[f['reason']]+=1
        for r in row['records']:
            prefixes+=1
            a,b=r['confirmation']['results'];fights[a['fights']]+=1
            if len(a['outcomes'])!=len(b['outcomes']):errors.append('unpaired confirmation')
            evidence=paired_evidence(b['outcomes'],a['outcomes'])
            if evidence!=r['evidence']:errors.append('corrupt paired evidence')
            original={int(i):e for i,e in r['original_prefix']['active'].items()}
            fixed={int(i):e for i,e in r['fixed'].items()}
            if fixed!={i:e for i,e in original.items() if i not in r['removed']}:errors.append('unrecorded prefix removals')
            if not r['accepted']:continue
            accepted+=1
            if a['fights']!=64 or b['fights']!=64 or not evidence['supported'] or evidence['difference']<=0:
                errors.append('unsupported correction')
            task=r['supervision'];storage=set(task['target_storage'])
            if task['entries']!=entries or task['run']!=s['run'] or task['split']!='train':errors.append('supervision identity mismatch')
            if {int(i):e for i,e in task['prefix_active'].items()}!=fixed:errors.append('incompatible teacher input')
            active={i:{**e,'at':t[:2],'r':t[2]*90} for i,(e,t) in enumerate(zip(entries,task['targets'])) if i not in storage}
            stored={i:entries[i] for i in storage}
            try:validate_completion(s,entries,active,stored,geo,fixed,r['prefix_stored'])
            except (ValueError,KeyError) as exc:errors.append(str(exc))
    report={'passed':not errors,'errors':errors,'states':len(rows),'prefixes':prefixes,
        'accepted':accepted,'new_target_ratio':accepted/max(1,prefixes),'confirmation_sample_counts':dict(fights),
        'student_rollouts':sum(r['student_rollouts'] for r in rows),'failures':dict(failures),
        'by_class':dict(Counter(s['character'] for s in manifest['states'])),
        'seconds':sum(r['seconds'] for r in rows),'formal_test_used':False,
        'manifest_digest':digest(manifest)}
    atomic_json(root/'audit.json',report);return report
