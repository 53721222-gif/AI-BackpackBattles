"""One player/run split shared by every stage, with isolated opponent roles."""
from __future__ import annotations
import collections
import copy
import json
import random
from pathlib import Path
from .corpus import iter_rows
from .snapshots import run_key
from .provenance import digest, unpositioned, atomic_json, fingerprints

ROLES=('train','development','validation','test')


def group_key(row):
    return 'player:'+str(row['player_id']) if row.get('player_id') else 'run:'+run_key(row)


def make_manifest(corpus, pool_path, output, *, seed=611, train_states=512,
                  development_states=128, validation_states=128, test_states=256,
                  historical_replays=()):
    root=Path(output); path=root/'manifest.json'
    if path.exists():raise ValueError('experiment exists; preserve locked split and use a new directory')
    saved=json.loads(Path(pool_path).read_text()); pool=saved['snapshots']
    groups={}; old_runs=set()
    for replay in historical_replays:
        old=json.loads((Path(replay)/'manifest.json').read_text())
        old_runs.update(s['run'] for s in old['states'])
    for row in iter_rows(Path(corpus)):
        if float(row.get('rating') or 0)>=300 and str(row.get('entry_version')) in ('1.1.9','1109'):
            groups[run_key(row)]=group_key(row)
    old_groups={groups[r] for r in old_runs if r in groups}
    # Hash group assignment is stable irrespective of corpus traversal order.
    roles={}
    for group in set(groups.values()):
        x=int(digest([seed,group])[:12],16)/16**12
        roles[group]='train' if x<.65 else 'development' if x<.76 else 'validation' if x<.87 else 'test'
        if group in old_groups and roles[group]=='test':roles[group]='development'
    run_roles={r:roles[g] for r,g in groups.items()}
    rng=random.Random(seed); buckets=collections.defaultdict(list)
    for s in pool:
        if s['run'] not in run_roles:continue
        group=groups[s['run']];role=run_roles[s['run']]
        buckets[role,s['character'],min(2,(s['round']-1)//6)].append(s)
    for rows in buckets.values():rng.shuffle(rows)
    quotas=dict(zip(ROLES,(train_states,development_states,validation_states,test_states)))
    states=[]; selected_groups=set()
    for role,count in quotas.items():
        keys=sorted(k for k in buckets if k[0]==role); chosen=[]
        while len(chosen)<count:
            progress=False
            for key in keys:
                rows=buckets[key]
                while rows and groups[rows[-1]['run']] in selected_groups:rows.pop()
                if not rows:continue
                s=rows.pop();g=groups[s['run']];selected_groups.add(g)
                chosen.append({**s,'split':role,'group':g});progress=True
                if len(chosen)==count:break
            if not progress:raise ValueError(f'insufficient independent groups for {role}: {len(chosen)} < {count}')
        states+=chosen
    # No member of ANY inventory player's group appears as an opponent.
    opponents=[{**s,'split':run_roles[s['run']],'group':groups[s['run']]}
               for s in pool if s['run'] in groups and groups[s['run']] not in selected_groups]
    references={s['name']:{'items':s['items'],'storage':[]} for s in states}
    inventories=[{**{k:v for k,v in s.items() if k not in ('items','storage')},
                  'items':[unpositioned(e) for e in s['items']],'storage':[]} for s in states]
    for role in ROLES:
        rounds={s['round'] for s in inventories if s['split']==role}
        if any(not any(o['round']==r and o['split']==role for o in opponents) for r in rounds):
            raise ValueError(f'empty independent opponent bucket in {role}')
    core={'schema':1,'seed':seed,'game_version':'1.1.9','pool_signature':saved['signature'],
          'grouping':'player_id when present, otherwise run','run_groups':groups,
          'run_roles':run_roles,'counts':quotas,'states':inventories,
          'historical_groups_excluded_from_test':len(old_groups),
          'fingerprints':fingerprints()}
    core['split_digest']=digest({k:core[k] for k in ('seed','run_groups','run_roles','states')})
    atomic_json(root/'opponents.json',{'split_digest':core['split_digest'],'snapshots':opponents})
    atomic_json(root/'references.json',{'split_digest':core['split_digest'],'references':references})
    write_role_references(root,core,references)
    # Commit manifest last: incomplete setup can never masquerade as a locked split.
    atomic_json(path,core)
    return core


def write_role_references(root,manifest,references):
    """Partition preprocessing only; training audits then read names, not boards."""
    root=Path(root);index={s['name']:s['split'] for s in manifest['states']}
    for role in ROLES:
        atomic_json(root/f'references-{role}.json',{'split_digest':manifest['split_digest'],
                    'references':{n:references[n] for n,r in index.items() if r==role}})
    atomic_json(root/'references-index.json',{'split_digest':manifest['split_digest'],'roles':index})


def audit_manifest(root):
    root=Path(root);m=json.loads((root/'manifest.json').read_text())
    o=json.loads((root/'opponents.json').read_text())
    if (root/'references-index.json').exists():
        r=json.loads((root/'references-index.json').read_text());reference_names=set(r['roles'])
    else:
        r=json.loads((root/'references.json').read_text());reference_names=set(r['references'])
    errors=[];groups=collections.defaultdict(set)
    for run,role in m['run_roles'].items():groups[m['run_groups'][run]].add(role)
    if any(len(v)!=1 for v in groups.values()):errors.append('group crosses roles')
    state_groups={s['group'] for s in m['states']}
    actual_counts=collections.Counter(s['split'] for s in m['states'])
    if any(actual_counts[role]!=m['counts'].get(role,0) for role in ROLES):errors.append('locked inventory count mismatch')
    if len(state_groups)!=len(m['states']):errors.append('duplicate inventory group')
    if state_groups & {s['group'] for s in o['snapshots']}:errors.append('inventory group in opponents')
    for s in m['states']:
        if s['split']!=m['run_roles'][s['run']]:errors.append('inventory role mismatch')
        if any(set(e)&{'at','r','rotation','row','col'} for e in s['items']):errors.append('inventory coordinates')
        if s['name'] not in reference_names:errors.append('missing isolated reference')
        if 'roles' in r and (r['roles'].get(s['name'])!=s['split'] or not (root/f"references-{s['split']}.json").exists()):
            errors.append('reference role mismatch')
    for s in o['snapshots']:
        if s['split']!=m['run_roles'][s['run']]:errors.append('opponent role mismatch')
    expected=digest({k:m[k] for k in ('seed','run_groups','run_roles','states')})
    if expected!=m['split_digest'] or o['split_digest']!=expected or r['split_digest']!=expected:
        errors.append('split signature mismatch')
    report={'passed':not errors,'errors':errors,'split_digest':expected,
            'inventory_counts':dict(collections.Counter(s['split'] for s in m['states'])),
            'opponent_counts':dict(collections.Counter(s['split'] for s in o['snapshots']))}
    return report


def prepare_experiment(corpus, output, root, item_db, index_map):
    from .corpus import make_examples
    m=json.loads((Path(root)/'manifest.json').read_text())
    if not audit_manifest(root)['passed']:raise ValueError('experiment split audit failed')
    index={n:i+1 for i,n in enumerate(sorted(item_db))}
    count=collections.Counter(); out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w') as f:
        for row in iter_rows(Path(corpus)):
            role=m['run_roles'].get(run_key(row))
            if role not in ('train','validation'):continue
            for e in make_examples(row,{},index,item_db,index_map=index_map):
                e['split']=role;e['split_digest']=m['split_digest']
                f.write(json.dumps(e,separators=(',',':'))+'\n');count[role]+=1
    atomic_json(str(output)+'.meta.json',{'item_to_idx':index,'stats':dict(count),
        'split_digest':m['split_digest'],'experiment':str(Path(root).resolve()),'kind':'repair-corpus-v1'})
    return dict(count)
