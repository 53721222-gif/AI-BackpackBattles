"""Extend a locked experiment without changing its evaluation inventories/pools."""
from __future__ import annotations

import collections
import copy
import json
from pathlib import Path

from .corpus import iter_rows, make_examples
from .experiment import audit_manifest, group_key, ROLES
from .provenance import atomic_json, digest, fingerprints, unpositioned
from .snapshots import run_key, snapshot


def rank_band(rating):
    return 'grandma' if rating >= 550 else 'grandmaster' if rating >= 480 else 'master' if rating >= 400 else 'diamond'


def extended_roles(parent, rows):
    """Assign new runs by stable group hashes, folding exact duplicate content.

    Existing roles always win. Existing cross-role duplicate content is an
    explicit audit failure rather than silently contaminating the new cache.
    """
    groups = dict(parent['run_groups']); roles = dict(parent['run_roles'])
    group_roles = {groups[r]: role for r, role in roles.items()}
    content = collections.defaultdict(list); metadata = {}
    for row in rows:
        key = run_key(row)
        if float(row.get('rating') or 0) < 300 or str(row.get('entry_version')) not in ('1.1.9', '1109'):
            continue
        content[digest([row['entry_version'], row['class'], row['rounds'], row.get('results')])].append(key)
        metadata[key] = {'rating': float(row['rating']), 'class': int(row['class']),
                         'group': group_key(row), 'source': row.get('_source_shard')}
    aliases = {}; duplicate_sets = []
    for keys in content.values():
        old = sorted(k for k in keys if k in roles)
        existing = {roles[k] for k in old}
        if len(existing) > 1:
            raise ValueError('existing cross-role duplicate runs: ' + str(old))
        canonical = old[0] if old else min(keys)
        group = groups[canonical] if old else metadata[canonical]['group']
        known = {group_roles[metadata[k]['group']] for k in keys if metadata[k]['group'] in group_roles}
        if existing | known and len(existing | known) > 1:
            raise ValueError('duplicate/player group crosses locked roles')
        if existing or known:
            role = next(iter(existing | known))
        else:
            x = int(digest([parent['seed'], group])[:12], 16) / 16**12
            role = 'train' if x < .65 else 'development' if x < .76 else 'validation' if x < .87 else 'test'
        for key in keys:
            if key not in roles:
                groups[key] = group; roles[key] = role
            group_roles[groups[key]] = roles[key]
            aliases[key] = canonical
        if len(keys) > 1:
            duplicate_sets.append(keys)
    return groups, roles, aliases, metadata, duplicate_sets


def extend_experiment(corpus, parent_root, output, item_db, index_map):
    parent_root = Path(parent_root); root = Path(output)
    if (root / 'manifest.json').exists():
        raise ValueError('locked round5 experiment exists; use its existing artifacts or another directory')
    if not audit_manifest(parent_root)['passed']:
        raise ValueError('parent split audit failed')
    parent = json.loads((parent_root / 'manifest.json').read_text())
    groups, roles, aliases, metadata, duplicates = extended_roles(parent, iter_rows(Path(corpus)))
    # The benchmark is frozen byte-for-byte at the snapshot level. New data is
    # used for training; no different opponent distribution can inflate gains.
    old_opponents = json.loads((parent_root / 'opponents.json').read_text())['snapshots']
    frozen = [s for s in parent['states'] if s['split'] != 'train']
    old_train = [s for s in parent['states'] if s['split'] == 'train']
    old_train_refs = json.loads((parent_root / 'references-train.json').read_text())['references']
    expert_candidates = []; skipped = collections.Counter(); rank_counts = collections.Counter()
    for row in iter_rows(Path(corpus)):
        key = run_key(row)
        if key not in roles or aliases[key] != key:
            continue
        rank_counts[rank_band(metadata[key]['rating'])] += 1
        if roles[key] != 'train' or metadata[key]['rating'] < 480:
            continue
        # Choose one round per run, balanced over early/middle/late by its key.
        n = len(row.get('rounds') or [])
        bucket = int(digest(key)[:8], 16) % 3
        rounds = sorted(range(1, n + 1), key=lambda r: (min(2, (r-1)//6) != bucket, digest([key, r])))
        for r in rounds:
            try:
                s = snapshot(row, r, index_map, item_db)
            except (ValueError, KeyError, TypeError) as e:
                skipped[str(e).split(':')[0]] += 1; continue
            expert_candidates.append({**s, 'split': 'train', 'group': groups[key]}); break
    # Reserve 96/128 diagnostic teachers for experts, taking all Grandma runs
    # first. The other 32 preserve broad inventory coverage.
    expert_candidates.sort(key=lambda s: (-metadata[s['run']]['rating'], digest(s['run'])))
    experts = expert_candidates[:96]
    selected = {s['group'] for s in experts}
    broad = [s for s in old_train if s['group'] not in selected]
    teachers = experts + broad[:max(0, 128-len(experts))]
    selected = {s['group'] for s in teachers}
    training = teachers + [s for s in old_train if s['group'] not in selected]
    training = training[:parent['counts']['train']]
    if len(training) != parent['counts']['train']:
        raise ValueError('insufficient training inventory groups')
    states = training + frozen
    # Expert references are training-only. Validation originals never seed a
    # teacher constructor; their only use is independent evaluation.
    refs = dict(old_train_refs)
    refs.update({s['name']: {'items': s['items'], 'storage': []} for s in experts})
    inventories = [{**s, 'items': [unpositioned(e) for e in s['items']], 'storage': []} if s['split']=='train' else s for s in states]
    chosen_groups = {s['group'] for s in inventories}
    train_opponents = [s for s in old_opponents if s['split']=='train' and s['group'] not in chosen_groups]
    opponents = train_opponents + [s for s in old_opponents if s['split']!='train']
    m = {**parent, 'schema': 2, 'run_groups': groups, 'run_roles': roles, 'states': inventories,
         'parent_experiment': str(parent_root.resolve()), 'parent_split_digest': parent['split_digest'],
         'run_ratings': {k: v['rating'] for k,v in metadata.items()},
         'canonical_runs': aliases, 'fingerprints': fingerprints(),
         'extension': {'new_runs': len(roles)-len(parent['run_roles']),
                       'rank_counts': dict(rank_counts), 'duplicate_sets': duplicates,
                       'expert_teachers': len(experts), 'excluded': dict(skipped)}}
    m['split_digest'] = digest({k:m[k] for k in ('seed','run_groups','run_roles','states')})
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root/'opponents.json', {'split_digest':m['split_digest'], 'snapshots':opponents})
    atomic_json(root/'references-train.json', {'split_digest':m['split_digest'],
                'references':{s['name']:refs[s['name']] for s in training}})
    # Copy sealed role files opaquely, changing their provenance header only.
    for role in ('development','validation','test'):
        source=(parent_root/f'references-{role}.json').read_bytes()
        (root/f'references-{role}.json').write_bytes(source.replace(parent['split_digest'].encode(),m['split_digest'].encode()))
    atomic_json(root/'references-index.json', {'split_digest':m['split_digest'],
                'roles':{s['name']:s['split'] for s in inventories}})
    atomic_json(root/'manifest.json',m)
    report = audit_extension(root)
    atomic_json(root/'extension-audit.json',report)
    if not report['passed']:
        raise ValueError('extension audit failed: '+str(report['errors']))
    return m


def audit_extension(root):
    report=audit_manifest(root); m=json.loads((Path(root)/'manifest.json').read_text())
    if 'parent_experiment' not in m:
        return report
    p=Path(m['parent_experiment']); parent=json.loads((p/'manifest.json').read_text())
    errors=report['errors']
    if any(m['run_roles'].get(k)!=v or m['run_groups'].get(k)!=parent['run_groups'][k] for k,v in parent['run_roles'].items()):
        errors.append('changed existing run role/group')
    a=[s for s in parent['states'] if s['split']!='train']; b=[s for s in m['states'] if s['split']!='train']
    if a!=b: errors.append('changed frozen evaluation inventories')
    old=json.loads((p/'opponents.json').read_text())['snapshots'];new=json.loads((Path(root)/'opponents.json').read_text())['snapshots']
    if [s for s in old if s['split']!='train']!=[s for s in new if s['split']!='train']:
        errors.append('changed frozen evaluation opponents')
    for role in ('development','validation','test'):
        expected=(p/f'references-{role}.json').read_bytes().replace(parent['split_digest'].encode(),m['split_digest'].encode())
        if (Path(root)/f'references-{role}.json').read_bytes()!=expected:errors.append('changed '+role+' reference payload')
    for run,canonical in m.get('canonical_runs',{}).items():
        if m['run_roles'][run]!=m['run_roles'][canonical]:errors.append('duplicate content crosses roles')
    training_path=Path(root)/'training-opponents.json'
    if training_path.exists():
        t=json.loads(training_path.read_text());selected={s['group'] for s in m['states']}
        if t['split_digest']!=m['split_digest'] or t['signature']!=digest(t['snapshots']):errors.append('training pool signature mismatch')
        if any(s['split']!='train' or m['run_roles'].get(s['run'])!='train' or s['group'] in selected
               or m['run_groups'].get(s['run'])!=s['group'] for s in t['snapshots']):errors.append('training pool contamination')
    return {**report,'passed':not errors,'errors':errors,'parent_split_digest':parent['split_digest'],
            'frozen_evaluation_verified':not errors, 'new_runs':m['extension']['new_runs'],
            'rank_counts':m['extension']['rank_counts']}


def prepare_ranked(corpus, output, root, item_db, index_map):
    if not audit_extension(root)['passed']:raise ValueError('extension audit failed')
    m=json.loads((Path(root)/'manifest.json').read_text()); index={n:i+1 for i,n in enumerate(sorted(item_db))}
    counts=collections.Counter(); tiers=collections.Counter();out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.tmp')
    with tmp.open('w') as f:
        for row in iter_rows(Path(corpus)):
            key=run_key(row);role=m['run_roles'].get(key)
            if role not in ('train','validation') or m['canonical_runs'].get(key)!=key:continue
            rating=float(row['rating'])
            for e in make_examples(row,{},index,item_db,index_map=index_map):
                e.update(split=role,split_digest=m['split_digest'],rating=rating,rank_band=rank_band(rating),source='human')
                f.write(json.dumps(e,separators=(',',':'))+'\n');counts[role]+=1;tiers[role+'/'+rank_band(rating)]+=1
    tmp.replace(out)
    atomic_json(str(output)+'.meta.json',{'item_to_idx':index,'stats':dict(counts),'rank_counts':dict(tiers),
        'split_digest':m['split_digest'],'experiment':str(Path(root).resolve()),'kind':'repair-corpus-v2',
        'sampling_unit':'run within class; round uniform within run','parent_split_digest':m['parent_split_digest']})
    return {'counts':dict(counts),'ranks':dict(tiers)}
