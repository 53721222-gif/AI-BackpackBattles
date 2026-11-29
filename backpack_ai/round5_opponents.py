"""Refresh training opponents from new shards; sealed evaluation pools stay fixed."""
from __future__ import annotations
import collections
import json
import random
from pathlib import Path

from .corpus import iter_rows
from .pool import source_signature
from .provenance import atomic_json,digest
from .snapshots import run_key,snapshot


def refresh_training_opponents(experiment,corpus,item_db,index_map,capacity=64):
    from .round5_data import audit_extension
    if not audit_extension(experiment)['passed']:raise ValueError('extension audit failed')
    root=Path(experiment);m=json.loads((root/'manifest.json').read_text())
    signature=source_signature(corpus,index_map,capacity,300)
    target=root/'training-opponents.json'
    if target.exists():
        previous=json.loads(target.read_text())
        if previous['source_signature']!=signature or previous['split_digest']!=m['split_digest']:
            raise ValueError('training pool already locked with different data/config')
        return previous['audit']
    excluded={s['group'] for s in m['states']};rng=random.Random(733)
    buckets=collections.defaultdict(list);counts=collections.Counter();audit=collections.Counter()
    for row in iter_rows(Path(corpus)):
        key=run_key(row)
        if m['run_roles'].get(key)!='train' or m['canonical_runs'].get(key)!=key:continue
        if m['run_groups'][key] in excluded:continue
        audit['runs']+=1
        for round_no in range(1,len(row.get('rounds') or [])+1):
            try:s=snapshot(row,round_no,index_map,item_db)
            except (ValueError,KeyError,TypeError):audit['invalid_rounds']+=1;continue
            s.update(split='train',group=m['run_groups'][key])
            bucket=(round_no,s['character']);counts[bucket]+=1;pool=buckets[bucket]
            if len(pool)<capacity:pool.append(s)
            else:
                j=rng.randrange(counts[bucket])
                if j<capacity:pool[j]=s
            audit['valid_rounds']+=1
    samples=[]
    for key,pool in sorted(buckets.items()):
        for s in pool:s['pool_weight']=counts[key]/len(pool)
        samples.extend(pool)
    report={**dict(audit),'retained':len(samples),'capacity_per_round_class':capacity,
            'buckets':{str(k):v for k,v in counts.items()}}
    atomic_json(target,{'schema':1,'split_digest':m['split_digest'],'source_signature':signature,
                'signature':digest(samples),'audit':report,'snapshots':samples})
    return report


if __name__=='__main__':
    import argparse
    from .cli import _maps
    from engine.data import load_items
    p=argparse.ArgumentParser();p.add_argument('--experiment',default='output/backpack_ai/round5/experiment')
    p.add_argument('--corpus',default='shards');args=p.parse_args()
    print(json.dumps(refresh_training_opponents(args.experiment,args.corpus,load_items(),_maps())))
