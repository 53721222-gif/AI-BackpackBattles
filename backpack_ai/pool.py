"""Audited bounded reservoirs by run split, round and class."""
from __future__ import annotations
import collections
import hashlib
import json
import random
from pathlib import Path
from .snapshots import SCHEMA, snapshot
from .corpus import iter_rows


def source_signature(path, index_map, capacity, min_rating):
    files = sorted(p for p in Path(path).iterdir() if p.suffix in ('.bin', '.gz', '.jsonl', '.py'))
    raw = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    raw.extend([SCHEMA, capacity, min_rating, index_map])
    return hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()


def build_pool(path, item_db, index_map, min_rating=300, capacity=64, cache=None):
    signature = source_signature(path, index_map, capacity, min_rating)
    if cache and Path(cache).exists():
        saved = json.loads(Path(cache).read_text())
        if saved.get('signature') == signature:
            return saved['snapshots'], saved['audit']
    rng = random.Random(9173)
    pools, counts = {}, collections.Counter()
    audit = {'schema': SCHEMA, 'runs': 0, 'eligible_runs': 0, 'snapshots': 0,
             'excluded': collections.Counter(), 'shards': collections.Counter()}
    for row in iter_rows(Path(path)):
        audit['runs'] += 1
        audit['shards'][row.get('_source_shard', 'unknown')] += 1
        if row.get('rating') is None or float(row['rating']) < min_rating:
            audit['excluded']['rating_missing_or_below_300'] += 1
            continue
        if str(row.get('entry_version')) not in ('1.1.9', '1109'):
            audit['excluded']['version'] += 1
            continue
        audit['eligible_runs'] += 1
        for rnd in range(1, len(row.get('rounds') or []) + 1):
            try:
                sample = snapshot(row, rnd, index_map, item_db)
            except (ValueError, KeyError, TypeError) as exc:
                audit['excluded'][str(exc).split(':')[0]] += 1
                continue
            key = (sample['split'], rnd, sample['character'])
            counts[key] += 1
            audit['snapshots'] += 1
            pool = pools.setdefault(key, [])
            if len(pool) < capacity:
                pool.append(sample)
            else:
                i = rng.randrange(counts[key])
                if i < capacity:
                    pool[i] = sample
    result = []
    for key, pool in sorted(pools.items()):
        for sample in pool:
            sample['pool_weight'] = counts[key] / len(pool)
        result.extend(pool)
    audit['buckets'] = {f'{s}/{r}/{c}': n for (s, r, c), n in counts.items()}
    audit['retained'] = len(result)
    if cache:
        target = Path(cache)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps({'signature': signature, 'audit': audit, 'snapshots': result},
                                  ensure_ascii=False, separators=(',', ':')))
        tmp.replace(target)
    return result, audit
