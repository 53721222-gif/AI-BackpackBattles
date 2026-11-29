"""Freeze training, inner screening and fresh public development without reading the formal holdout."""
from collections import Counter
import json
from pathlib import Path

from backpack_ai.cli import _maps
from backpack_ai.corpus import iter_rows
from backpack_ai.joint_data import VERSION, board_signature, file_digest, load_masters, state_from
from backpack_ai.provenance import atomic_json, digest
from backpack_ai.snapshots import run_key
from backpack_v2.late_data import CORPUS_V2_DIR, JOINT_DATA_DIR, ROOT, _stratify
from backpack_v2.late_experiment import checked_read
from backpack_v2.semantics import get_catalog
from engine.data import load_items
from simulator.gd_core_engine import runtime_data

BASE = ROOT / 'output/backpack_v2/late119b'
FROZEN = BASE / 'frozen'
OUT = ROOT / 'output/backpack_v2/direct119b'
BANDS = ((16, 18), (13, 15), (9, 12), (1, 8))


def fresh_development(extra_exclusions=(), *, permit_shortfall=False):
    excluded = set(extra_exclusions)
    for path in [*JOINT_DATA_DIR.glob('*.json'), CORPUS_V2_DIR/'train_boards.json',
                 CORPUS_V2_DIR/'train_opponents.json']:
        rows = json.loads(path.read_text())
        if isinstance(rows, list):
            for board in rows:
                excluded.update((board.get('run'), board.get('group')))
    index, db, rt = _maps(), load_items(), runtime_data()
    _, masters, _ = load_masters((ROOT/'human_masters').glob('*.db'), index, db, rt, 119)
    reserved, fingerprints, possible = set(), set(), []
    for row in iter_rows(ROOT/'shards'):
        if str(row.get('entry_version')) != VERSION or float(row.get('rating') or 0) < 300:
            continue
        day = row['_source_shard'][:10]
        run = run_key(row)
        group = 'player:'+str(row['player_id']) if row.get('player_id') else 'run:'+str(row.get('run_id') or run)
        ids = (run, group)
        sigs = [board_signature(row['class'], i, rd, index['empty_socket_id']) for i, rd in enumerate(row['rounds'], 1)]
        sig = digest(sigs)
        if not ('2026-10-19' <= day <= '2026-10-25') or excluded.intersection(ids):
            reserved.update(ids)
            fingerprints.add(sig)
            continue
        hits = Counter(m for s in sigs for m in masters.get(s, ()))
        if any(hits[m] >= 3 for s in sigs[6:] for m in masters.get(s, ())):
            continue
        possible.append((row, day, ids, sig))
    eligible = []
    for row, day, ids, sig in possible:
        if sig in fingerprints or reserved.intersection(ids):
            continue
        fingerprints.add(sig)
        # One candidate per band per run keeps long runs from dominating selection.
        for low, high in BANDS:
            order = sorted(range(low, min(high, len(row['rounds']))+1), key=lambda n: digest([ids,n]))
            for n in order:
                try:
                    board = state_from(row,n,index,db,rt,role='development',group=ids[1],date=day)
                except (ValueError, KeyError, TypeError, IndexError):
                    continue
                eligible.append(board)
                break
    quotas = dict(zip(BANDS,(48,24,12,12)))
    if permit_shortfall:
        selected = []
        used = set()
        for band,target in quotas.items():
            pool = [r for r in eligible if band[0]<=r["round"]<=band[1] and not used.intersection((r["run"],r["group"]))]
            count = min(target,len({r["group"] for r in pool}))
            chosen = _stratify(pool,{band:count},19842,get_catalog())
            selected.extend(chosen)
            used.update(r[k] for r in chosen for k in ("run","group"))
        return selected
    return _stratify(eligible, quotas, 19842, get_catalog())


def prepare():
    manifest = OUT/'split.json'
    if manifest.exists():
        data = json.loads(manifest.read_text())
        for name, checksum in data['files'].items():
            if file_digest(OUT/name) != checksum:
                raise ValueError(f'changed split member {name}')
        return data
    refs = sum((checked_read(FROZEN,'references-'+k+'.json') for k in ('pilot','expansion')), [])
    train = _stratify(refs,dict(zip(BANDS,(192,96,32))),19840,get_catalog())
    taken = {v[k] for v in train for k in ('group','run')}
    available = [r for r in refs if not taken.intersection((r['group'],r['run']))]
    screen = _stratify(available,dict(zip(BANDS,(16,8,4,4))),19841,get_catalog())
    taken.update(v[k] for v in screen for k in ('group','run'))
    bank = [r for r in available if not taken.intersection((r['group'],r['run']))]
    dev = fresh_development()
    members = {'train':train,'screen':screen,'bank':bank,'development':dev}
    owners = {}
    for name,rows in members.items():
        for row in rows:
            for key in ('group','run'):
                if owners.setdefault(row[key],name) != name:
                    raise ValueError('cross-role identity')
    files = {}
    for name, rows in members.items():
        p = OUT/(name+'.json')
        atomic_json(p,rows)
        files[p.name] = file_digest(p)
    result = {'game':'1.1.9b','files':files,'counts':{k:len(v) for k,v in members.items()},
              'development_dates':['2026-10-19','2026-10-25'],'formal_member_read':False}
    atomic_json(manifest,result)
    return result


def independent_development():
    import re
    marker = OUT/'independent-development-meta.json'
    target = OUT/'independent-development.json'
    if marker.exists():
        info = json.loads(marker.read_text())
        if info.get('audit_version')==2 and file_digest(target)!=info['sha256']:
            raise ValueError('independent development split changed')
        if info.get('audit_version')==2:
            return info
    pattern = re.compile(rb'run_id:[0-9a-fA-F-]{36}')
    used = set()
    files = 0
    for path in sorted((ROOT/'output/backpack_ai').rglob('*')):
        if path.suffix not in ('.json','.jsonl') or 'joint-v1' in path.parts or 'manifest' in path.name:
            # Assignment manifests enumerate all available runs, including never sampled runs.
            continue
        with path.open('rb') as stream:
            tail = b''
            while chunk := stream.read(1<<20):
                data = tail+chunk
                used.update(m.decode() for m in pattern.findall(data))
                tail = data[-48:]
        files += 1
    boards = fresh_development(used,permit_shortfall=True)
    atomic_json(target,boards)
    info = {'audit_version':2,'sha256':file_digest(target),'n':len(boards),'historical_files':files,'excluded_runs':len(used),
            'counts':{f'{a}-{b}':sum(a<=r['round']<=b for r in boards) for a,b in BANDS}}
    atomic_json(marker,info)
    return info


if __name__ == '__main__':
    print(prepare())
