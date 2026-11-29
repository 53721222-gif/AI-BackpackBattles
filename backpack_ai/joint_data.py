"""Chronological, run-isolated inventories and paired opponent panels for joint search."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
import hashlib
import heapq
import json
from pathlib import Path
import random
import sqlite3

from .corpus import iter_rows
from .inference import validate_request
from .provenance import atomic_json, digest, unpositioned
from .snapshots import CLASS_NAMES, run_key, snapshot


SCHEMA = 1
VERSION = '1.1.9'
MASTER_VERSION = 1001009
QUOTAS = {'train': 2000, 'development': 128, 'validation': 256, 'test': 512}
PANELS = ('search', 'labels', 'confirmation')


def file_digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def role_for_date(date):
    if '2026-09-17' <= date <= '2026-10-18':
        return 'train'
    if '2026-10-19' <= date <= '2026-10-25':
        return 'development'
    if '2026-10-26' <= date <= '2026-10-30':
        return 'validation'
    if '2026-11-01' <= date <= '2026-11-04':
        return 'test'
    raise ValueError(f'no chronological split for shard date {date!r}')


def decode_history_round(value, index_map, persistent_bits, *, sockets=None):
    """Decode serializeRound without importing the Windows-only GUI package."""
    if not isinstance(value, str) or not value:
        raise ValueError('empty history round')
    digits = [ord(char) - 62 for char in value]
    if any(digit not in range(64) for digit in digits):
        raise ValueError('invalid history bit string')
    packed = int(''.join(f'{digit:06b}' for digit in digits), 2)
    left = len(digits) * 6

    def read(width):
        nonlocal left
        left -= width
        if left < 0:
            raise ValueError('truncated history round')
        return (packed >> left) & ((1 << width) - 1)

    health, stamina = read(10), read(10)
    if health <= 0 or health > 999 or stamina > 999:
        raise ValueError('invalid history battle context')
    items = []
    item_bits = (index_map['total_items'] - 1).bit_length()
    gem_bits = (index_map['total_num_gems_ceil'] - 1).bit_length()
    sockets = index_map['num_sockets'] if sockets is None else sockets
    while left >= 8:
        gid, col, row, facing = read(item_bits), read(4), read(4), read(2)
        name = index_map['index_to_name'].get(str(gid))
        if name is None:
            raise ValueError('unknown history item index')
        item = {'gid': gid, 'x': col, 'y': row, 'f': facing}
        count = sockets.get(name, 0)
        if count and read(1):
            gems = [read(gem_bits) for _ in range(count)]
            if any(g >= len(index_map['gem_order']) and g != index_map['empty_socket_id'] for g in gems):
                raise ValueError('unknown history gem index')
            item['g'] = gems
        width = persistent_bits.get(name, 0)
        if width:
            data = read(width)
            # Godot's toGodotString zero-pads the last six-bit group on the right.
            padded = data << ((-width) % 6)
            item['pd'] = ''.join(chr(62 + ((padded >> shift) & 63))
                                 for shift in range(((width + 5) // 6 - 1) * 6, -1, -6))
        items.append(item)
    if left >= 6 or read(left) or not items:
        raise ValueError('invalid history padding or empty inventory')
    return {'health': health, 'stamina': stamina, 'items': items}


def board_signature(class_id, round_no, row, empty_gem):
    """Cross-source identity. Instance order is kept separately for replay."""
    items = row.get('items') or []
    if not items:
        return None
    min_x = min(item['x'] for item in items)
    min_y = min(item['y'] for item in items)
    canonical = []
    for item in items:
        gems = list(item.get('g') or [])
        while gems and gems[-1] == empty_gem:
            gems.pop()
        canonical.append((item['gid'], item['x'] - min_x, item['y'] - min_y,
                          item.get('f', 0), tuple(gems), item.get('pd') or ''))
    return digest([class_id, round_no, sorted(canonical)])


def state_from(row, round_no, index_map, db, runtime, *, role, group, date):
    state = snapshot(row, round_no, index_map, db)
    validate_request(state, db, runtime)
    results = row.get('results') or []
    state.update({
        'split': role, 'group': group, 'date': date,
        'rating': float(row.get('rating') or 0),
        'prior_wins': sum(result == 0 for result in results[:round_no - 1])
        if len(results) >= round_no - 1 else None,
    })
    return state


def cold(state):
    return {**state, 'items': [unpositioned(item) for item in state['items']]}


def load_masters(paths, index_map, db, runtime, seed):
    master_rows = []
    signatures = defaultdict(set)
    audit = {}
    persistent_bits = {name: 6 * int(item.get('named_params', {}).get('effects', 0))
                       for name, item in db.items() if 'Ring' in name}
    for path in sorted(paths):
        player = path.stem
        stats = Counter()
        grouped = defaultdict(list)
        connection = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
        try:
            rows = connection.execute(
                'SELECT d.runID, r.class, r.rank, date(r.time, \'unixepoch\'), '
                'd.roundID, d.result, d.health, d.stamina, d.buildInfo '
                'FROM roundData d JOIN runData r USING(runID) WHERE r.version=? '
                'ORDER BY d.runID, d.roundID', (MASTER_VERSION,),
            )
            for run, class_id, rating, date, round_no, result, health, stamina, raw in rows:
                grouped[run].append((round_no, class_id, rating, date, result, health, stamina, raw))
        finally:
            connection.close()
        stats['runs'] = len(grouped)
        for run, rows in grouped.items():
            group = f'master:{player}:{run}'
            results = [-1] * 18
            eligible = defaultdict(list)
            for round_no, class_id, rating, date, result, health, stamina, raw in rows:
                stats['raw_rounds'] += 1
                if not 1 <= round_no <= 18:
                    stats['invalid_round'] += 1
                    continue
                results[round_no - 1] = result
                try:
                    rd = decode_history_round(raw, index_map, persistent_bits)
                    key = board_signature(class_id, round_no, rd, index_map['empty_socket_id'])
                    signatures[key].add(group)
                    if (rd['health'], rd['stamina']) != (health, stamina):
                        stats['post_round_columns_differ'] += 1
                    if rating < 300:
                        stats['outside_ranked_cohort'] += 1
                        continue
                    record = {'class': class_id, 'entry_version': VERSION, 'rating': rating,
                              'corpus_key': group, 'rounds': [None] * (round_no - 1) + [rd],
                              'results': results}
                    state = state_from(record, round_no, index_map, db, runtime,
                                       role='master', group=group, date=date)
                except (ValueError, KeyError, TypeError, IndexError) as exc:
                    stats['reject: ' + str(exc).split(':', 1)[0]] += 1
                    continue
                state['player'] = player
                eligible[(round_no - 1) // 6].append(state)
                stats['accepted_rounds'] += 1
            for options in eligible.values():
                master_rows.append(min(options, key=lambda state: digest([seed, state['name']])))
        audit[player] = dict(stats)
    return master_rows, signatures, audit


def _stratified(boards, quota, seed):
    bins = defaultdict(list)
    for state in boards:
        bins[state['character'], (state['round'] - 1) // 6].append(state)
    for rows in bins.values():
        rows.sort(key=lambda state: digest([seed, state['name']]), reverse=True)
    chosen, groups = [], set()
    keys = sorted(bins)
    while len(chosen) < quota:
        before = len(chosen)
        for key in keys:
            rows = bins[key]
            while rows and rows[-1]['group'] in groups:
                rows.pop()
            if rows:
                state = rows.pop()
                chosen.append(state)
                groups.add(state['group'])
                if len(chosen) == quota:
                    break
        if len(chosen) == before:
            raise ValueError(f'insufficient eligible independent inventories: {before}/{quota}')
    return chosen


def prepare(shards, masters, root, index_map, db, runtime, *, seed=1419, quotas=None):
    root, shards, masters = Path(root), Path(shards), Path(masters)
    quotas = dict(QUOTAS if quotas is None else quotas)
    sources = sorted(path for folder in (shards, masters) for path in folder.iterdir()
                     if path.is_file() and path.suffix in ('.bin', '.gz', '.py', '.db', '.jsonl'))
    config = {'schema': SCHEMA, 'seed': seed, 'quotas': quotas, 'item_map': digest(index_map),
              'sources': {str(path.resolve()): file_digest(path) for path in sources},
              'decoder': file_digest(__file__)}
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        manifest = read_manifest(root)
        if manifest['config'] != config:
            raise ValueError('prepared split has a different source or configuration')
        return manifest

    master_rows, master_signatures, master_audit = load_masters(masters.glob('*.db'), index_map, db, runtime, seed)
    signatures, run_ids, identities = set(), set(), {}
    candidates, panel_heaps = defaultdict(list), defaultdict(list)
    audit = Counter()
    rng = random.Random(seed)
    for row in iter_rows(shards):
        audit['raw_runs'] += 1
        audit['raw_rounds'] += len(row.get('rounds') or [])
        if float(row.get('rating') or 0) < 300 or str(row.get('entry_version')) != VERSION:
            continue
        audit['ranked_runs'] += 1
        date = row['_source_shard'][:10]
        role = role_for_date(date)
        key = run_key(row)
        rounds = row.get('rounds') or []
        sigs = [board_signature(row['class'], number, rd, index_map['empty_socket_id'])
                for number, rd in enumerate(rounds, 1)]
        sig = digest(sigs)
        identity = row.get('run_id') or key
        if not any(sigs) or identity in run_ids or sig in signatures:
            audit['duplicate_run'] += 1
            continue
        signatures.add(sig)
        run_ids.add(identity)
        hits = Counter(group for sig in sigs for group in master_signatures.get(sig, ()))
        late = {group for sig in sigs[6:] for group in master_signatures.get(sig, ())}
        if any(count >= 3 and group in late for group, count in hits.items()):
            audit['master_overlap'] += 1
            continue
        group = 'player:' + str(row['player_id']) if row.get('player_id') else 'run:' + identity
        assign = int(digest([seed, group, 'purpose'])[:8], 16) % 100
        purpose = 'inventory' if assign < 64 else PANELS[(assign - 64) // 12]
        owner = identities.setdefault(group, (role, purpose))
        if owner != (role, purpose):
            audit['cross_date_player'] += 1
            continue
        audit[f'{role}/{purpose}/runs'] += 1

        round_order = list(range(1, len(rounds) + 1))
        rng.shuffle(round_order)
        phases = set()
        for number in round_order:
            phase = (number - 1) // 6
            if purpose == 'inventory' and phase in phases:
                continue
            if purpose != 'inventory':
                band = min(5, int(float(row['rating']) - 300) // 50)
                bucket = panel_heaps[role, purpose, number, band]
                priority = rng.random()
                if len(bucket) >= 36 and priority <= bucket[0][0]:
                    continue
            try:
                state = state_from(row, number, index_map, db, runtime,
                                   role=role, group=group, date=date)
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                audit['reject: ' + str(exc).split(':', 1)[0]] += 1
                continue
            if purpose == 'inventory':
                phases.add(phase)
                candidates[role].append(state)
            else:
                state['purpose'] = purpose
                pair = (priority, state['name'], state)
                if len(bucket) < 36:
                    heapq.heappush(bucket, pair)
                else:
                    heapq.heapreplace(bucket, pair)
    members = {}
    for role, quota in quotas.items():
        boards = _stratified(candidates[role], quota, seed)
        members[f'inventories-{role}'] = [cold(board) for board in boards]
        members[f'references-{role}'] = boards
        for purpose in PANELS:
            members[f'{purpose}-{role}'] = [
                row for (r, p, _, _), heap in sorted(panel_heaps.items()) if (r, p) == (role, purpose)
                for _, _, row in sorted(heap, reverse=True)
            ]
    members['inventories-master'] = [cold(row) for row in master_rows]
    members['references-master'] = master_rows
    checks = audit_members(members)
    root.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in members.items():
        path = root / f'{name}.json'
        atomic_json(path, rows)
        files[name] = file_digest(path)
    manifest = {'config': config, 'audit': dict(audit), 'master_audit': master_audit,
                'isolation': checks, 'files': files}
    manifest['split_digest'] = digest(manifest)
    atomic_json(manifest_path, manifest)
    return manifest


def audit_members(members):
    ownership = {}
    counts = {}
    for name, rows in sorted(members.items()):
        purpose, role = name.split('-', 1)
        if purpose == 'references':
            continue
        counts[name] = len(rows)
        for row in rows:
            if row['split'] != role:
                raise ValueError(f'{name} contains the wrong split')
            identity = row['group']
            owner = ownership.setdefault(identity, name)
            if owner != name:
                raise ValueError(f'group crosses panels: {identity} in {owner} and {name}')
            if purpose == 'inventories' and any('at' in e or 'r' in e for e in row['items']):
                raise ValueError('cold inventory contains placement information')
        if purpose in PANELS:
            actual = {row['round'] for row in rows}
            if actual != set(range(1, 19)):
                raise ValueError(f'{name} missing rounds {sorted(set(range(1, 19)) - actual)}')
    return counts


def read_manifest(root):
    manifest = json.loads((Path(root) / 'manifest.json').read_text())
    core = {key: value for key, value in manifest.items() if key != 'split_digest'}
    if manifest['config']['schema'] != SCHEMA or manifest['split_digest'] != digest(core):
        raise ValueError('invalid joint split manifest')
    return manifest


def read_member(root, manifest, purpose, role):
    member = f'{purpose}-{role}'
    path = Path(root) / f'{member}.json'
    if file_digest(path) != manifest['files'][member]:
        raise ValueError(f'frozen split member changed: {member}')
    return json.loads(path.read_text())


def match_panel(state, pool, purpose, *, limit=80):
    role = 'test' if state['split'] == 'master' else state['split']
    rows = [row for row in pool if row['split'] == role and row['purpose'] == purpose
            and row['game_version'] == state['game_version'] and row['round'] == state['round']
            and row['group'] != state['group']]
    if not rows:
        raise ValueError(f'empty {purpose} panel for {state["name"]}')

    def distance(row):
        rating = abs(row['rating'] - state['rating'])
        a, b = row.get('prior_wins'), state.get('prior_wins')
        wins = abs(a - b) if a is not None and b is not None else 0
        return (rating > 75 or wins > 2, rating + 20 * wins,
                abs((date.fromisoformat(row['date']) - date.fromisoformat(state['date'] or row['date'])).days),
                row['name'])

    nearest = sorted(rows, key=distance)
    unique = {}
    for row in nearest:
        unique.setdefault(row['group'], row)
    closest = list(unique.values())[:limit]
    return closest, {
        'available_groups': len(unique), 'selected_groups': len(closest),
        'relaxed_rank_or_wins': sum(distance(row)[0] for row in closest),
    }
