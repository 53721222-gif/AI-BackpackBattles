"""Lossless, versioned official-corpus to simulator snapshot conversion."""
from __future__ import annotations

from .board import validate_layout

SCHEMA = 2
CLASS_NAMES = ['Ranger', 'Reaper', 'Berserker', 'Pyromancer', 'Mage', 'Adventurer', 'Engineer']


def run_key(row):
    return str(row.get('corpus_key') or
               f"{row.get('_source_shard', 'jsonl')}:{row.get('_source_index', row.get('run_id', 'unknown'))}")


def decode_entries(raw, index_map, item_db):
    gids = index_map['index_to_name']
    gem_order = index_map['gem_order']
    empty = index_map['empty_socket_id']
    entries = []
    for it in raw:
        extra = set(it) - {'gid', 'x', 'y', 'f', 'g', 'pd'}
        if extra:
            raise ValueError(f'unsupported instance fields: {sorted(extra)}')
        name = gids.get(str(it.get('gid')))
        if name not in item_db:
            raise ValueError(f"unknown gid: {it.get('gid')}")
        gems = []
        for idx in it.get('g') or []:
            if idx == empty:
                gems.append(None)
            elif isinstance(idx, int) and 0 <= idx < len(gem_order) and gem_order[idx] in item_db:
                gems.append(gem_order[idx])
            else:
                raise ValueError(f'invalid gem index: {idx}')
        entry = {'id': name, 'at': [int(it['y']), int(it['x'])],
                 'r': int(it.get('f', 0)) * 90, 'gems': gems}
        # pd is persistent instance data (not a gem orientation). MagicRing encodes
        # each effect as two trigger bits followed by four stack bits, MSB first.
        ring_count = int(item_db[name].get('named_params', {}).get('effects', 0))
        if it.get('pd') is not None:
            if not ring_count or 'Ring' not in name:
                raise ValueError(f'unsupported persistent data: {name}')
            values = [ord(c) - 62 for c in it['pd']]
            if len(values) != ring_count or any(not 0 <= v < 64 for v in values):
                raise ValueError(f'invalid ring data: {name}')
            entry['effects'] = [{'triggerType': v >> 4, 'stackType': (v & 15) + 101} for v in values]
            # Only the ten stack types supported by RingEffect may occur.
            if any((v & 15) >= 10 for v in values):
                raise ValueError(f'invalid ring stack: {name}')
            entry['pd'] = it['pd']
        elif ring_count and 'Ring' in name:
            raise ValueError(f'missing ring data: {name}')
        entries.append(entry)
    check = validate_layout(entries, item_db)
    if not entries or not check.valid:
        raise ValueError('invalid layout: ' + '; '.join(check.errors[:2]))
    return entries


def snapshot(row, round_no, index_map, item_db):
    from .corpus import split_run
    if str(row.get('entry_version')) not in ('1.1.9', '1109'):
        raise ValueError('incompatible version')
    cls = int(row.get('class', -1))
    if not 0 <= cls < len(CLASS_NAMES):
        raise ValueError('invalid class')
    rd = row['rounds'][round_no - 1]
    entries = decode_entries(rd.get('items') or [], index_map, item_db)
    key = run_key(row)
    # Corpus health/stamina are absolute battle-start values. Inventory assembly
    # mutates stamina for sacks; restore the supplied snapshot after assembly.
    return {'schema': SCHEMA, 'version': 2, 'game_version': '1.1.9',
            'run': key, 'split': split_run(key), 'name': f'{key}:r{round_no}',
            'character': CLASS_NAMES[cls], 'round': round_no, 'board': [7, 9],
            'health_override': int(rd['health']), 'base_max_stamina': 5,
            'snapshot_stamina': float(rd['stamina']),
            'class_modifiers': {'stamina': float(rd['stamina'])},
            'items': entries, 'storage': []}
