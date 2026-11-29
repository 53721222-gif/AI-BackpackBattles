"""Audit completed cold-start replays before training (no combat required)."""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backpack_ai.board import validate_layout
from backpack_ai.combat_training import atomic_json
from engine.data import load_items

POSITION_FIELDS = {'at', 'r', 'rotation', 'row', 'col', '_input_index'}


def inventory(entries):
    return collections.Counter(json.dumps(
        {k:v for k,v in e.items() if k not in POSITION_FIELDS},
        sort_keys=True, separators=(',', ':')) for e in entries)


def audit(root, exclude=()):
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text())
    config = manifest['config']
    db = load_items()
    errors = []
    methods = collections.Counter()
    splits = collections.Counter()
    runs = [s['run'] for s in manifest['states']]
    if not config.get('cold_start'):
        errors.append('manifest is not cold-start')
    if len(runs) != len(set(runs)):
        errors.append('duplicate state run')
    overlap = {}
    for previous in exclude:
        old = json.loads((Path(previous)/'manifest.json').read_text())
        overlap[str(previous)] = len(set(runs) & {s['run'] for s in old['states']})
        if overlap[str(previous)]:
            errors.append(f'run overlap: {previous}')
    checked = 0
    for i, state in enumerate(manifest['states']):
        split = state['stage_split']
        splits[split] += 1
        if any(POSITION_FIELDS & set(e) for e in state['items']):
            errors.append(f'{i}: inventory contains position/rotation')
        if bool(state.get('human_reference')) != (split == 'test'):
            errors.append(f'{i}: reference isolation')
        path = root/f'state-{i:05d}.json'
        if not path.exists():
            errors.append(f'{i}: missing result'); continue
        row = json.loads(path.read_text())
        if row['split'] != split or row['run'] != state['run']:
            errors.append(f'{i}: result state mismatch')
        if row.get('human_reference') != state.get('human_reference'):
            errors.append(f'{i}: result reference mismatch')
        if not row['results']:
            errors.append(f'{i}: no candidates')
        for result in row['results']:
            layout = result['layout']
            checked += 1
            methods[layout['method']] += 1
            if layout['method'] not in ('cold_random', 'cold_policy', 'cold_heuristic'):
                errors.append(f'{i}: non-cold candidate')
            if layout.get('human_reference'):
                errors.append(f'{i}: human reference in candidate')
            if not validate_layout(layout['items'], db).valid:
                errors.append(f'{i}: illegal candidate')
            if inventory(layout['items'] + layout.get('storage', [])) != inventory(state['items']):
                errors.append(f'{i}: inventory changed')
    for split in ('train', 'validation', 'test'):
        if splits[split] != config[f'{split}_states']:
            errors.append(f'{split}: count mismatch')
    return {'passed':not errors, 'replay':str(root), 'states':len(runs),
            'candidates':checked, 'splits':dict(splits), 'methods':dict(methods),
            'overlap':overlap, 'errors':errors}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', required=True)
    parser.add_argument('--exclude-replay', default='')
    parser.add_argument('--output')
    args = parser.parse_args()
    report = audit(args.replay, filter(None, args.exclude_replay.split(',')))
    if args.output:
        atomic_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False))
    sys.exit(0 if report['passed'] else 1)
