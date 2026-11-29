"""Train an optional prior over attempted whole-board edits."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from .provenance import atomic_json, digest, fingerprints

KIND = 'round10-edit-prior-v1'
TYPES = ('move', 'swap', 'cluster', 'bag', 'storage', 'cluster_link')
BINS = 128


def paired_preference(parent, child):
    """Exact two-sided sign test on discordant common fights."""
    if len(parent) != 64 or len(child) != 64:
        return 0
    better = sum(a < b for a, b in zip(parent, child))
    worse = sum(a > b for a, b in zip(parent, child))
    different = better+worse
    if not different:
        return 0
    tail = sum(math.comb(different, i) for i in range(min(better, worse)+1))
    return (1 if better > worse else -1) if 2*tail/(2**different) <= .05 else 0


def action_features(entries, action, db):
    import numpy as np
    row = np.zeros(len(TYPES)+6+2*BINS)
    row[TYPES.index(action['kind'])] = 1
    released = action['released']
    locked = action.get('locked', [])
    offset = len(TYPES)
    row[offset:offset+6] = (
        len(released)/6, len(locked)/3, bool(action.get('reserved_empty')),
        sum(float(db[entries[i]['id']].get('stamina') or 0) for i in released)/15,
        sum(bool(db[entries[i]['id']].get('cd')) for i in released)/6,
        sum(bool(entries[i].get('gems')) for i in released)/6)
    for j, instances in enumerate((released, locked)):
        for i in instances:
            bucket = int(digest(entries[i]['id'])[:8], 16) % BINS
            row[offset+6+j*BINS+bucket] += 1/max(1, len(instances))
    return row


def fit_prior(report, output):
    import numpy as np
    from engine.data import load_items
    from .round10_search import VERSION
    config = report['config']
    if config['role'] != 'train' or config['phase'] != 'teacher':
        raise ValueError('only Round 10 training trajectories may train an edit prior')
    if config['fingerprints'] != fingerprints():
        raise ValueError('teacher fingerprint mismatch')
    db = load_items()
    arm = config['arm']
    x, y, weight, groups = [], [], [], set()
    for row in report['rows']:
        if row['split'] != 'train' or row['group'] in groups:
            raise ValueError('teacher group or split mismatch')
        groups.add(row['group'])
        entry = row['arms'][arm]
        labels = entry['action_labels']
        reliable = [label for label in labels if label['preference']]
        for label in reliable:
            if label['preference'] != paired_preference(label['parent_outcomes'], label['child_outcomes']):
                raise ValueError('action preference cannot be reproduced')
            x.append(action_features(entry['search']['inventory'], label['action'], db))
            y.append(label['preference'] == 1)
            weight.append(1/len(reliable))
    if set(y) != {False, True}:
        return False
    matrix, targets, weights = np.array(x), np.array(y), np.array(weight)
    weights /= weights.sum()
    beta = np.zeros(matrix.shape[1])
    bias = 0.
    for _ in range(400):
        prediction = 1/(1+np.exp(-np.clip(matrix@beta+bias, -30, 30)))
        residual = (prediction-targets)*weights
        beta -= .5*(matrix.T@residual+.02*beta)
        bias -= .5*residual.sum()
    atomic_json(output, {'kind': KIND, 'search_version': VERSION,
                         'split_digest': config['split_digest'], 'fingerprints': fingerprints(),
                         'teacher_digest': digest(report), 'samples': len(y),
                         'positive': sum(y), 'weights': beta.tolist(), 'bias': bias})
    return True


def load_prior(path, split, db):
    import numpy as np
    from .round10_search import VERSION
    model = json.loads(Path(path).read_text())
    if (model['kind'], model['search_version'], model['split_digest'], model['fingerprints']) != (
            KIND, VERSION, split, fingerprints()):
        raise ValueError('edit prior source or split mismatch')
    weights = np.array(model['weights'], dtype=float)
    if weights.shape != (len(TYPES)+6+2*BINS,) or not np.all(np.isfinite(weights)):
        raise ValueError('invalid edit prior weights')
    return lambda entries, action: float(action_features(entries, action, db)@weights + model['bias'])


def online_benchmark(root, output, checkpoint, arm):
    import numpy as np
    from engine.data import load_items
    from .board import validate_layout
    from .provenance import inventory
    requests = output.parent/'round7/online-latency.requests'
    destination = output/'online'
    destination.mkdir(exist_ok=True)
    times = []
    db = load_items()
    for source in sorted(requests.glob('*.input.json')):
        target = destination/source.name.replace('.input.json', '.result.json')
        begin = time.monotonic()
        subprocess.run([sys.executable, '-m', 'backpack_ai', 'solve', '--input', str(source),
                        '--output', str(target), '--checkpoint', str(checkpoint),
                        '--opponents', str(requests/'online-opponents.json'),
                        '--search', f'round10-{arm}', '--time-budget', '28',
                        '--combat-workers', '4', '--seed', '751'], cwd=root, check=True)
        elapsed = time.monotonic()-begin
        result, request = (json.loads(p.read_text()) for p in (target, source))
        if (not validate_layout(result['layout'], db).valid or
                inventory(result['layout']+result['storage']) != inventory(request['items'])):
            raise AssertionError(f'online output failed audit: {source.name}')
        times.append({'request': source.name, 'seconds': elapsed, 'legal': True})
    if not times:
        raise ValueError('missing online benchmark requests')
    durations = [row['seconds'] for row in times]
    report = {'requests': times, 'p50_seconds': float(np.percentile(durations, 50)),
              'p95_seconds': float(np.percentile(durations, 95)), 'arm': arm,
              'checkpoint_sha': hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    atomic_json(output/'online.json', report)
    return report
