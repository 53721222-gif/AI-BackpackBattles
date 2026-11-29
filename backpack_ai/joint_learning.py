"""Gated combat supervision for shortlist scoring and neighborhood choice."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import json
import math
import multiprocessing
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .board import is_bag
from .budget import joint_battle, schedule
from .joint_benchmark import code_signature, evidence, seeded
from .joint_data import file_digest, match_panel, read_manifest, read_member
from .joint_search import FAMILIES, SearchSession, charge_cells
from .lns import Geometry
from .provenance import atomic_json, digest, layout_key, unpositioned
from .snapshots import CLASS_NAMES


KIND = 'joint-combat-ranker-v1'
LABEL_LIMIT = 16
NODE_FEATURES = 19
EDGE_FEATURES = 10
CONTEXT_FEATURES = 16


def train_clean_baseline(data, output, epochs, examples):
    from .joint_policy import train_joint
    from engine.data import load_items

    root, checkpoint = Path(data), Path(output)
    manifest = read_manifest(root)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    cache = checkpoint.with_suffix('.jsonl')
    item_index = {name: i + 1 for i, name in enumerate(sorted(load_items()))}
    metadata = {'experiment': str(root.resolve()), 'split_digest': manifest['split_digest'],
                'kind': 'repair-corpus-joint-clean', 'item_to_idx': item_index}
    meta_path = Path(str(cache) + '.meta.json')
    if not meta_path.exists():
        tmp = cache.with_suffix('.tmp')
        with tmp.open('w') as stream:
            for role, split in (('train', 'train'), ('development', 'validation')):
                for state in read_member(root, manifest, 'references', role):
                    row = {
                        'run': state['run'], 'split': split, 'split_digest': manifest['split_digest'],
                        'round': state['round'], 'rating': state['rating'], 'source': 'human',
                        'class': CLASS_NAMES.index(state['character']) + 1,
                        'entries': [unpositioned(item) for item in state['items']],
                        'targets': [[*item['at'], item['r'] // 90] for item in state['items']],
                        'context': {key: state[key] for key in ('character', 'health_override',
                                                               'snapshot_stamina', 'base_max_stamina')},
                    }
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        tmp.replace(cache)
        atomic_json(meta_path, metadata)
    elif json.loads(meta_path.read_text()) != metadata:
        raise ValueError('baseline cache does not match the clean split')
    done = 0
    if checkpoint.exists():
        done = int(torch.load(checkpoint, map_location='cpu', weights_only=False)['epoch'])
    if done >= epochs:
        return {'checkpoint': str(checkpoint), 'epochs': done, 'resumed': True}
    history = train_joint(cache, checkpoint, epochs=epochs - done, examples_per_epoch=examples,
                          seed=701, ranked=False, teacher_fraction=0., resume=bool(done))
    return {'checkpoint': str(checkpoint), 'epochs': history[-1]['epoch'], 'history': history}


def select_labels(session, selected, seed, *, extra=()):
    rng = random.Random(seed)
    archive = dict(session.candidates)
    for layout in (session.first, *extra):
        if layout is not None:
            archive.setdefault(layout_key(layout), layout)
    keep = {layout_key(selected): selected}
    if session.first is not None:
        keep.setdefault(layout_key(session.first), session.first)

    def add(board):
        if board is not None and len(keep) < LABEL_LIMIT:
            keep.setdefault(layout_key(board), board)

    ranked = sorted(archive.values(), key=session.geo.score, reverse=True)
    for family in FAMILIES:
        add(next((board for board in ranked if board.get('proposal_family') == family), None))
    for board in extra:
        add(board)
    for board in ranked[:2]:
        add(board)
    for board in reversed(ranked[-2:]):
        add(board)
    for board in rng.sample(ranked, min(3, len(ranked))):
        add(board)
    # Preserve parents when there is room so the operator head can learn from
    # a repair's own counterfactual instead of a different starting board.
    for board in tuple(keep.values()):
        add(archive.get(board.get('search_parent')))
    for board in ranked:
        add(board)
        if len(keep) == LABEL_LIMIT:
            break
    return list(keep.values())


def _collect_one(job):
    from engine.data import load_characters, load_items
    from simulator.gd_core_engine import runtime_data

    state, panels, config, folder = job
    db, chars, runtime = load_items(), load_characters(), runtime_data()
    folder = Path(folder)
    out = folder / 'labels.json'
    if out.exists():
        saved = json.loads(out.read_text())
        if saved['signature'] != config['signature']:
            raise ValueError('teacher label resume mismatch')
        return {'state': state['name'], 'candidates': len(saved['labels'])}
    search, _ = match_panel(state, panels['search'], 'search')
    labeling, _ = match_panel(state, panels['labels'], 'labels')
    rng_seed = seeded(config['seed'], state['name'], 'teacher')
    plan = schedule(labeling, 128, seeded(config['seed'], state['name'], 'labels'))
    pending = folder / 'selected.json'
    if pending.exists():
        saved = json.loads(pending.read_text())
        if saved['signature'] != config['signature']:
            raise ValueError('teacher search resume mismatch')
        layouts = saved['layouts']
    else:
        initial = None
        if config['student']:
            rank, propose = load_ranker(config['student'], db, search, state)
            student = SearchSession(state, db, chars, runtime, search, seed=rng_seed,
                                    mode='joint-online', ranker=rank, proposal=propose)
            initial = student.advance(30)
        session = SearchSession(state, db, chars, runtime, search, seed=rng_seed,
                                mode=config['teacher'], initial=initial,
                                checkpoint=config['clean_policy'])
        selected = session.advance(config['budget'])
        layouts = select_labels(session, selected, rng_seed, extra=(initial,))
        atomic_json(pending, {'signature': config['signature'], 'layouts': layouts,
                              'work': session.search_stats(config['budget'])})
    rows = []
    for index, layout in enumerate(layouts):
        labeled = evidence(layout, plan, db, chars, save=folder / f'fight-{index}.json',
                           battle_fn=partial(joint_battle, item_diagnostics=True))
        if not labeled['complete']:
            raise RuntimeError(f'incomplete training pair on {state["name"]}')
        rows.append({'layout': layout, 'outcomes': labeled['outcomes'],
                     'layout_digest': labeled['layout_digest'], 'schedule_digest': labeled['schedule_digest']})
    atomic_json(out, {'signature': config['signature'], 'group': state['group'], 'name': state['name'],
                      'opponents': [summary(opponent, db) for opponent, _ in plan], 'labels': rows})
    return {'state': state['name'], 'candidates': len(rows)}


def expanded_inventories(data, manifest, proof):
    """Draw additional rounds only from the already isolated training runs."""
    from backpack_ai.cli import _maps
    from engine.data import load_items
    from simulator.gd_core_engine import runtime_data
    from .corpus import iter_rows
    from .joint_data import _stratified, cold, state_from
    from .snapshots import run_key

    promotion = json.loads(Path(proof).read_text())
    if (promotion.get('split_digest') != manifest['split_digest']
            or promotion.get('phase') != 'ranker-ablation' or not promotion.get('eligible_to_expand')):
        raise ValueError('expansion needs an independently successful learner ablation')
    source_dirs = {Path(name).parent for name in manifest['config']['sources']
                   if Path(name).suffix in ('.bin', '.gz')}
    if len(source_dirs) != 1:
        raise ValueError('cannot identify the frozen dated shards')
    for name, checksum in manifest['config']['sources'].items():
        if Path(name).parent in source_dirs and file_digest(name) != checksum:
            raise ValueError('dated source changed since the split was frozen')
    db, runtime, index = load_items(), runtime_data(), _maps()
    base = read_member(data, manifest, 'inventories', 'train')
    groups = {state['run']: state for state in base}
    seen = {state['name'] for state in base}
    candidates = []
    for row in iter_rows(next(iter(source_dirs))):
        run = run_key(row)
        if run not in groups:
            continue
        owner = groups[run]
        for round_no in range(1, len(row['rounds']) + 1):
            if f'{run}:r{round_no}' in seen:
                continue
            try:
                new = state_from(row, round_no, index, db, runtime,
                                 role='train', group=owner['group'], date=owner['date'])
            except (ValueError, KeyError, TypeError, IndexError):
                continue
            candidates.append(new)
    extra = []
    while len(extra) < 10000 - len(base):
        available = len({row['group'] for row in candidates})
        if not available:
            raise ValueError('insufficient supported rounds for expansion')
        count = min(available, 10000 - len(base) - len(extra))
        chosen = _stratified(candidates, count, 1447 + len(extra))
        extra.extend(chosen)
        excluded = {row['name'] for row in chosen}
        candidates = [row for row in candidates if row['name'] not in excluded]
    return base + [cold(row) for row in extra]


def collect_labels(data, benchmark, output, *, workers=4, limit=None, student=None,
                   expansion_proof=None):
    data, benchmark, output = Path(data), Path(benchmark), Path(output)
    manifest = read_manifest(data)
    bench_config = json.loads((benchmark / 'config.json').read_text())
    cut = json.loads((benchmark / 'cut-1800.json').read_text())
    if (not cut.get('eligible_to_expand') or bench_config['split_digest'] != manifest['split_digest']
            or cut['signature'] != bench_config['signature'] or bench_config.get('oracle_gate') != 'passed'):
        raise ValueError('teacher scaling needs the full passing development curve and original-scene gate')
    clean_policy = bench_config['clean_policy']
    if not clean_policy or file_digest(clean_policy) != bench_config['clean_policy_digest']:
        raise ValueError('the original clean teacher checkpoint is required')
    teacher = cut['teacher_gate']['teacher']
    student_digest = file_digest(student) if student else None
    config = {'split_digest': manifest['split_digest'], 'benchmark': cut['signature'], 'teacher': teacher,
              'budget': 1800, 'student': str(Path(student).resolve()) if student else None,
              'student_digest': student_digest, 'code': code_signature(True), 'limit': limit,
              'clean_policy': clean_policy, 'clean_policy_digest': bench_config['clean_policy_digest'],
              'expansion': file_digest(expansion_proof) if expansion_proof else None, 'seed': 1439}
    config['signature'] = digest(config)
    path = output / 'config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('teacher output already has a different configuration')
    atomic_json(path, config)
    inventories = (expanded_inventories(data, manifest, expansion_proof) if expansion_proof
                   else read_member(data, manifest, 'inventories', 'train'))[:limit]
    if expansion_proof:
        atomic_json(output / 'training-names.json', {
            row['name']: row['group'] for row in inventories
        })
    panels = {role: read_member(data, manifest, role, 'train') for role in ('search', 'labels')}
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as executor:
        jobs = [executor.submit(_collect_one, (
            state, panels, config, str(output / 'states' / digest(state['name'])[:20]),
        )) for state in inventories]
        for job in as_completed(jobs):
            results.append(job.result())
            if len(results) % 8 == 0 or len(results) == len(jobs):
                print(json.dumps({'phase': 'labels', 'complete': len(results), 'total': len(jobs)}), flush=True)
    report = {'signature': config['signature'], 'states': len(results),
              'labeled_candidates': sum(row['candidates'] for row in results)}
    atomic_json(output / 'report.json', report)
    return report


def summary(layout, db):
    flags = [float(layout.get('character') == name) for name in CLASS_NAMES]
    items = [db[row['id']] for row in layout['items']]
    stats = [layout['round'] / 18, float(layout.get('health_override') or 25) / 300,
             float(layout.get('snapshot_stamina') or 5) / 12, len(items) / 64]
    for tag in ('weapon', 'food', 'pet', 'potion', 'bag'):
        stats.append(sum(tag in item.get('types', []) for item in items) / 24)
    return flags + stats


def graph(layout, geo, item_index):
    active = layout['items']
    entries = active + layout.get('storage', [])
    positions = [geo.position(entry) for entry in active]
    masks = [pos.mask for pos in positions]
    bags = [is_bag(geo.db, entry['id']) for entry in entries]
    support = filled = 0
    for mask, bag in zip(masks, bags):
        if bag:
            support |= mask
        else:
            filled |= mask
    vacant = support & ~filled
    ids = np.array([item_index[entry['id']] for entry in entries], dtype=np.int64)
    gems = np.zeros((len(entries), 8), dtype=np.int64)
    nodes = np.zeros((len(entries), NODE_FEATURES), dtype=np.float32)
    edges = np.zeros((len(entries), len(entries), EDGE_FEATURES), dtype=np.float32)
    for i, entry in enumerate(entries):
        name = entry['id']
        item = geo.db[name]
        equipped = i < len(active)
        nodes[i, :7] = (equipped, bags[i], geo.importance(entry) / 15, float(item.get('cd') or 0) / 10,
                         float(item.get('stamina_cost') or 0) / 6, float(entry.get('crafted', False)),
                         float(item.get('accuracy') or 0) / 100)
        for slot, gem in enumerate(entry.get('gems') or []):
            if gem is not None:
                gems[i, slot] = item_index[gem['id'] if isinstance(gem, dict) else gem]
        for slot, effect in enumerate(entry.get('effects') or []):
            nodes[i, 15 + 2 * slot:17 + 2 * slot] = ((effect['triggerType'] + 1) / 4, effect['stackType'] / 110)
        if not equipped:
            continue
        pos = positions[i]
        nodes[i, 7:11] = ((pos.mask & 0x7FFFFFFFFFFFFFFF).bit_count() / 10, pos.row / 6,
                          pos.col / 8, pos.rotation / 270)
        nodes[i, 11:15] = [(star & vacant).bit_count() / 8 for star in pos.stars]
        charge = tuple(charge_cells(geo, name, pos)) if pos else ()
        for j, target in enumerate(active):
            if i == j:
                continue
            mask = masks[j]
            for color, star in enumerate(pos.stars):
                if star & mask:
                    accepts = geo.valid_target(name, target['id'], color, target_entry=target)
                    edges[i, j, color] = 1 if accepts is True else .25 if accepts is None else 0
            if bags[i] and pos.mask & mask and geo.valid_target(name, target['id'], bag=True, target_entry=target):
                edges[i, j, 4] = 1
            edges[i, j, 5] = min((dist for cell, dist in charge if mask & (1 << cell)), default=0) / 10
            if edges[i, j, :6].any():
                target_position = positions[j]
                edges[i, j, 6:] = ((target_position.row - pos.row) / 6, (target_position.col - pos.col) / 8,
                                   1 / max(.5, float(geo.db[target['id']].get('cd') or 6)), 1)
    return ids, gems, nodes, edges, np.array(summary(layout, geo.db), dtype=np.float32)


def graph_batch(records, device):
    size = max(len(row[0]) for row in records)
    padded = [np.zeros(shape, dtype=dtype) for shape, dtype in (
        ((len(records), size), np.int64), ((len(records), size, 8), np.int64),
        ((len(records), size, NODE_FEATURES), np.float32),
        ((len(records), size, size, EDGE_FEATURES), np.float32),
        ((len(records), CONTEXT_FEATURES), np.float32),
    )]
    for i, (ids, gems, nodes, edges, context) in enumerate(records):
        n = len(ids)
        padded[0][i, :n], padded[1][i, :n], padded[2][i, :n] = ids, gems, nodes
        padded[3][i, :n, :n], padded[4][i] = edges, context
    return tuple(torch.from_numpy(array).to(device) for array in padded)


class JointRanker(nn.Module):
    def __init__(self, item_count, width=32):
        super().__init__()
        self.items = nn.Embedding(item_count + 1, width, padding_idx=0)
        self.node = nn.Linear(NODE_FEATURES, width)
        self.edge = nn.Linear(EDGE_FEATURES, width)
        self.source = nn.Linear(width, width)
        self.merge = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.LayerNorm(width))
        self.layout = nn.Linear(width + CONTEXT_FEATURES, width)
        self.opponent = nn.Linear(CONTEXT_FEATURES, width)
        self.result = nn.Linear(width, 1)
        self.policy = nn.Linear(width, len(FAMILIES))

    def forward(self, ids, gems, nodes, edges, context, opponents):
        slots = torch.arange(1, 9, device=ids.device).reshape(1, 1, 8, 1)
        node = self.items(ids) + self.node(nodes) + (slots * self.items(gems)).sum(2) / 36
        mask = edges[..., -1:] > 0
        message = torch.tanh(self.edge(edges) + self.source(node).unsqueeze(2)) * mask
        received = message.sum(1) / mask.sum(1).clamp_min(1)
        updated = self.merge(torch.cat((node, received), dim=-1))
        valid = ids.ne(0).unsqueeze(-1)
        board = (updated * valid).sum(1) / valid.sum(1).clamp_min(1)
        latent = self.layout(torch.cat((board, context), dim=-1))
        matchup = torch.tanh(latent.unsqueeze(1) + self.opponent(opponents).unsqueeze(0))
        logits = self.result(matchup).squeeze(-1)
        return logits, self.policy(latent)


def _pair_loss(logits, y, labels):
    differences = y[:, None, :] - y[None, :, :]
    gap = differences.mean(-1)
    error = differences.std(-1, unbiased=True) / math.sqrt(y.shape[-1])
    trusted = (gap.abs() > 1.96 * error) & (gap.abs() >= .03)
    trusted = trusted.triu(diagonal=1)
    paired = logits.mean(-1)
    predicted = paired[:, None] - paired[None, :]
    extra = F.binary_cross_entropy_with_logits(predicted[trusted], (gap[trusted] > 0).float()) if trusted.any() else predicted.sum() * 0
    indices = {row['layout_digest']: i for i, row in enumerate(labels)}
    moves = []
    for i, label in enumerate(labels):
        board = label['layout']
        parent = indices.get(board.get('search_parent'))
        family = board.get('proposal_family')
        if parent is not None and family in FAMILIES and abs(gap[i, parent]) > max(.03, 1.96 * error[i, parent]):
            moves.append((parent, FAMILIES.index(family), float(gap[i, parent] > 0)))
    return extra, moves


def train_ranker(data, labels, output, seed, epochs):
    from engine.data import load_items
    from simulator.gd_core_engine import runtime_data
    from .train import device_for

    labels, output = Path(labels), Path(output)
    manifest = read_manifest(data)
    label_config = json.loads((labels / 'config.json').read_text())
    if label_config['split_digest'] != manifest['split_digest']:
        raise ValueError('label split differs from the training split')
    train_names = {row['name']: row['group'] for row in read_member(data, manifest, 'inventories', 'train')}
    if label_config.get('expansion'):
        additional = json.loads((labels / 'training-names.json').read_text())
        training_groups = set(train_names.values())
        if any(group not in training_groups for group in additional.values()):
            raise ValueError('expansion used a foreign run group')
        train_names.update(additional)
    files = sorted(labels.glob('states/*/labels.json'))
    if len(files) < 8:
        raise ValueError('at least eight fully labeled training inventories are required')
    db = load_items()
    geo = Geometry(db, runtime_data())
    item_index = {name: i + 1 for i, name in enumerate(sorted(db))}
    training, validation = [], []
    for path in files:
        row = json.loads(path.read_text())
        if row['signature'] != label_config['signature'] or train_names.get(row['name']) != row['group']:
            raise ValueError('foreign teacher evidence')
        if (len(row['opponents']) != 128 or len({item['schedule_digest'] for item in row['labels']}) != 1
                or any(len(item['outcomes']) != 128 for item in row['labels'])):
            raise ValueError('unpaired or incomplete training evidence')
        chosen = validation if seeded(row['group'], 'calibration') % 6 == 0 else training
        chosen.append(path)
    if not training or not validation:
        raise ValueError('empty ranker training or calibration split')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    device = device_for('auto')
    model = JointRanker(len(item_index)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008)
    config = {'split_digest': manifest['split_digest'], 'label_signature': label_config['signature'],
              'label_files': digest({str(path): file_digest(path) for path in files}),
              'feature_source': file_digest(__file__), 'seed': seed}
    history = []
    best = -math.inf
    best_model = None
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        checkpoint = torch.load(output, map_location=device, weights_only=False)
        if checkpoint['config'] != config:
            raise ValueError('ranker resume signature mismatch')
        optimizer.load_state_dict(checkpoint['optimizer'])
        model.load_state_dict(checkpoint['last_model'])
        best_model, best, history = checkpoint['model'], checkpoint['best'], checkpoint['history']
    for epoch in range(len(history), epochs):
        report = {'epoch': epoch + 1}
        for title, paths in (('train', training), ('validation', validation)):
            updating = title == 'train'
            model.train(updating)
            order = list(paths)
            random.Random(seeded(seed, epoch, title)).shuffle(order)
            regret, coverage, losses = [], [], []
            with torch.set_grad_enabled(updating):
                for path in order:
                    row = json.loads(path.read_text())
                    selected = row['labels']
                    graph_inputs = graph_batch([graph(item['layout'], geo, item_index) for item in selected], device)
                    y = torch.tensor([item['outcomes'] for item in selected], dtype=torch.float32, device=device)
                    opponents = torch.tensor(row['opponents'], dtype=torch.float32, device=device)
                    logits, policy = model(*graph_inputs, opponents)
                    pair, moves = _pair_loss(logits, y, selected)
                    loss = F.binary_cross_entropy_with_logits(logits, y) + .35 * pair
                    if moves:
                        parent, family, target = zip(*moves)
                        loss = loss + .15 * F.binary_cross_entropy_with_logits(
                            policy[list(parent), list(family)], torch.tensor(target, device=device))
                    if updating:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        optimizer.step()
                    means = y.mean(-1)
                    order = logits.detach().mean(-1).argsort(descending=True)
                    regret.append(float(means.max() - means[order[0]]))
                    coverage.append(float(means.max() - means[order[:4]].max() <= .01))
                    losses.append(float(loss.detach()))
            report[title] = {'loss': sum(losses) / len(losses), 'top4_recall': sum(coverage) / len(coverage),
                             'regret': sum(regret) / len(regret)}
        history.append(report)
        quality = -report['validation']['regret']
        if quality > best:
            best, best_model = quality, {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        tmp = output.with_suffix(output.suffix + '.tmp')
        torch.save({'kind': KIND, 'config': config, 'model': best_model, 'last_model': model.state_dict(),
                    'optimizer': optimizer.state_dict(), 'history': history, 'best': best, 'item_index': item_index}, tmp)
        tmp.replace(output)
        print(json.dumps({'phase': 'ranker', **report}), flush=True)
    return {'checkpoint': str(output), 'history': history}


def load_ranker(checkpoint, db, opponents, state):
    from simulator.gd_core_engine import runtime_data

    if not opponents:
        raise ValueError('opponent-aware ranker requires the search panel')
    item_index = {name: i + 1 for i, name in enumerate(sorted(db))}
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if (saved.get('kind') != KIND or saved.get('item_index') != item_index
            or saved.get('config', {}).get('feature_source') != file_digest(__file__)):
        raise ValueError('ranker feature version or item index mismatch')
    torch.set_num_threads(1)
    geo = Geometry(db, runtime_data())
    model = JointRanker(len(item_index))
    model.load_state_dict(saved['model'])
    model.eval()
    matched = [row for row in opponents if row['round'] == state['round'] and row.get('run') != state.get('run')]
    if not matched:
        raise ValueError('no round-matched opponents for ranker')
    opponents = torch.tensor([summary(row, db) for row in matched[:24]], dtype=torch.float32)
    suggestions = {}

    def outputs(boards):
        features = graph_batch([graph(board, geo, item_index) for board in boards], 'cpu')
        with torch.inference_mode():
            wins, moves = model(*features, opponents)
        return wins.sigmoid().mean(-1), moves

    def rank(boards):
        result = []
        for start in range(0, len(boards), 8):
            values, _ = outputs(boards[start:start + 8])
            result.extend(values.tolist())
        return result

    def propose(board):
        key = layout_key(board)
        if key not in suggestions:
            _, moves = outputs([board])
            suggestions[key] = FAMILIES[int(moves[0].argmax())]
        return suggestions[key]

    return rank, propose
