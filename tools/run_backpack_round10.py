"""Run the gated Round 10 comparison and resume completed inventories."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backpack_ai import stage4
from backpack_ai.board import validate_layout
from backpack_ai.budget import confirm
from backpack_ai.inference import solve_lns, validate_request
from backpack_ai.lns import Geometry
from backpack_ai.prefix_teacher import select_states
from backpack_ai.provenance import atomic_json, digest, fingerprints, layout_key, unpositioned
from backpack_ai.repair_policy import PolicyAdapter
from backpack_ai.round10_search import ARMS, initial_candidates, search_boards, solve
from backpack_ai.semantics import check_snapshot

EXPERIMENT = ROOT / 'output/backpack_ai/round5/experiment'
OUT = ROOT / 'output/backpack_ai/round10'
CHECKPOINT = ROOT / 'output/backpack_ai/round7/layout-policy-round7-best.pt'
CHECKPOINT_SHA = '5ee93025d39b1b228911b071576abb75b6ddb26a281556191b65d3c5b5ab0978'
GATE = ROOT / 'output/backpack_ai/round7/scorer-gate.json'
SEED = 647


def init_worker(opponents):
    stage4.initialize()
    global POOLS
    POOLS = opponents


def _audit(layout, state, geo):
    check_snapshot(layout, state, geo.db, geo.required)
    check = validate_layout(layout['items'], geo.db)
    if not check.valid:
        raise AssertionError(check.errors)


def _score(layout, pool, seed, count=128):
    result = confirm(layout, pool, stage4.DB, stage4.CHARS, seed=seed, fights=count)
    if result['fights'] != count:
        raise AssertionError('incomplete independent confirmation')
    return result


def _fixed(state, pool, geo, policy, seed, smoke):
    initial_start = time.monotonic()
    roots, initial = initial_candidates(state, geo, policy, seed, float('inf'))
    initial['seconds'] = time.monotonic()-initial_start
    if initial['repair_calls'] > 96:
        raise AssertionError('initial repair cap')
    rows = {}
    # Counterbalance order across inventories, including repeated cold starts.
    order = list(ARMS)
    random.Random(seed).shuffle(order)
    for arm in order:
        start = time.monotonic()
        winner, report = search_boards(state, geo, stage4.CHARS, pool, roots, arm=arm,
                                     seed=seed, start=start, trace=True)
        elapsed = time.monotonic()-start
        _audit(winner, state, geo)
        if report['expansion_repair_calls'] > 128 or report['combat_calls'] > 208:
            raise AssertionError('expansion or battle cap')
        if smoke:
            repeated, check = search_boards(state, geo, stage4.CHARS, pool, roots, arm=arm,
                                           seed=seed, start=time.monotonic(), trace=True)
            if report != check or layout_key(repeated) != layout_key(winner):
                raise AssertionError('fixed search did not reproduce')
        entry = {'layout': winner, 'search': report, 'seconds': elapsed+initial['seconds'],
                 'score': _score(winner, pool, seed+4000007)}
        if not smoke:
            shortlist = [r['layout'] for r in report['shortlist']]
            samples = [_score(b, pool, seed+5000039, 32) for b in shortlist]
            finalist = max(range(len(samples)), key=lambda i: samples[i]['wins'])
            entry['diagnostic'] = {'scores': samples, 'selected_index': finalist,
                                   'score': _score(shortlist[finalist], pool, seed+4000007)}
        rows[arm] = entry
    return {'initial': initial, 'arms': rows, 'order': order}


def _baseline(state, pool, seed, split):
    return solve_lns(state, stage4.DB, stage4.CHARS, policy_checkpoint=str(CHECKPOINT),
                     opponents=pool, count=16, combat_candidates=8, fights=64, seed=seed,
                     seconds=30, split_digest=split)


def _record_output(result, state, pool, geo, seed):
    layout = {**state, 'items': result['layout'], 'storage': result['storage']}
    _audit(layout, state, geo)
    return {'layout': layout, 'score': _score(layout, pool, seed+4000007),
            'search': result['search'], 'confirmation': result['evaluation']}


def _timed(state, pool, seed, split, geo, arm, teacher, prior):
    arms = ('baseline', arm) if prior is None else ('plain', 'learned')
    if seed % 2:
        arms = arms[::-1]
    result = {}
    for name in arms:
        if name == 'baseline':
            output = _baseline(state, pool, seed, split)
        else:
            output = solve(state, stage4.DB, stage4.CHARS, arm=arm, checkpoint=str(CHECKPOINT),
                           opponents=pool, seed=seed, seconds=120 if teacher else 30,
                           split_digest=split, trace=teacher, teacher=teacher,
                           score_action=prior if name == 'learned' else None)
        result[name] = _record_output(output, state, pool, geo, seed)
    if teacher:
        # Compare observed parent/child edits on a schedule disjoint from both
        # search probes and the teacher-vs-baseline decision.
        from backpack_ai.budget import race
        from backpack_ai.round10_training import paired_preference
        traces = result[arm]['search']['trace']
        ranked = sorted(enumerate(traces), key=lambda row: (
            layout_key(row[1]['child']) != layout_key(result[arm]['layout']),
            -sum(row[1]['probe_outcomes']), row[0]))
        labels = []
        for index, row in ranked[:4]:
            action_seed = seed+8000009+128*index
            _, evidence = race([row['parent'], row['child']], pool, stage4.DB, stage4.CHARS,
                               seed=action_seed, stages=(64,))
            parent, child = [r['outcomes'] for r in evidence['results']]
            labels.append({**row, 'parent_outcomes': parent, 'child_outcomes': child,
                           'schedule_digest': evidence['schedule_digest'],
                           'preference': paired_preference(parent, child)})
        result[arm]['action_labels'] = labels
    return {'arms': result, 'order': arms}


def job(params):
    raw, split, phase, arm, reference, prior_path = params
    db, runtime = stage4.DB, stage4.RUNTIME
    state = {**raw, 'items': [unpositioned(e) for e in validate_request(raw, db, runtime)]}
    pool = [o for o in POOLS[raw['split'], raw['round']] if o['group'] != raw['group']
            and o['run'] != raw['run']]
    seed = SEED + int(digest(raw['name'])[:7], 16)
    geo = Geometry(db, runtime)
    row = {k: raw[k] for k in ('name', 'group', 'run', 'round', 'character', 'split')}
    from backpack_ai.lns import CHARGE_PATHS
    item_ids = {e['id'] for e in state['items']}
    row['charge_inventory'] = bool(item_ids & CHARGE_PATHS.keys())
    row['chess_inventory'] = any('ChessPiece' in db[name].get('behavior', {}).get('extends_chain', [])
                                 for name in item_ids)
    if phase in ('smoke', 'screen'):
        policy = PolicyAdapter(str(CHECKPOINT), db, runtime, state, split_digest=split)
        row.update(_fixed(state, pool, geo, policy, seed, phase == 'smoke'))
        if phase == 'smoke':
            changed = {**raw, 'items': [{**e, 'at': [100+i, -10], 'r': 270}
                                      for i, e in enumerate(raw['items'])]}
            changed_state = {**changed, 'items': [unpositioned(e) for e in validate_request(changed, db, runtime)]}
            changed_policy = PolicyAdapter(str(CHECKPOINT), db, runtime, changed_state, split_digest=split)
            roots, _ = initial_candidates(changed_state, geo, changed_policy, seed, float('inf'))
            if [layout_key(x) for x in roots] != row['arms']['a']['search']['root_keys']:
                raise AssertionError('input coordinates influenced cold start')
    else:
        prior = None
        if prior_path:
            from backpack_ai.round10_training import load_prior
            prior = load_prior(prior_path, split, db)
        row.update(_timed(state, pool, seed, split, geo, arm, phase == 'teacher', prior))
    if reference is not None:
        row['human'] = _score({**state, **reference}, pool, seed+4000007)
    return row


def _paired(rows, first, second, diagnostic=False):
    from backpack_ai.combat_evaluation import bootstrap_mean
    values = {}
    for row in rows:
        def score(arm):
            if arm == 'human':
                return row['human']['win_rate']
            result = row['arms'][arm]
            return result['diagnostic']['score']['win_rate'] if diagnostic else result['score']['win_rate']
        values.setdefault(row['group'], []).append(score(first)-score(second))
    differences = [sum(v)/len(v) for v in values.values()]
    return {'mean': sum(differences)/len(differences),
            'ci95': bootstrap_mean(differences), 'groups': len(differences)}


def summarize(rows, phase, arm, previously_exposed):
    import numpy as np
    arms = list(rows[0]['arms'])
    pairs = [('b', 'a'), ('c', 'a'), ('c', 'b')] if phase in ('smoke', 'screen') else [
        ('learned', 'plain') if phase == 'prior' else (arm, 'baseline')]
    cohorts = {'all': rows, 'R13–18': [r for r in rows if r['round'] >= 13],
               'R1–12': [r for r in rows if r['round'] < 13]}
    cohorts.update({name: [r for r in rows if r['character'] == name]
                    for name in sorted({r['character'] for r in rows})})
    cohorts['charge_inventory'] = [r for r in rows if r['charge_inventory']]
    cohorts['chess_inventory'] = [r for r in rows if r['chess_inventory']]
    if phase == 'validation':
        cohorts['without_previous_teacher_battles'] = [r for r in rows if r['name'] not in previously_exposed]
    out = {}
    for name, subset in cohorts.items():
        if not subset:
            continue
        scores = {}
        for key in arms:
            entries = [r['arms'][key] for r in subset]
            elapsed = [e['seconds'] if 'seconds' in e else e['search']['elapsed_seconds'] for e in entries]
            scores[key] = {
                'win_rate': float(np.mean([e['score']['win_rate'] for e in entries])),
                'p50_seconds': float(np.percentile(elapsed, 50)),
                'p95_seconds': float(np.percentile(elapsed, 95)),
                'completed_stage': {str(n): sum(
                    e['search'].get('completed_stage', (e['search'].get('selection') or {}).get('completed_stage')) == n
                    for e in entries) for n in (0, 6, 14, 16, 30, 64)},
                'mean_search_battle_calls': float(np.mean([
                    e['search'].get('combat_calls', sum((e['search'].get(k) or {}).get('combat_calls', 0)
                                                       for k in ('selection', 'feedback_selection')))
                    for e in entries])),
                'legal_outputs': len(entries), 'failed_outputs': 0,
            }
        if 'human' in subset[0]:
            scores['human'] = {'win_rate': float(np.mean([r['human']['win_rate'] for r in subset]))}
        out[name] = {'n': len(subset), 'scores': scores, 'paired': {
            f'{a}-{b}': _paired(subset, a, b) for a, b in pairs}}
        if phase == 'screen':
            out[name]['shortlist_paired'] = {
                f'{a}-{b}': _paired(subset, a, b, diagnostic=True) for a, b in pairs}
    return out


def _prior_validation_exposure(root):
    # Round 5 warm teacher previously evaluated the first 32 validation inventories.
    manifest = json.loads((root/'manifest.json').read_text())
    old = {s['name'] for s in [s for s in manifest['states'] if s['split'] == 'validation'][:32]}
    # Also audit Round 9 teacher validation for any additional exposure.
    teacher_dir = root.parent.parent/'round9/teacher'
    extra = set()
    for path in teacher_dir.glob('*.json'):
        obj = json.loads(path.read_text())
        if isinstance(obj, dict) and obj.get('split') == 'validation' and 'name' in obj:
            extra.add(obj['name'])
    return old, extra


def evaluate(phase, manifest, opponents, *, workers, arm=None, prior_path=None):
    by_role = {'smoke': 'train', 'screen': 'development', 'development': 'development',
               'validation': 'validation', 'teacher': 'train', 'prior': 'development'}
    role = by_role[phase]
    states = [s for s in manifest['states'] if s['split'] == role]
    if phase in ('smoke', 'teacher'):
        states = select_states(manifest, 8 if phase == 'smoke' else 128)
    if phase == 'screen':
        historic = json.loads((OUT.parent/'round7/development-baseline-28.json').read_text())
        by_name = {s['name']: s for s in states}
        states = [by_name[r['name']] for r in historic['rows']]
    if len({s['run'] for s in states}) != len(states):
        raise ValueError('experiment requires one inventory per run')
    refs = {}
    if role != 'train':
        reference_data = json.loads((EXPERIMENT/f'references-{role}.json').read_text())
        if reference_data['split_digest'] != manifest['split_digest']:
            raise ValueError('reference split mismatch')
        refs = reference_data['references']
        if any(s['name'] not in refs for s in states):
            raise ValueError('missing human reference for an evaluation inventory')
    pools = {}
    for opponent in opponents:
        if opponent['split'] == role:
            pools.setdefault((role, opponent['round']), []).append(opponent)
    config = {'phase': phase, 'role': role, 'seed': SEED, 'arm': arm, 'workers': workers,
              'checkpoint_sha': CHECKPOINT_SHA, 'fingerprints': fingerprints(),
              'runner_sha': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'split_digest': manifest['split_digest'], 'opponents': digest(list(pools.values())),
              'states': [s['name'] for s in states],
              'prior_sha': hashlib.sha256(Path(prior_path).read_bytes()).hexdigest() if prior_path else None}
    directory = OUT/f'{phase}.states'
    signature = directory/'signature.json'
    if signature.exists() and json.loads(signature.read_text()) != config:
        raise ValueError(f'{phase} resume source/config mismatch')
    atomic_json(signature, config)
    tasks = [(i, (s, manifest['split_digest'], phase, arm, refs.get(s['name']), prior_path))
             for i, s in enumerate(states) if not (directory/f'{i:04}.json').exists()]
    if tasks:
        from concurrent.futures import as_completed
        with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn'),
                                 initializer=init_worker, initargs=(pools,)) as executor:
            futures = {executor.submit(job, task): i for i, task in tasks}
            for future in as_completed(futures):
                i = futures[future]
                atomic_json(directory/f'{i:04}.json', future.result())
                print(f'{phase}: {len(list(directory.glob("[0-9]*.json")))}/{len(states)}', flush=True)
    rows = [json.loads((directory/f'{i:04}.json').read_text()) for i in range(len(states))]
    old, extra = _prior_validation_exposure(EXPERIMENT) if phase == 'validation' else (set(), set())
    summary = summarize(rows, phase, arm, old | extra)
    if phase == 'validation':
        summary['exposure'] = {'old_teacher': sorted(old), 'round9_teacher': sorted(extra)}
        if extra-old:
            summary['without_old_teacher_only'] = summarize(
                [r for r in rows if r['name'] not in old], 'development', arm, set())['all']
    report = {'config': config, 'summary': summary, 'rows': rows}
    atomic_json(OUT/f'{phase}.json', report)
    print(json.dumps(summary['all'], ensure_ascii=False), flush=True)
    return report


def passes(row, threshold):
    return row['mean'] >= threshold and row['ci95'][0] > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    if args.workers != 4:
        parser.error('Round 10 comparison is locked to four inventory workers')
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != CHECKPOINT_SHA:
        raise ValueError('Round 6 checkpoint changed')
    if any(os.environ.get(key, default) != default for key, default in (
        ('BACKPACK_AI_CHARGE_OP', '0'), ('BACKPACK_AI_CHARGE_GEOM', '0'),
        ('BACKPACK_AI_ORDER_PRIOR', 'importance'))):
        raise ValueError('disable experimental Round 9 overrides')
    stage4.require_gate(GATE)
    manifest, opponents = stage4.sources(EXPERIMENT)
    evaluate('smoke', manifest, opponents, workers=args.workers)
    if args.smoke_only:
        return
    screen = evaluate('screen', manifest, opponents, workers=args.workers)
    pairs = screen['summary']['all']['paired']
    arm = 'c' if min(pairs['c-a']['mean'], pairs['c-b']['mean']) >= .01 else (
        'b' if pairs['b-a']['mean'] >= .01 else None)
    decision = {'screen': pairs, 'selected_arm': arm, 'formal_test_used': False,
                'status': 'screen_failed'}
    atomic_json(OUT/'decision.json', decision)
    if not arm:
        return
    dev = evaluate('development', manifest, opponents, workers=args.workers, arm=arm)
    decision.update(development=dev['summary']['all']['paired'][f'{arm}-baseline'],
                    status='development_failed')
    atomic_json(OUT/'decision.json', decision)
    if not passes(decision['development'], .01):
        return
    validation = evaluate('validation', manifest, opponents, workers=args.workers, arm=arm)
    decision.update(validation=validation['summary']['all']['paired'][f'{arm}-baseline'],
                    status='validation_failed')
    atomic_json(OUT/'decision.json', decision)
    if not passes(decision['validation'], 0):
        return
    from backpack_ai.round10_training import fit_prior, online_benchmark
    decision['online_latency'] = online_benchmark(ROOT, OUT, CHECKPOINT, arm)
    teacher = evaluate('teacher', manifest, opponents, workers=args.workers, arm=arm)
    decision.update(teacher=teacher['summary']['all']['paired'][f'{arm}-baseline'],
                    status='teacher_failed')
    atomic_json(OUT/'decision.json', decision)
    if not passes(decision['teacher'], .02):
        return
    prior_path = OUT/'action-prior.json'
    if not fit_prior(teacher, prior_path):
        decision['status'] = 'insufficient_action_labels'
    else:
        prior = evaluate('prior', manifest, opponents, workers=args.workers, arm=arm,
                         prior_path=str(prior_path))
        decision.update(prior=prior['summary']['all']['paired']['learned-plain'], status='prior_evaluated')
    atomic_json(OUT/'decision.json', decision)


if __name__ == '__main__':
    main()
