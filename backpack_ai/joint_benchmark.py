"""Frozen benchmark cuts and independent, resumable paired combat evidence."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.metadata
import json
import multiprocessing
from pathlib import Path
import platform
import random
import time

from .budget import joint_battle, schedule
from .inference import solve_lns
from .joint_data import file_digest, match_panel, read_manifest, read_member
from .joint_search import SearchSession
from .lns import CHARGE_PATHS
from .provenance import atomic_json, digest, fingerprints, layout_key


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ROOT / 'output/backpack_ai/checkpoints/layout-policy-round6-best.pt'
BUDGETS = (60, 300, 1800)


def seeded(*parts):
    return int(digest(parts)[:8], 16)


def boot_delta(rows, *, seed=1427, players=False):
    by_player = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_player[row.get('player', '') if players else ''][row['group']].append(row['delta'])
    groups = {
        player: [sum(values) / len(values) for values in grouped.values()]
        for player, grouped in sorted(by_player.items())
    }
    if not groups:
        return {'mean': None, 'ci95': None, 'runs': 0, 'states': 0}

    def average(samples):
        return sum(sum(values) / len(values) for values in samples) / len(samples)

    rng = random.Random(seed)
    draws = sorted(average([rng.choices(values, k=len(values)) for values in groups.values()])
                   for _ in range(3000))
    return {'mean': average(groups.values()), 'ci95': [draws[75], draws[2924]],
            'runs': sum(map(len, groups.values())), 'states': len(rows)}


def compare(rows, method, control, *, players=False):
    paired = []
    for row in rows:
        a, b = row['methods'].get(method), row['methods'].get(control)
        if a is None or b is None:
            continue
        a, b = a['confirmation'], b['confirmation']
        if not a['complete'] or not b['complete']:
            raise ValueError('incomplete evidence in evaluation report')
        if a['schedule_digest'] != b['schedule_digest'] or len(a['outcomes']) != len(b['outcomes']):
            raise ValueError('unpaired evaluation results')
        paired.append({'group': row['group'], 'player': row.get('player'),
                       'delta': a['win_rate'] - b['win_rate']})
    return boot_delta(paired, players=players)


def gate_teacher(rows, budget):
    options = {}
    for arm in ('joint-deep', 'round6-restarts'):
        name = f'{arm}/{budget}'
        delta = compare(rows, name, 'round6/30')
        gap = compare(rows, 'human', 'round6/30')
        passed = bool(delta['states'] == len(rows) and len(rows) and
                      delta['mean'] >= max(.03, .5 * gap['mean']) and delta['ci95'][0] > 0)
        options[arm] = {'delta': delta, 'human_gap': gap, 'passed': passed}
    eligible = [name for name, result in options.items() if result['passed']]
    teacher = max(eligible, key=lambda name: options[name]['delta']['mean']) if eligible else None
    return {'budget': budget, 'teacher': teacher, 'options': options}


def verdict_human(paired):
    if not paired['ci95']:
        return 'insufficient'
    lower = paired['ci95'][0]
    if lower > 0:
        return 'exceeds'
    if lower > -.02:
        return 'near'
    return 'not_established'


def evidence(layout, plan, db, chars, *, save=None, prior=None, battle_fn=joint_battle):
    """Keep raw outcomes and retry failures with the exact original pair."""
    schedule_digest = digest([(opponent['name'], seed) for opponent, seed in plan])
    key = layout_key(layout)
    if prior is None and save is not None and save.exists():
        prior = json.loads(save.read_text())
    if prior is not None and (prior['schedule_digest'] != schedule_digest or prior['layout_digest'] != key):
        raise ValueError('confirmation resume mismatch')
    results = list(prior['results']) if prior else [None] * len(plan)
    failures = list(prior.get('failures', [])) if prior else []
    if len(results) != len(plan):
        raise ValueError('confirmation resume length mismatch')

    def record():
        outcomes = [row['won'] for row in results if row is not None]
        value = {
            'schedule_digest': schedule_digest, 'layout_digest': key, 'results': results,
            'outcomes': outcomes, 'win_rate': sum(outcomes) / len(outcomes) if outcomes else None,
            'complete': len(outcomes) == len(plan), 'failures': failures,
        }
        if save is not None:
            atomic_json(save, value)
        return value

    for index, (opponent, seed) in enumerate(plan):
        if results[index] is not None:
            continue
        for _ in range(2):
            try:
                won, diag = battle_fn(layout, opponent, db, chars, seed)
            except (RuntimeError, TimeoutError) as exc:
                failures.append({'index': index, 'opponent': opponent['name'], 'seed': seed,
                                 'error': str(exc)})
                continue
            results[index] = {'opponent': opponent['name'], 'seed': seed, 'won': won, 'diagnostics': diag}
            break
        if save is not None and (index % 16 == 15 or results[index] is None):
            record()
    return record()


def _tuples(value):
    return tuple(_tuples(part) for part in value) if isinstance(value, list) else value


def restore_session(session, saved):
    session.incumbent = saved['incumbent']
    session.first = saved['first']
    session.rng.setstate(_tuples(saved['rng']))
    session.elapsed = saved['elapsed']
    session.work.update(saved['work'])
    session.races.extend(saved['races'])
    for layout in saved['archive']:
        session.remember(layout)


def snapshot_session(session):
    return {'incumbent': session.incumbent, 'first': session.first, 'rng': session.rng.getstate(),
            'elapsed': session.elapsed, 'work': dict(session.work), 'races': session.races,
            'archive': list(session.candidates.values())}


def code_signature(include_learning=False):
    names = ['joint_search.py', 'joint_data.py', 'joint_benchmark.py', 'cli.py']
    if include_learning:
        names.append('joint_learning.py')
    return {
        'production': fingerprints(),
        'sources': {name: file_digest(ROOT / 'backpack_ai' / name) for name in names},
        'python': platform.python_version(), 'system': platform.platform(),
        'ortools': importlib.metadata.version('ortools'),
        'native_order': file_digest(ROOT / 'simulator/godot_order.py'),
    }


def _init():
    import torch
    torch.set_num_threads(1)
    from engine.data import load_characters, load_items
    from simulator.gd_core_engine import runtime_data

    global DB, CHARS, RUNTIME
    DB, CHARS, RUNTIME = load_items(), load_characters(), runtime_data()


def _layout(state, result):
    return {**state, 'items': result['layout'], 'storage': result['storage']}


def _job(job):
    state, human, pools, cut, config, directory = job
    root = Path(directory)
    cache_path = root / 'state.json'
    prior = json.loads(cache_path.read_text()) if cache_path.exists() else None
    if prior is not None and prior['signature'] != config['signature']:
        raise ValueError(f'cannot resume changed benchmark: {state["name"]}')
    result = prior or {'signature': config['signature'], 'name': state['name'],
                       'group': state['group'], 'player': state.get('player'),
                       'character': state['character'], 'round': state['round'],
                       'mechanisms': {
                           'charge': any(item['id'] in CHARGE_PATHS for item in state['items']),
                           'chess': any('chesspiece' in DB[item['id']].get('types', [])
                                        or 'ChessPiece' in DB[item['id']].get('behavior', {}).get('extends_chain', [])
                                        for item in state['items']),
                           'dense': len(state['items']) >= 32,
                       }, 'methods': {}}
    search_pool, search_meta = match_panel(state, pools['search'], 'search')
    confirm_pool, confirm_meta = match_panel(state, pools['confirmation'], 'confirmation')
    result['matching'] = {'search': search_meta, 'confirmation': confirm_meta}
    seed = seeded(config['seed'], state['name'], 'search')
    plan = schedule(confirm_pool, config['fights'], seeded(config['seed'], state['name'], 'confirmation'))
    for method in config['methods']:
        key = 'human' if method == 'human' else f'{method}/{cut}'
        if key in result['methods']:
            continue
        if (method in ('human', 'round6', 'round6-clean', 'joint-online', 'joint-rank', 'joint-proposal')
                and cut != config['budgets'][0]):
            continue

        pending = root / (key.replace('/', '-') + '.selected.json')
        if pending.exists():
            frozen = json.loads(pending.read_text())
            if frozen['signature'] != config['signature']:
                raise ValueError(f'frozen selection does not match config: {key}')
            layout, work = frozen['layout'], frozen['work']
        else:
            work = {}
            if method == 'human':
                layout = human
            elif method in ('round6', 'round6-clean'):
                policy = config['clean_policy'] if method == 'round6-clean' else config['historical']
                chosen = solve_lns(state, DB, CHARS, policy_checkpoint=policy,
                                   opponents=search_pool, seconds=cut, seed=seed, fights=64,
                                   ops_budget=64 if config['max_repairs'] is not None else None,
                                   independent_confirmation=False, battle_fn=joint_battle)
                layout = _layout(state, chosen)
                work = {k: chosen['search'][k] for k in ('elapsed_seconds', 'operations', 'legal_candidates')}
            else:
                initial = human if method == 'human-seeded' else None
                mode = 'joint-online' if method in ('joint-rank', 'joint-proposal') else method
                rank = proposal = None
                if method in ('joint-rank', 'joint-proposal'):
                    from .joint_learning import load_ranker
                    rank, proposal = load_ranker(config['ranker'], DB, search_pool, state)
                    if method == 'joint-rank':
                        proposal = None
                session = SearchSession(state, DB, CHARS, RUNTIME, search_pool, seed=seed,
                                        mode=mode, initial=initial, ranker=rank, proposal=proposal,
                                        checkpoint=(config['clean_policy'] or
                                                    (config['historical'] if mode == 'round6-restarts' else None)))
                previous_key = next((f'{method}/{value}' for value in reversed(config['budgets'])
                                     if value < cut and f'{method}/{value}' in result['methods']), None)
                if previous_key:
                    prior_path = root / (previous_key.replace('/', '-') + '.selected.json')
                    restore_session(session, json.loads(prior_path.read_text())['session'])
                layout = session.advance(cut, max_repairs=config['max_repairs'])
                work = session.search_stats(cut)
            frozen = {'signature': config['signature'], 'layout': layout, 'work': work}
            if method not in ('human', 'round6', 'round6-clean'):
                frozen['session'] = snapshot_session(session)
            atomic_json(pending, frozen)
            # The next cut needs only this checkpoint and the retained per-cut results.
            if method not in ('human', 'round6', 'round6-clean') and previous_key:
                previous = json.loads(prior_path.read_text())
                if previous.pop('session', None) is not None:
                    atomic_json(prior_path, previous)

        confirmed = evidence(layout, plan, DB, CHARS,
                             save=root / (key.replace('/', '-') + '.fights.json'))
        if not confirmed['complete']:
            raise RuntimeError(f'incomplete independent confirmation for {key}: {state["name"]}')
        result['methods'][key] = {
            'layout_digest': layout_key(layout), 'work': work,
            'confirmation': {k: confirmed[k] for k in ('schedule_digest', 'outcomes', 'win_rate', 'complete')},
        }
        atomic_json(cache_path, result)
    return result


def benchmark(data, output, *, role='development', methods=None, budgets=None, fights=128,
              workers=4, seed=1423, limit=None, max_repairs=None, clean_policy=None,
              ranker=None, freeze=None, oracle_report=None, historical=HISTORICAL):
    data, output = Path(data), Path(output)
    methods = tuple(methods or ('human', 'round6', 'round6-restarts', 'joint-deep'))
    budgets = tuple(budgets or ((30, *BUDGETS) if role == 'development' else (30,)))
    if tuple(sorted(set(budgets))) != budgets or min(budgets) <= 0:
        raise ValueError('benchmark budgets must strictly increase')
    if max_repairs is not None and (max_repairs < 1 or len(budgets) != 1):
        raise ValueError('fixed-workload runs require one cut and a positive operation quota')
    if 'human-seeded' in methods and role != 'development':
        raise ValueError('reference-seeded diagnosis is restricted to development')
    manifest = read_manifest(data)
    oracle_status = 'not_run'
    oracle_digest = None
    if oracle_report:
        proof = json.loads(Path(oracle_report).read_text())
        recorded = proof.get('fingerprints', {})
        actual = fingerprints()
        current = all(recorded.get(key) == actual[key] for key in ('items', 'rules', 'oracle'))
        native = proof.get('native_order') == file_digest(ROOT / 'simulator/godot_order.py')
        passed = proof.get('passed') and len(proof.get('cases', [])) >= 8
        oracle_status = 'passed' if passed and current and native else 'failed'
        oracle_digest = file_digest(oracle_report)
    formal_freeze = None
    if role in ('test', 'master'):
        if oracle_status != 'passed':
            raise ValueError('formal benchmark requires passing original-scene evidence')
        if freeze is None:
            raise ValueError('formal benchmark needs a frozen solver specification')
        locked = json.loads(Path(freeze).read_text())
        core = {key: value for key, value in locked.items() if key != 'digest'}
        expected = {'split_digest': manifest['split_digest'], 'methods': list(methods), 'budgets': list(budgets),
                    'ranker': file_digest(ranker) if ranker else None,
                    'clean_policy': file_digest(clean_policy) if clean_policy else None,
                    'historical': file_digest(historical), 'oracle': oracle_digest,
                    'code': code_signature(ranker is not None)}
        if (locked.get('digest') != digest(core) or any(core.get(key) != value for key, value in expected.items())
                or limit is not None or max_repairs is not None or fights != 128):
            raise ValueError('formal benchmark configuration differs from the freeze')
        formal_freeze = locked['digest']
    inventories = read_member(data, manifest, 'inventories', role)
    references = {row['name']: row for row in read_member(data, manifest, 'references', role)}
    pool_role = 'test' if role == 'master' else role
    pools = {purpose: read_member(data, manifest, purpose, pool_role)
             for purpose in ('search', 'confirmation')}
    config = {'role': role, 'methods': list(methods), 'budgets': list(budgets), 'seed': seed,
              'fights': fights, 'workers': workers, 'limit': limit, 'max_repairs': max_repairs,
              'oracle_gate': oracle_status, 'oracle_digest': oracle_digest, 'formal_freeze': formal_freeze,
              'split_digest': manifest['split_digest'], 'code': code_signature(ranker is not None),
              'historical': str(Path(historical).resolve()), 'historical_digest': file_digest(historical),
              'clean_policy': str(Path(clean_policy).resolve()) if clean_policy else None,
              'clean_policy_digest': file_digest(clean_policy) if clean_policy else None,
              'ranker': str(Path(ranker).resolve()) if ranker else None,
              'ranker_digest': file_digest(ranker) if ranker else None}
    if 'round6-clean' in methods and not clean_policy:
        raise ValueError('clean Round 6 control needs its checkpoint')
    if clean_policy:
        import torch
        trained = torch.load(clean_policy, map_location='cpu', weights_only=False)
        if (trained.get('split_digest') != manifest['split_digest']
                or trained.get('migration') is not None):
            raise ValueError('clean policy is from a different split or was initialized from historical weights')
    config['signature'] = digest(config)
    path = output / 'config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('benchmark output already has a different configuration')
    atomic_json(path, config)
    rows = {}
    targets = inventories[:limit]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=_init) as executor:
        for cut in budgets:
            jobs = {}
            for state in targets:
                target = output / 'states' / digest(state['name'])[:20]
                jobs[executor.submit(_job, (
                    state, references[state['name']], pools, cut, config, str(target),
                ))] = state['name']
            for number, task in enumerate(as_completed(jobs), 1):
                try:
                    result = task.result()
                except Exception as exc:
                    atomic_json(output / 'failed.json', {'cut': cut, 'state': jobs[task], 'error': str(exc)})
                    for future in jobs:
                        future.cancel()
                    raise
                rows[result['name']] = result
                if number == len(jobs) or number % 8 == 0:
                    print(json.dumps({'phase': 'benchmark', 'role': role, 'seconds': cut,
                                      'complete': number, 'requested': len(jobs)}), flush=True)
            report = summarize(list(rows.values()), cut, role)
            if role == 'development' and cut in BUDGETS:
                report['teacher_gate'] = gate_teacher(list(rows.values()), cut)
                report['eligible_to_expand'] = (
                    oracle_status == 'passed' and bool(clean_policy) and cut == 1800 and fights == 128 and limit is None
                    and len(targets) == 128 and max_repairs is None and bool(report['teacher_gate']['teacher'])
                )
            report.update({'signature': config['signature'], 'states': len(rows),
                           'oracle_gate': oracle_status, 'formal_freeze': formal_freeze})
            atomic_json(output / f'cut-{cut}.json', report)
    if (output / 'failed.json').exists():
        (output / 'failed.json').unlink()
    return report


def summarize(rows, cut, role):
    keys = sorted({method for row in rows for method in row['methods']})
    slices = {'late': [row for row in rows if row['round'] >= 13],
              'engineer': [row for row in rows if row['character'] == 'Engineer']}
    for mechanism in ('charge', 'chess', 'dense'):
        slices[mechanism] = [row for row in rows if row['mechanisms'][mechanism]]
    if role == 'master':
        players = sorted({row['player'] for row in rows})
        for player in players:
            slices[player] = [row for row in rows if row['player'] == player]
            slices[f'without-{player}'] = [row for row in rows if row['player'] != player]
    result = {'seconds': cut, 'role': role, 'methods': {}}
    for name in keys:
        if name == 'human':
            continue
        against_human = compare(rows, name, 'human', players=role == 'master')
        against_round6 = compare(rows, name, 'round6/30', players=role == 'master')
        balanced = compare(rows, name, f'round6-restarts/{name.rsplit("/", 1)[-1]}',
                           players=role == 'master') if name.startswith('joint-deep/') else None
        result['methods'][name] = {
            'vs_human': against_human, 'vs_round6': against_round6,
            'vs_equal_budget_round6': balanced,
            'vs_unlearned': compare(rows, name, 'joint-online/30') if name.startswith(('joint-rank/', 'joint-proposal/')) else None,
            'human_verdict': verdict_human(against_human),
            'slices_vs_human': {label: compare(group, name, 'human', players=role == 'master')
                               for label, group in slices.items()},
            'search': _work_summary(rows, name),
        }
    return result


def _work_summary(rows, name):
    details = [row['methods'][name]['work'] for row in rows if name in row['methods']]
    elapsed = sorted(work['elapsed_seconds'] for work in details if 'elapsed_seconds' in work)
    totals = Counter()
    for work in details:
        totals.update(work.get('work', {}))
    return {'p95_internal_seconds': elapsed[(95 * len(elapsed) - 1) // 100] if elapsed else None,
            'totals': dict(totals)}
