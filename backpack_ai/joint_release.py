"""Measure complete CLI latency and freeze the two supported release profiles."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

from .board import validate_layout
from .joint_benchmark import HISTORICAL, code_signature
from .joint_data import file_digest, match_panel, read_manifest, read_member
from .provenance import atomic_json, digest
from .semantics import check_snapshot, mandatory_ids


def latency(data, output, *, checkpoint=None, ranker=None, limit=42, workers=4, online='joint-online'):
    from engine.data import load_items

    data, output = Path(data), Path(output)
    manifest = read_manifest(data)
    states = read_member(data, manifest, 'inventories', 'development')[:limit]
    search = read_member(data, manifest, 'search', 'development')
    db = load_items()
    mandatory = mandatory_ids(db)
    if (online == 'joint-online') != (ranker is None) or not states:
        raise ValueError('invalid CLI timing profile')
    rows = []
    for state in states:
        folder = output / 'states' / digest(state['name'])[:20]
        folder.mkdir(parents=True, exist_ok=True)
        request, pool, response = (folder / name for name in ('request.json', 'pool.json', 'response.json'))
        atomic_json(request, state)
        opponents, _ = match_panel(state, search, 'search')
        atomic_json(pool, opponents)
        command = [sys.executable, '-m', 'backpack_ai', 'solve', '--search', 'joint-online',
                   '--input', str(request), '--output', str(response), '--opponents', str(pool),
                   '--combat-workers', str(workers), '--seed', '1423', '--time-budget', '30']
        if checkpoint:
            command.extend(('--checkpoint', str(checkpoint)))
        if ranker:
            command.extend(('--value-checkpoint', str(ranker)))
        if online == 'joint-rank':
            command.append('--joint-ranking-only')
        start = time.monotonic()
        process = subprocess.run(command, capture_output=True, text=True, timeout=45)
        elapsed = time.monotonic() - start
        if process.returncode:
            raise RuntimeError(f'joint CLI failed on {state["name"]}: {process.stderr}')
        result = json.loads(response.read_text())
        layout = {**state, 'items': result['layout'], 'storage': result['storage']}
        check_snapshot(layout, state, db, mandatory)
        validation = validate_layout(layout['items'], db)
        if not validation.valid:
            raise ValueError(f'{state["name"]}: {validation.errors}')
        rows.append({'name': state['name'], 'seconds': elapsed, 'status': result['status'],
                     'work': result['search']['work']})
        atomic_json(folder / 'latency.json', rows[-1])
        print(json.dumps({'phase': 'cli-latency', 'complete': len(rows), 'requested': len(states),
                          'seconds': elapsed}, ensure_ascii=False), flush=True)
    elapsed = sorted(row['seconds'] for row in rows)
    report = {'split_digest': manifest['split_digest'], 'code': code_signature(ranker is not None),
              'checkpoint': file_digest(checkpoint) if checkpoint else None,
              'ranker': file_digest(ranker) if ranker else None, 'count': len(rows), 'workers': workers, 'online': online,
              'p95': elapsed[(95 * len(elapsed) - 1) // 100], 'max': elapsed[-1], 'rows': rows}
    atomic_json(output / 'report.json', report)
    return report


def freeze(data, output, development, validation, deep_benchmark, latency_report, oracle_report, *,
           online='joint-online', ranker=None, clean_policy=None):
    """Publish an immutable solver specification only from complete passing runs."""
    data, output = Path(data), Path(output)
    manifest = read_manifest(data)
    code = code_signature(ranker is not None)
    oracle = json.loads(Path(oracle_report).read_text())
    oracle_digest = file_digest(oracle_report)
    if not oracle.get('passed') or len(oracle.get('cases', [])) < 8:
        raise ValueError('original-scene verification is pending')
    ranker_digest = file_digest(ranker) if ranker else None
    clean_digest = file_digest(clean_policy) if clean_policy else None
    if online in ('joint-rank', 'joint-proposal') and not ranker_digest:
        raise ValueError('learned profile requires a ranker')
    promotions = {}
    for role, directory, count in (('development', development, 128), ('validation', validation, 256)):
        directory = Path(directory)
        config = json.loads((directory / 'config.json').read_text())
        result = json.loads((directory / 'cut-30.json').read_text())
        if (config['role'] != role or config['fights'] != 128 or config['split_digest'] != manifest['split_digest']
                or config['code'] != code or config['ranker_digest'] != ranker_digest
                or config['clean_policy_digest'] != clean_digest or config['historical_digest'] != file_digest(HISTORICAL)
                or config['oracle_digest'] != oracle_digest or config['limit'] is not None
                or config['max_repairs'] is not None or result['signature'] != config['signature']
                or result['states'] != count):
            raise ValueError(f'{role} did not run the frozen comparison')
        diff = result['methods'][f'{online}/30']['vs_round6']
        if diff['states'] != count or diff['mean'] < .01 or diff['ci95'][0] <= 0:
            raise ValueError(f'{role} did not clear the online promotion threshold')
        promotions[role] = config['signature']
    deep = Path(deep_benchmark)
    deep_config = json.loads((deep / 'config.json').read_text())
    deep_report = json.loads((deep / 'cut-1800.json').read_text())
    if (deep_config['role'] != 'development' or deep_config['fights'] != 128
            or deep_config['split_digest'] != manifest['split_digest']
            or deep_config['code'] != code_signature() or deep_config['oracle_digest'] != oracle_digest
            or deep_config['clean_policy_digest'] != clean_digest or deep_config['limit'] is not None
            or deep_report['states'] != 128 or deep_report['signature'] != deep_config['signature']
            or not deep_report.get('eligible_to_expand') or 'joint-deep/1800' not in deep_report['methods']):
        raise ValueError('deep profile needs the original-scene-verified full budget curve')
    timing = json.loads(Path(latency_report).read_text())
    if (timing['split_digest'] != manifest['split_digest'] or timing['code'] != code
            or timing['online'] != online or timing['ranker'] != ranker_digest or timing['checkpoint'] != clean_digest
            or timing['count'] < 42 or timing['p95'] > 30 or any(row['status'] != 'ok' for row in timing['rows'])):
        raise ValueError('the complete CLI latency gate is pending')

    core = {'split_digest': manifest['split_digest'], 'methods': ['human', 'round6', online,
            'round6-restarts', 'joint-deep'], 'budgets': [30, 1800], 'ranker': ranker_digest,
            'clean_policy': clean_digest, 'historical': file_digest(HISTORICAL), 'oracle': oracle_digest,
            'code': code, 'promotion': promotions, 'deep_benchmark': deep_config['signature'], 'latency': file_digest(latency_report)}
    locked = {**core, 'digest': digest(core)}
    if output.exists() and json.loads(output.read_text()) != locked:
        raise ValueError('a different solver is already frozen in this output')
    atomic_json(output, locked)
    return locked


def human_report(ranked, masters, output):
    ranked, masters = (json.loads(Path(path).read_text()) for path in (ranked, masters))
    if ranked['role'] != 'test' or masters['role'] != 'master' or ranked['states'] != 512:
        raise ValueError('human claims need both complete formal cohorts')
    if (not ranked.get('formal_freeze') or ranked['formal_freeze'] != masters.get('formal_freeze')
            or ranked['oracle_gate'] != 'passed' or masters['oracle_gate'] != 'passed'):
        raise ValueError('human cohorts were not evaluated under the same formal freeze')
    names = sorted(set(ranked['methods']) & set(masters['methods']))
    report = {}
    for name in names:
        if not name.startswith('joint-') or name not in ('joint-deep/1800', 'joint-online/30',
                                                        'joint-rank/30', 'joint-proposal/30'):
            continue
        cohorts = {}
        for cohort, data in (('ranked', ranked), ('masters', masters)):
            result = data['methods'][name]
            if result['vs_human']['states'] != data['states']:
                raise ValueError(f'{name} did not complete the {cohort} cohort')
            cohorts[cohort] = result
        levels = {row['human_verdict'] for row in cohorts.values()}
        verdict = 'exceeds' if levels == {'exceeds'} else 'near' if levels <= {'near', 'exceeds'} else 'not_established'
        report[name] = {'verdict': verdict, 'cohorts': cohorts}
    if len(report) != 2:
        raise ValueError('both formal deployment profiles are required')
    atomic_json(output, report)
    return report


def ablation(data, output, labels, checkpoint, oracle_report, *, workers=4, epochs=8):
    """Run all three arms per seed and validate the best eligible learned profile."""
    from .joint_benchmark import benchmark
    from .joint_learning import train_ranker

    output = Path(output)
    manifest = read_manifest(data)
    options = []
    for seed in (1423, 1427, 1433):
        ranker = output / f'ranker-{seed}.pt'
        training = train_ranker(data, labels, ranker, seed, epochs)
        result = benchmark(data, output / f'development-{seed}', methods=(
            'human', 'round6', 'joint-online', 'joint-rank', 'joint-proposal',
        ), budgets=(30,), workers=workers, seed=seed, clean_policy=checkpoint,
            ranker=ranker, oracle_report=oracle_report)
        for mode in ('joint-rank', 'joint-proposal'):
            row = result['methods'][f'{mode}/30']
            record = {'seed': seed, 'mode': mode, 'ranker': str(ranker.resolve()),
                      'result': row, 'calibration': training['history'][-1]['validation']}
            options.append(record)
    accepted = [row for row in options if row['result']['vs_unlearned']['ci95'][0] > 0
                and row['result']['vs_round6']['mean'] >= .01 and row['result']['vs_round6']['ci95'][0] > 0]
    selected = max(accepted, key=lambda row: row['result']['vs_unlearned']['mean']) if accepted else None
    validated = False
    if selected:
        result = benchmark(data, output / 'validation', role='validation',
                           methods=('human', 'round6', 'joint-online', selected['mode']),
                           budgets=(30,), workers=workers, seed=selected['seed'], clean_policy=checkpoint,
                           ranker=selected['ranker'], oracle_report=oracle_report)
        row = result['methods'][f'{selected["mode"]}/30']
        selected['validation'] = row
        validated = (row['vs_unlearned']['ci95'][0] > 0 and row['vs_round6']['ci95'][0] > 0
                     and row['vs_round6']['mean'] >= .01 and result['oracle_gate'] == 'passed')
    report = {'phase': 'ranker-ablation', 'split_digest': manifest['split_digest'],
              'eligible_to_expand': validated, 'selected': selected, 'options': options}
    atomic_json(output / 'report.json', report)
    return report


def experiment(data, output, checkpoint, oracle_report, *, workers=4):
    """Run the budget curve and follow the predeclared promotion branches."""
    from .joint_benchmark import benchmark
    from .joint_learning import collect_labels

    output = Path(output)
    curve_path = output / 'development-curve'
    methods = ('human', 'round6', 'round6-clean', 'joint-online', 'round6-restarts', 'joint-deep')
    options = {'workers': workers, 'clean_policy': checkpoint, 'oracle_report': oracle_report}
    progress = output / 'progress.json'

    def update(phase, **details):
        result = {'phase': phase, **details}
        atomic_json(progress, result)
        return result

    update('development-curve')
    curve = benchmark(data, curve_path, methods=methods, budgets=(30, 60, 300, 1800), **options)
    if curve['oracle_gate'] != 'passed':
        return update('oracle-gate-failed', curve=curve['signature'])
    if not curve['eligible_to_expand']:
        update('human-seeded-diagnosis', curve=curve['signature'])
        diagnosis = benchmark(data, output / 'human-seeded-diagnosis',
                              methods=('human', 'human-seeded', 'joint-deep'),
                              budgets=(300,), limit=28, **options)
        return update('teacher-gate-failed', curve=curve['signature'], diagnosis=diagnosis['signature'])

    update('teacher-labels', teacher=curve['teacher_gate']['teacher'])
    label_path = output / 'labels'
    collect_labels(data, curve_path, label_path, workers=workers)
    update('learner-ablation')
    ablation_path = output / 'ablation'
    trained = ablation(data, ablation_path, label_path, checkpoint, oracle_report, workers=workers)
    if not trained['eligible_to_expand']:
        return update('learner-gate-failed', curve=curve['signature'])

    choice = trained['selected']
    online, ranker = choice['mode'], choice['ranker']
    update('cli-latency', online=online, ranker=ranker)
    timing_path = output / 'latency'
    timing = latency(data, timing_path, checkpoint=checkpoint, ranker=ranker, online=online)
    if timing['p95'] > 30:
        return update('latency-gate-failed', p95=timing['p95'], ranker=ranker)

    frozen = output / 'frozen.json'
    spec = freeze(data, frozen, ablation_path / f'development-{choice["seed"]}',
                  ablation_path / 'validation', curve_path, timing_path / 'report.json',
                  oracle_report, online=online, ranker=ranker, clean_policy=checkpoint)
    update('formal-evaluation', freeze=spec['digest'])
    for cohort in ('test', 'master'):
        benchmark(data, output / cohort, role=cohort, methods=spec['methods'],
                  budgets=spec['budgets'], ranker=ranker, freeze=frozen, **options)
    report_path = output / 'human-report.json'
    human_report(output / 'test/cut-1800.json', output / 'master/cut-1800.json', report_path)
    return update('finished', report=str(report_path.resolve()))
