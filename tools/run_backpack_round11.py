"""Run the Round 11 candidate, racing and offline teacher experiments."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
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
from backpack_ai.budget import _rank_key, battle, confirm, race
from backpack_ai.combat_evaluation import bootstrap_mean
from backpack_ai.inference import solve_lns, validate_request
from backpack_ai.lns import Geometry, improve, shortlist
from backpack_ai.prefix_teacher import select_states
from backpack_ai.provenance import atomic_json, digest, fingerprints, layout_key, unpositioned
from backpack_ai.repair_policy import PolicyAdapter
from backpack_ai.round11 import MODES, augment, margin_rank, merge_shortlist, solve
from backpack_ai.semantics import check_snapshot

PROJECT = ROOT/'output/backpack_ai'
EXPERIMENT = PROJECT/'round5/experiment'
OUTPUT = PROJECT/'round11'
ARCHIVE = PROJECT/'round10/development.json'
POLICY = PROJECT/'round7/layout-policy-round7-best.pt'
POLICY_SHA = '5ee93025d39b1b228911b071576abb75b6ddb26a281556191b65d3c5b5ab0978'


def initialize(pools, split):
    stage4.initialize()
    global POOLS, SPLIT
    POOLS, SPLIT = pools, split


class FixedBattles:
    """Replay matching archived observations and simulate only newly selected fights."""

    def __init__(self, seed, archived):
        self.cache = {}
        self.simulated = 0
        for r in archived:
            if len(r['outcomes']) != len(r['margins']):
                raise ValueError('archived outcome and margin counts differ')
            key = layout_key(r['layout'])
            for i, (win, hp) in enumerate(zip(r['outcomes'], r['margins'])):
                self.cache[key, seed+i] = win, {'margin': hp}

    def play(self, layout, opponent, db, chars, seed, deadline=None):
        # Seed uniquely identifies the opponent within each of the two
        # disjoint per-inventory schedules.
        key = layout_key(layout), seed
        if key not in self.cache:
            self.cache[key] = battle(layout, opponent, db, chars, seed, deadline)
            self.simulated += 1
        return self.cache[key]

    def batch(self, cap):
        remaining = cap
        def run(jobs):
            nonlocal remaining
            if len(jobs) > remaining:
                return [None] * len(jobs)
            remaining -= len(jobs)
            return [self.play(layout, opponent, stage4.DB, stage4.CHARS, seed, deadline)
                    for layout, opponent, seed, deadline in jobs]
        return run


def audit(board, state, geo):
    check_snapshot(board, state, geo.db, geo.required)
    if not validate_layout(board['items'], geo.db).valid:
        raise AssertionError('independent board validation failed')


def score(board, pool, seed, battle_fn=battle):
    result = confirm(board, pool, stage4.DB, stage4.CHARS, seed=seed, fights=128, battle_fn=battle_fn)
    if result['fights'] != 128:
        raise AssertionError('incomplete independent confirmation')
    return result


def screen_job(state, geo, pool, seed, archived):
    original = archived['arms']['baseline']
    race_report = original['search']['selection']
    archived_options = race_report['results']
    roots = [r['layout'] for r in archived_options]
    for board in roots:
        audit(board, state, geo)
    cap = sum(r['fights'] for r in archived_options)
    cached = FixedBattles(seed, archived_options)
    for i, (win, hp) in enumerate(zip(original['score']['outcomes'], original['score']['margins'])):
        cached.cache[layout_key(original['layout']), seed+4000007+i] = win, {'margin': hp}
    start = time.monotonic()
    proposals, attempts = augment(state, roots, geo, seed+103, float('inf'))
    generation = time.monotonic()-start
    revised = merge_shortlist(roots, proposals)
    answers = {}
    for mode in MODES:
        candidates = revised if 'macro' in mode else roots
        before = cached.simulated
        best, race_result = race(candidates, pool, stage4.DB, stage4.CHARS, seed=seed, stages=(6,16,64),
                                 batch_fn=cached.batch(cap),
                                 ranker=margin_rank if 'margin' in mode else _rank_key)
        if race_result['combat_calls'] > cap:
            raise AssertionError('race exceeded archived budget')
        if mode == 'win':
            if (layout_key(best) != layout_key(original['layout'])
                    or race_result['selected_index'] != race_report['selected_index']
                    or race_result['schedule_digest'] != race_report['schedule_digest']
                    or any(x['outcomes'] != y['outcomes'] for x,y in zip(
                        race_result['results'], archived_options))
                    or cached.simulated != before):
                raise AssertionError('archived Round 6 control did not reproduce')
        audit(best, state, geo)
        answers[mode] = {'layout': best, 'race': race_result, 'score': score(best, pool, seed+4000007, cached.play),
                         'simulated': cached.simulated-before}
        if mode == 'win' and answers[mode]['score']['outcomes'] != original['score']['outcomes']:
            raise AssertionError('independent control outcomes changed')
    return {'arms': answers, 'battle_cap': cap, 'macro_attempts': attempts,
            'macro_count': len(proposals), 'macro_seconds': generation,
            'macro_families': [meta['family'] for _, _, meta in proposals],
            'human': archived['human'], 'new_simulations': cached.simulated}


def baseline(state, pool, seed):
    return solve_lns(state, stage4.DB, stage4.CHARS, policy_checkpoint=str(POLICY),
                     opponents=pool, count=16, combat_candidates=8, fights=64,
                     seed=seed, seconds=30, split_digest=SPLIT)


def evaluated_output(state, geo, pool, seed, result):
    layout = {**state, 'items': result['layout'], 'storage': result['storage']}
    audit(layout, state, geo)
    return {'layout': layout, 'score': score(layout, pool, seed+4000007),
            'search': result['search'], 'online_confirmation': result['evaluation']}


def timed_job(state, geo, pool, seed, mode, reference):
    arms = ['baseline', mode]
    if seed % 2:
        arms.reverse()
    rows = {}
    for arm in arms:
        result = baseline(state, pool, seed) if arm == 'baseline' else solve(
            state, stage4.DB, stage4.CHARS, checkpoint=str(POLICY), opponents=pool, seed=seed,
            seconds=30, mode=mode, split_digest=SPLIT)
        rows[arm] = evaluated_output(state, geo, pool, seed, result)
    return {'arms': rows, 'human': score({**state, **reference}, pool, seed+4000007)}


def teacher_job(state, geo, pool, seed, reference):
    """A bounded offline pilot; discovery and independent 128-fight labels are separate."""
    control = evaluated_output(state, geo, pool, seed, baseline(state, pool, seed))
    started = time.monotonic()
    deadline = started + 600
    policy = PolicyAdapter(str(POLICY), geo.db, geo.runtime, state, split_digest=SPLIT)
    archive = {}
    for restart in range(3):
        roots, _ = improve(state, geo.db, geo.runtime, policy=policy, count=16,
                           seed=seed+103*restart, seconds=min(25, deadline-time.monotonic()),
                           max_operations=400)
        roots = [roots[i] for i in shortlist(roots, geo, 8, seed+restart)]
        variants, _ = augment(state, roots, geo, seed+17*restart, min(deadline, time.monotonic()+15),
                              root_limit=4, per_family=4)
        for board in merge_shortlist(roots, variants, count=8, reserve=4):
            archive.setdefault(layout_key(board), board)
    boards = list(archive.values())
    best, selection = race(boards, pool, geo.db, stage4.CHARS, seed=seed+3000031,
                           deadline=deadline, stages=(8,24,64))
    discovery_seconds = time.monotonic()-started
    audit(best, state, geo)
    evidence = score(best, pool, seed+4000007)
    teacher = {'layout': best, 'score': evidence, 'search': {
        'selection': selection, 'elapsed_seconds': discovery_seconds, 'candidate_count': len(boards),
        'budget_seconds': 600, 'legal': True}}
    # Add complete paired labels for the selected teacher, its same-inventory
    # control and up to two other proven finalists. This small batch is evidence
    # for teacher feasibility, not enough to fit and select a Value checkpoint.
    labels = {layout_key(best): {'layout': best, **evidence},
              layout_key(control['layout']): {'layout': control['layout'], **control['score']}}
    for row in sorted(selection['results'], key=lambda r: -r['fights'])[:4]:
        board = row['layout']
        key = layout_key(board)
        if key not in labels:
            labels[key] = {'layout': board, **score(board, pool, seed+4000007)}
        if len(labels) >= 4:
            break
    return {'arms': {'baseline': control, 'teacher': teacher}, 'paired_labels': list(labels.values()),
            'human': score({**state, **reference}, pool, seed+4000007)}


def job(args):
    raw, phase, mode, archived, ref = args
    db, runtime = stage4.DB, stage4.RUNTIME
    entries = [unpositioned(e) for e in validate_request(raw, db, runtime)]
    state = {**raw, 'items': entries, 'storage': []}
    geo = Geometry(db, runtime)
    pool = [o for o in POOLS[raw['split'], raw['round']] if o['group'] != raw['group']
            and o['run'] != raw['run']]
    seed = 647+int(digest(raw['name'])[:7],16)
    context = {k: raw[k] for k in ('name','round','character','run','group','split')}
    if phase == 'screen':
        return {**context, **screen_job(state, geo, pool, seed, archived)}
    if phase == 'teacher':
        return {**context, **teacher_job(state, geo, pool, seed, ref)}
    return {**context, **timed_job(state, geo, pool, seed, mode, ref)}


def summaries(rows, phase):
    import numpy as np
    control = 'win' if phase == 'screen' else 'baseline'
    cohorts = {'all': rows, 'R13–18': [r for r in rows if r['round']>=13],
               'R1–12': [r for r in rows if r['round']<13]}
    cohorts.update({c: [r for r in rows if r['character']==c] for c in {r['character'] for r in rows}})
    result = {}
    for cohort, selected in cohorts.items():
        if not selected:
            continue
        summary = {'n': len(selected), 'human': float(np.mean([r['human']['win_rate'] for r in selected])),
                   'arms': {}, 'paired': {}}
        for arm in selected[0]['arms']:
            vals = [r['arms'][arm] for r in selected]
            rates = [r['score']['win_rate'] for r in vals]
            win = {'win_rate': float(np.mean(rates)),
                   'changed_boards': sum(layout_key(r['arms'][arm]['layout']) !=
                                         layout_key(r['arms'][control]['layout']) for r in selected)}
            if phase != 'screen':
                times = [r['search']['elapsed_seconds'] for r in vals]
                win.update(p50_seconds=float(np.percentile(times,50)), p95_seconds=float(np.percentile(times,95)))
            if arm != control:
                diff = [x-r['arms'][control]['score']['win_rate'] for x,r in zip(rates,selected)]
                summary['paired'][arm] = {'mean': float(np.mean(diff)), 'ci95': bootstrap_mean(diff)}
            summary['arms'][arm] = win
        if phase == 'screen':
            summary['new_simulations'] = sum(r['new_simulations'] for r in selected)
            summary['macro_candidates'] = sum(r['macro_count'] for r in selected)
            summary['macro_seconds_p95'] = float(np.percentile([r['macro_seconds'] for r in selected],95))
        result[cohort] = summary
    return result


def run(phase, manifest, opponents, archived, mode=None):
    role = {'screen':'development','development':'development','teacher':'train'}[phase]
    states = [s for s in manifest['states'] if s['split']==role]
    if phase == 'screen':
        locked = json.loads((PROJECT/'round10/screen.states/signature.json').read_text())['states']
        by_name = {s['name']:s for s in states}
        states = [by_name[name] for name in locked]
    if phase == 'teacher':
        states = select_states(manifest, 8)
    assert len({s['group'] for s in states}) == len(states)
    refs = json.loads((EXPERIMENT/f'references-{role}.json').read_text())
    assert refs['split_digest']==manifest['split_digest']
    pools = {}
    for o in opponents:
        if o['split']==role:
            pools.setdefault((role,o['round']),[]).append(o)
    config = {'phase':phase, 'mode':mode, 'role':role, 'states':[s['name'] for s in states],
              'policy_sha':POLICY_SHA, 'workers':4, 'seed':647, 'split':manifest['split_digest'],
              'opponents':digest(list(pools.values())), 'source':fingerprints(),
              'runner_sha':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if phase == 'screen':
        config['archived_sha'] = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    directory = OUTPUT/f'{phase}.states'
    signature = directory/'signature.json'
    if signature.exists() and json.loads(signature.read_text())!=config:
        raise ValueError('Round 11 resume source/config mismatch')
    atomic_json(signature,config)
    tasks = [(i,(s,phase,mode,archived.get(s['name']) if phase=='screen' else None,refs['references'][s['name']]))
             for i,s in enumerate(states) if not (directory/f'{i:04}.json').exists()]
    if tasks:
        with ProcessPoolExecutor(4, mp_context=mp.get_context('spawn'), initializer=initialize,
                                 initargs=(pools,manifest['split_digest'])) as executor:
            futures = {executor.submit(job,args):i for i,args in tasks}
            for completed,future in enumerate(as_completed(futures), len(states)-len(tasks)+1):
                atomic_json(directory/f'{futures[future]:04}.json',future.result())
                print(f'{phase}: {completed}/{len(states)}',flush=True)
    rows = [json.loads((directory/f'{i:04}.json').read_text()) for i in range(len(states))]
    result = {'config':config,'summary':summaries(rows,phase),'rows':rows}
    atomic_json(OUTPUT/f'{phase}.json',result)
    print(json.dumps(result['summary']['all'],ensure_ascii=False),flush=True)
    return result


def main():
    if hashlib.sha256(POLICY.read_bytes()).hexdigest()!=POLICY_SHA:
        raise ValueError('Round 6 policy changed')
    if any(os.environ.get(key, default)!=default for key,default in (
            ('BACKPACK_AI_ORDER_PRIOR','importance'),('BACKPACK_AI_CHARGE_OP','0'),('BACKPACK_AI_CHARGE_GEOM','0'))):
        raise ValueError('disable previous experimental overrides')
    stage4.require_gate(PROJECT/'round7/scorer-gate.json')
    manifest, opponents = stage4.sources(EXPERIMENT)
    previous = json.loads(ARCHIVE.read_text())
    if (previous['config']['split_digest']!=manifest['split_digest'] or previous['config']['seed']!=647
            or any(previous['config']['fingerprints'][k]!=fingerprints()[k] for k in ('rules','items','oracle'))):
        raise ValueError('archived rules, split or seeds changed')
    screened = run('screen', manifest, opponents, {r['name']:r for r in previous['rows']})
    pairs = screened['summary']['all']['paired']
    passed = [mode for mode in pairs if pairs[mode]['mean'] >= .01 and pairs[mode]['ci95'][0] > 0]
    mode = max(passed,key=lambda x:pairs[x]['mean'],default=None)
    decision = {'screen':pairs,'selected':mode,'formal_test_used':False,
                'status':'teacher_running','value_trained':False}
    atomic_json(OUTPUT/'decision.json',decision)
    teacher = run('teacher', manifest, opponents, {})
    decision['teacher'] = teacher['summary']['all']['paired']['teacher']
    decision['status'] = 'screen_failed' if mode is None else 'development_running'
    atomic_json(OUTPUT/'decision.json',decision)
    if mode:
        report = run('development',manifest,opponents,{},mode=mode)
        result = report['summary']['all']['paired'][mode]
        decision.update(development=result,status='development_passed' if
                        result['mean']>=.01 and result['ci95'][0]>0 else 'development_failed')
    atomic_json(OUTPUT/'decision.json',decision)


if __name__ == '__main__':
    main()
