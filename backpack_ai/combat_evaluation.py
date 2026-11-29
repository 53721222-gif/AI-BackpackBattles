"""Evaluation with untouched run states, fresh combat seeds and run-cluster CIs."""
from __future__ import annotations
import collections
import hashlib
import json
import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .combat_training import atomic_json, init_worker, evaluate_layouts
from .relations import features
from .search import wilson


def evaluate_job(job):
    state,pool,layouts,fights,seed=job
    return {'run':state['run'],'round':state['round'],'character':state['character'],
            'results':evaluate_layouts(layouts,state,pool,fights,seed)}


def with_state_context(layout, state, method=None):
    result={k:v for k,v in state.items() if k not in ('items','storage','human_reference')}
    result.update(layout)
    if method:
        result['method']=method
    return result


def bootstrap_mean(values,seed=7):
    rng=random.Random(seed);n=len(values)
    if not n:return [None,None]
    draws=sorted(sum(rng.choices(values,k=n))/n for _ in range(3000))
    return [draws[75],draws[2924]]


def summarize(rows):
    methods=collections.defaultdict(list)
    for row in rows:
        for r in row['results']:methods[r['layout']['method']].append((row,r))
    report={}
    for name,results in methods.items():
        # Multiple proposals from one inventory are correlated. Resample entire
        # inventories, rather than treating proposals as independent runs.
        run_rates=collections.defaultdict(list)
        for row,r in results:
            run_rates[row.get('run', id(row))].append(r['win_rate'])
        wins=sum(r['wins'] for _,r in results);fights=sum(r['fights'] for _,r in results)
        by_class=collections.defaultdict(lambda:[0,0]);by_round=collections.defaultdict(lambda:[0,0])
        by_player=collections.defaultdict(lambda:[0,0])
        for row,r in results:
            for c,(w,n) in r['by_class'].items():by_class[c][0]+=w;by_class[c][1]+=n
            by_round[str(row['round'])][0]+=r['wins'];by_round[str(row['round'])][1]+=r['fights']
            by_player[row['character']][0]+=r['wins'];by_player[row['character']][1]+=r['fights']
        def convert(groups):
            return {k:{'wins':w,'fights':n,'win_rate':w/n,'wilson_95':wilson(w,n)} for k,(w,n) in groups.items()}
        report[name]={'wins':wins,'fights':fights,'win_rate':wins/fights,
                      'run_mean_win_rate':sum(sum(v)/len(v) for v in run_rates.values())/len(run_rates),
                      'run_bootstrap_95':bootstrap_mean([sum(v)/len(v) for v in run_rates.values()]),
                      'wilson_95_descriptive':wilson(wins,fights),
                      'by_opponent_class':convert(by_class),'by_player_class':convert(by_player),
                      'by_round':convert(by_round)}
    paired={}
    for method in ('ai_value','ai_search'):
        for baseline in ('human','random','heuristic','pretrained','human_reference',
                         'cold_random','cold_heuristic','cold_policy'):
            differences=[]
            for row in rows:
                grouped=collections.defaultdict(list)
                for r in row['results']:
                    grouped[r['layout']['method']].append(r['win_rate'])
                values={name:sum(v)/len(v) for name,v in grouped.items()}
                if method in values and baseline in values:
                    differences.append(values[method]-values[baseline])
            if differences:
                paired[f'{method} - {baseline}']={'mean_difference':sum(differences)/len(differences),
                    'run_bootstrap_95':bootstrap_mean(differences),'runs':len(differences)}
    return {'methods':report,'paired':paired}


def evaluate(replay_dir,checkpoint,pool_path,output,*,fights=64,workers=4,seed=197,
             include_proposals=True):
    import torch
    from .value import load_value,collate,value_features
    from engine.data import load_items
    from simulator.gd_core_engine import runtime_data
    torch.set_num_threads(4)
    model,meta=load_value(checkpoint,'cpu');db=load_items();runtime=runtime_data();index=meta['item_to_idx']
    manifest=json.loads((Path(replay_dir)/'manifest.json').read_text())
    if not manifest['config'].get('cold_start'):
        raise ValueError('this evaluator requires a cold-start replay without human layouts in candidate generation')
    state_runs={s['run'] for s in manifest['states']}
    saved_pool=json.loads(Path(pool_path).read_text())
    if saved_pool['signature'] != manifest['pool_signature']:
        raise ValueError('evaluation opponent source differs from replay source')
    pool=saved_pool['snapshots']
    buckets=collections.defaultdict(list)
    for s in pool:
        if s['split']=='validation' and s['run'] not in state_runs:buckets[s['round']].append(s)
    jobs=[]
    for path in sorted(Path(replay_dir).glob('state-*.json')):
        row=json.loads(path.read_text())
        if row['split']!='test':continue
        candidates=[r['layout'] for r in row['results']]
        if not candidates:
            raise ValueError(f'empty candidate state: {path}')
        with torch.no_grad():
            pred=model(*collate([value_features(c,db,runtime,index,model) for c in candidates],'cpu')).tolist()
        chosen=max(range(len(pred)),key=lambda i:pred[i])
        # Search uses the replay's shared discovery budget only; all reported
        # outcomes below use fresh seeds/opponents, never selection outcomes.
        combat_choice=max(range(len(candidates)),key=lambda i:row['results'][i]['wins'])
        layouts=[c for c in candidates if include_proposals and c['method'] in
                 ('cold_random','cold_heuristic','cold_policy')]
        layouts.extend([{**candidates[chosen],'method':'ai_value'},
                        {**candidates[combat_choice],'method':'ai_search'}])
        if row.get('human_reference'):
            layouts.append(with_state_context(row['human_reference'], candidates[0],
                                              'human_reference'))
        if 'human_reference' not in {x['method'] for x in layouts}:
            raise ValueError('cold-start replay requires an isolated human reference for the test comparison')
        state=candidates[0];evaluation_seed=seed+int(hashlib.sha256(row['name'].encode()).hexdigest()[:7],16)
        jobs.append((state,buckets[row['round']],layouts,fights,evaluation_seed))
    start=time.monotonic();rows=[]
    # Python 3.13 Executor.map + max_tasks_per_child can retire every worker
    # after one generation without starting replacements (16/32 deadlock).
    # Keep these bounded evaluation workers alive for the complete job.
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),
                             initializer=init_worker) as executor:
        for row in executor.map(evaluate_job,jobs,chunksize=1):
            rows.append(row)
            if len(rows)%4==0:
                print(json.dumps({'phase':'test','completed':len(rows),'states':len(jobs),
                                  'seconds':round(time.monotonic()-start,1)}),flush=True)
    summary={'schema':1,'test_runs':len(rows),'fights_per_method_state':fights,
             'seed':seed,'checkpoint':str(checkpoint),'seconds':time.monotonic()-start,
             'include_proposals':include_proposals,
             'scope':'pilot current-round simulator estimates; no shopping/future rewards',
             'selection_budget_per_state':manifest['config']['candidates']*manifest['config']['fights'],
             **summarize(rows),'rows':rows}
    atomic_json(output,summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('rows','methods')},ensure_ascii=False),flush=True)
    return summary
