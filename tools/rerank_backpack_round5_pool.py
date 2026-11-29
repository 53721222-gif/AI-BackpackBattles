"""Measure a value model on a frozen pool without changing candidate generation."""
import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backpack_ai.provenance import atomic_json,digest,layout_key
from backpack_ai.stage4 import initialize,sources


def job(data):
    from backpack_ai import stage4
    from backpack_ai.budget import confirm
    row,layout,pool=data;seed=row['results'][0]['seed']
    matching=next((r for r in row['results'] if layout_key(r['layout'])==layout_key(layout)),None)
    if matching:r={k:v for k,v in matching.items() if k!='layout'}
    else:r=confirm(layout,pool,stage4.DB,stage4.CHARS,seed=seed,fights=64)
    return {**row,'results':row['results']+[{'layout':{**layout,'method':'value_selected'},**r}]}


def main():
    import torch
    from engine.data import load_items
    from simulator.gd_core_engine import runtime_data
    from backpack_ai.value import load_value,value_features,collate
    p=argparse.ArgumentParser();p.add_argument('--report',required=True);p.add_argument('--diagnostic',required=True)
    p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--experiment',default='output/backpack_ai/round5/experiment');p.add_argument('--workers',type=int,default=4)
    args=p.parse_args();source=json.loads(Path(args.report).read_text());diag=json.loads(Path(args.diagnostic).read_text())
    m,pool=sources(args.experiment)
    if source['role']!='development' or source['config']['split_digest']!=m['split_digest']:
        raise ValueError('value diagnostic requires matching development source')
    torch.set_num_threads(1);model,meta=load_value(args.checkpoint,'cpu')
    if meta['split_digest']!=m['split_digest']:raise ValueError('value diagnostic split mismatch')
    db=load_items();rt=runtime_data();source_rows={r['name']:r for r in source['rows']}
    jobs=[]
    for row in diag['rows']:
        proposals=[r['layout'] for r in source_rows[row['name']]['search']['selection']['results']]
        with torch.no_grad():scores=model(*collate([value_features(c,db,rt,meta['item_to_idx'],model) for c in proposals],'cpu')).tolist()
        selected=proposals[max(range(len(scores)),key=lambda i:scores[i])]
        opponents=[o for o in pool if o['split']=='development' and o['round']==row['round']]
        jobs.append((row,selected,opponents))
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn'),initializer=initialize) as executor:
        rows=list(executor.map(job,jobs,chunksize=1))
    from backpack_ai.combat_evaluation import summarize,bootstrap_mean
    comparisons={}
    for baseline in ('incumbent','geometry_selected','human','pool_selected'):
        values=[]
        for row in rows:
            rates={r['layout']['method']:r['win_rate'] for r in row['results']};values.append(rates['value_selected']-rates[baseline])
        comparisons['value_selected - '+baseline]={'mean_difference':sum(values)/len(values),'group_bootstrap_95':bootstrap_mean(values)}
    report={'source_report':args.report,'source_diagnostic':args.diagnostic,'checkpoint':args.checkpoint,
            'checkpoint_sha256':hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
            'states':len(rows),'comparisons':comparisons,**summarize(rows),'rows':rows,
            'scope':'value-only selection on a fixed cold candidate pool; same independent holdout as pool diagnostic; no fight outcomes used to choose the value selection'}
    atomic_json(args.output,report);print(json.dumps(comparisons))


if __name__=='__main__':main()
