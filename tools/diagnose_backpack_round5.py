"""Fixed-work pool quality/ranking diagnostic with a fresh holdout confirmation."""
import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backpack_ai.provenance import atomic_json,digest,layout_key,inventory as inventory_signature
from backpack_ai.stage4 import initialize,sources


def job(data):
    from backpack_ai import stage4
    from backpack_ai.budget import race,confirm
    from backpack_ai.board import is_bag
    from backpack_ai.lns import Geometry,bag_pattern
    row,pool,seed=data
    candidates=[r['layout'] for r in row['search']['selection']['results']]
    base=seed+int(digest(row['name'])[:7],16)
    selected,screen=race(candidates,pool,stage4.DB,stage4.CHARS,seed=base+8000009,stages=(32,))
    incumbent=next(r['layout'] for r in row['results'] if r['layout']['method']=='ai_search')
    human=next(r['layout'] for r in row['results'] if r['layout']['method']=='human_reference')
    geo=Geometry(stage4.DB,stage4.RUNTIME)
    static=max(candidates,key=geo.score)
    outcomes=[]
    for name,layout in [('pool_selected',selected),('incumbent',incumbent),('geometry_selected',static),('human',human)]:
        r=confirm(layout,pool,stage4.DB,stage4.CHARS,seed=base+9000011,fights=64)
        outcomes.append({'layout':{**layout,'method':name},**r})
    inventory=incumbent['items']+incumbent.get('storage',[])
    core=sorted((e for e in inventory if not is_bag(stage4.DB,e['id'])),key=geo.importance,reverse=True)[:3]
    core_instances=inventory_signature(core)
    def omitted(layout):return sum((inventory_signature(layout.get('storage',[]))&core_instances).values())
    return {'name':row['name'],'run':row['run'],'group':row['group'],'character':row['character'],'round':row['round'],
        'results':outcomes,'candidate_count':len(candidates),'screening_fights':screen['combat_calls'],
        'bag_patterns':len({bag_pattern(x,stage4.DB) for x in candidates}),
        'storage_candidates':sum(bool(x.get('storage')) for x in candidates),
        'core_omission_proxy_top3_importance':{'incumbent':omitted(incumbent),'pool_min':min(map(omitted,candidates))},
        'pool_selection_changed':layout_key(selected)!=layout_key(incumbent)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--report',required=True)
    p.add_argument('--experiment',default='output/backpack_ai/round5/experiment')
    p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=647)
    args=p.parse_args();source=json.loads(Path(args.report).read_text());m,pool=sources(args.experiment)
    if source['role']!='development' or source['config']['split_digest']!=m['split_digest']:
        raise ValueError('diagnostic requires the matching development report')
    out=Path(args.output);parts=out.with_suffix('.states');parts.mkdir(parents=True,exist_ok=True)
    signature=digest([source['config'],source['rows'],args.seed])
    lock=parts/'signature.json'
    if lock.exists() and json.loads(lock.read_text())!=signature:raise ValueError('diagnostic source changed')
    atomic_json(lock,signature)
    jobs=[]
    for i,row in enumerate(source['rows']):
        if not (parts/f'{i:05d}.json').exists():
            opponents=[o for o in pool if o['split']=='development' and o['round']==row['round']]
            jobs.append((i,(row,opponents,args.seed)))
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn'),initializer=initialize) as executor:
        from concurrent.futures import wait,FIRST_COMPLETED
        pending={};iterator=iter(jobs)
        def submit():
            next_job=next(iterator,None)
            if next_job is not None:pending[executor.submit(job,next_job[1])]=next_job[0]
        for _ in range(args.workers):submit()
        while pending:
            ready,_=wait(pending,timeout=30,return_when=FIRST_COMPLETED)
            for future in ready:
                i=pending.pop(future);atomic_json(parts/f'{i:05d}.json',future.result());submit()
                print(json.dumps({'phase':'pool_diagnostic','state':i+1}),flush=True)
    rows=[json.loads((parts/f'{i:05d}.json').read_text()) for i in range(source['states'])]
    from backpack_ai.combat_evaluation import summarize,bootstrap_mean
    comparisons={}
    for a,b in [('pool_selected','incumbent'),('pool_selected','human'),('incumbent','geometry_selected')]:
        values=[]
        for r in rows:
            rates={x['layout']['method']:x['win_rate'] for x in r['results']};values.append(rates[a]-rates[b])
        comparisons[a+' - '+b]={'mean_difference':sum(values)/len(values),'group_bootstrap_95':bootstrap_mean(values)}
    report={'states':len(rows),'source_report':str(args.report),'screening_fights_per_candidate':32,
        'independent_confirmation_fights':64,'fixed_work':True,'comparisons':comparisons,
        'scope':'development diagnosis; pool winner selected on screening then measured on independent holdout; no test or training labels',
        **summarize(rows),'rows':rows}
    atomic_json(out,report);print(json.dumps(comparisons))


if __name__=='__main__':main()
