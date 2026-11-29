"""Independent paired strength check for the exact isolated online outputs."""
import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backpack_ai.provenance import atomic_json,digest
from backpack_ai.stage4 import initialize,sources


def job(data):
    from backpack_ai import stage4
    from backpack_ai.budget import confirm
    state,result,opponents,baselines,seed=data
    context={k:v for k,v in state.items() if k not in ('items','storage')}
    layout={**context,'items':result['layout'],'storage':result['storage'],'method':'ai_online'}
    measured=confirm(layout,opponents,stage4.DB,stage4.CHARS,seed=seed,fights=128)
    return {'name':state['name'],'run':state['run'],'group':state['group'],'round':state['round'],
            'character':state['character'],'results':[{'layout':layout,**measured}]+baselines}


def main():
    p=argparse.ArgumentParser();p.add_argument('--latency-report',required=True)
    p.add_argument('--development-report',required=True);p.add_argument('--output',required=True)
    p.add_argument('--experiment',default='output/backpack_ai/round5/experiment')
    args=p.parse_args();latency=json.loads(Path(args.latency_report).read_text())
    reference=json.loads(Path(args.development_report).read_text());m,pool=sources(args.experiment)
    if reference['role']!='development' or reference['config']['split_digest']!=m['split_digest']:
        raise ValueError('online strength check requires the locked development report')
    stocks={s['name']:s for s in m['states'] if s['split']=='development'}
    rows={r['name']:r for r in reference['rows']};jobs=[]
    for measurement in latency['rows']:
        state=stocks[measurement['name']];saved=json.loads(Path(measurement['result']).read_text())
        if any(saved['fingerprints'][k]!=reference['config']['fingerprints'][k] for k in ('items','rules')):
            raise ValueError('online output item/rule mismatch')
        baselines=[r for r in rows[state['name']]['results'] if r['layout']['method'] in ('human_reference','legacy_v4')]
        if any(r['fights']!=128 for r in baselines):raise ValueError('baseline fight count mismatch')
        seed=reference['config']['seed']+int(digest(state['name'])[:7],16)+4000007
        jobs.append((state,saved,[o for o in pool if o['split']=='development' and o['round']==state['round']],baselines,seed))
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn'),initializer=initialize) as executor:
        checked=list(executor.map(job,jobs,chunksize=1))
    from backpack_ai.combat_evaluation import summarize,bootstrap_mean
    comparisons={}
    for baseline in ('human_reference','legacy_v4'):
        values=[]
        for row in checked:
            rates={r['layout']['method']:r['win_rate'] for r in row['results']};values.append(rates['ai_online']-rates[baseline])
        comparisons['ai_online - '+baseline]={'mean_difference':sum(values)/len(values),'group_bootstrap_95':bootstrap_mean(values)}
    report={'states':len(checked),'latency_report':args.latency_report,'fights_per_method_state':128,
            'online_config':latency['config'],'comparisons':comparisons,**summarize(checked),'rows':checked,
            'scope':'14 stratified configuration checks, not the 128-state development headline; online layouts selected against training pool, independently evaluated on frozen development opponents'}
    atomic_json(args.output,report);print(json.dumps(comparisons))


if __name__=='__main__':main()
