"""Confirm original human arrangements on the frozen direct-policy development schedule."""
from backpack_ai.joint_benchmark import seeded
from backpack_ai.provenance import atomic_json
from backpack_v2.late_experiment import checked_read, confirm, panel
from backpack_v2.reward_data import OUT, FROZEN
from backpack_v2.reward_eval import contrast
from backpack_v2.reward_train import read


def compare_humans():
    source = OUT/'evaluation/development'
    refs = read(OUT/'independent-development.json')
    pools = checked_read(FROZEN,'confirmation-development.json')
    results = {}
    for state in refs:
        folder = source/state['name'].replace(':','_')
        arms = {p.parent.name:read(p) for p in folder.glob('*/result.json')}
        if 'A' not in arms:
            raise ValueError('missing paired v3 result')
        path = OUT/'human-reference'/state['name'].replace(':','_')/'result.json'
        if path.exists():
            row = read(path)
        else:
            plan = panel(state,pools,'confirmation',128,seeded('direct-confirm',state['name']))
            claims = confirm([state],plan,threads=2,live=True,untrusted=[],output=path.parent/'oracle')[0]
            row = {'state':state['name'],'round':state['round'],'group':state['group'],
                   'schedule':claims['schedule_digest'],'online':claims['outcomes']}
            atomic_json(path,row)
        if row['schedule']!=arms['A']['schedule']:
            raise ValueError('mismatched human confirmation')
        arms['human'] = row
        results[state['name']]=arms
    models = set.intersection(*(set(a) for a in results.values()))
    bands = [('R1-12',1,12),('R13-18',13,18),('R16-18',16,18)]
    report = {arm:{band:contrast(results,arm,'human','online',lo,hi) for band,lo,hi in bands}
              for arm in sorted(models-{'human'})}
    absolute = {}
    for band,lo,hi in bands:
        states = [arms for arms in results.values() if lo<=arms['human']['round']<=hi]
        totals = {arm:sum(sum(arms[arm]['online']) for arms in states) for arm in sorted(models)}
        absolute[band] = {'inventories':len(states),'fights_per_arm':128*len(states),'wins':totals}
    atomic_json(OUT/'human-reference-report.json',report)
    atomic_json(OUT/'absolute-winrates.json',absolute)
    return report


if __name__=='__main__':
    compare_humans()
