"""Rebuild the round5 paired summary from completed reports and checkpoints."""
import collections
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backpack_ai.combat_evaluation import bootstrap_mean
from backpack_ai.provenance import atomic_json


def paired(a,b):
    left={r['name']:r for r in a['rows']};right={r['name']:r for r in b['rows']}
    if set(left)!=set(right):raise ValueError('paired reports have different inventory sets')
    if a['config']['seed']!=b['config']['seed'] or a['config']['fights']!=b['config']['fights']:
        raise ValueError('paired reports have different evaluation schedules')
    diffs=collections.defaultdict(list)
    for key,x in left.items():
        y=right[key]
        ax={r['layout']['method']:r for r in x['results']};by={r['layout']['method']:r for r in y['results']}
        for baseline in ('human_reference','legacy_v4'):
            if baseline in ax and baseline in by and ax[baseline]['outcomes']!=by[baseline]['outcomes']:
                raise ValueError('frozen baseline outcomes changed: '+key)
        diffs[x['group']].append(ax['ai_search']['win_rate']-by['ai_search']['win_rate'])
    values=[sum(v)/len(v) for v in diffs.values()]
    return {'mean_difference':sum(values)/len(values),'group_bootstrap_95':bootstrap_mean(values),'groups':len(values)}


def main():
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('output/backpack_ai/round5')
    paths={'unweighted':'development-unweighted.json','ranked':'development-ranked.json',
           'control':'development-control.json','distilled':'development-distilled.json',
           'distilled_value':'development-distilled-value.json','full':'development-selected-full.json'}
    reports={k:json.loads((root/p).read_text()) for k,p in paths.items() if (root/p).exists()}
    report={'schema':1,'reports':{},'comparisons':{},'formal_test_evaluated':False}
    for key,r in reports.items():
        report['reports'][key]={'path':str(root/paths[key]),'states':r['states'],'role':r['role'],
            'methods':{name:{k:v for k,v in m.items() if k in ('win_rate','fights','by_player_class','by_round')}
                       for name,m in r['methods'].items()},'paired':r['paired'],'latency':r['latency'],
            'evaluation_execution':'4 concurrent inventory jobs; not isolated single-request latency',
            'milestone_passed':r['states']==128 and r['teacher_milestone_passed']}
    for a,b in [('ranked','unweighted'),('distilled','ranked'),('distilled','control'),('control','ranked'),
                ('distilled_value','distilled')]:
        if a in reports and b in reports:report['comparisons'][a+' - '+b]=paired(reports[a],reports[b])
    gate=root/'static-predicate-gate.json'
    if gate.exists():
        g=json.loads(gate.read_text());report['static_predicate_gate']={k:g[k] for k in ('passed','comparisons','scope')}
    if (root/'teacher/audit.json').exists():report['teacher']=json.loads((root/'teacher/audit.json').read_text())
    for key,path in [('pool_diagnostic','pool-diagnostic.json'),('value_reranking','pool-diagnostic-value.json'),('online_latency','online-latency.json')]:
        if (root/path).exists():
            data=json.loads((root/path).read_text())
            report[key]={k:v for k,v in data.items() if k not in ('rows','methods')}
    report['large_expansion_allowed']=bool(report['reports'].get('full',{}).get('milestone_passed'))
    report['large_expansion_executed']=False
    transfer=report['comparisons'].get('distilled - control',{})
    report['teacher_transfer_supported']=bool(transfer) and transfer['group_bootstrap_95'][0]>0
    report['expansion_decision']='deferred: teacher transfer has no demonstrated incremental gain'
    atomic_json(root/'summary.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('reports','teacher')},ensure_ascii=False))


if __name__=='__main__':main()
