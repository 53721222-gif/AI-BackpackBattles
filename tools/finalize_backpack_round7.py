"""Audit completed experiments and select a reviewable Round 7 artifact.

Selection does not overwrite any historical checkpoint or evaluate formal test.
"""
import collections
import hashlib
import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backpack_ai.provenance import atomic_json,fingerprints,inventory
from backpack_ai.stage4 import sources
from backpack_ai.combat_evaluation import bootstrap_mean


def rate(row):return next(r['win_rate'] for r in row['results'] if r['layout']['method']=='ai_search')


def comparison(a,b):
    if len(a)!=len(b) or any((x['name'],x['group'])!=(y['name'],y['group']) for x,y in zip(a,b)):
        raise ValueError('unpaired inventory groups')
    if len({x['group'] for x in a})!=len(a):raise ValueError('aggregate repeated groups before bootstrapping')
    delta=[rate(x)-rate(y) for x,y in zip(a,b)]
    return {'states':len(delta),'difference':sum(delta)/len(delta),'group_bootstrap_95':bootstrap_mean(delta)}


def main():
    from tools.round7_source_guard import verify_current_sources
    complete_source_digest=verify_current_sources()
    import torch
    from engine.data import load_items
    from backpack_ai.board import validate_layout
    from backpack_ai.prefix_teacher import audit
    root=Path('output/backpack_ai/round7');m,_=sources('output/backpack_ai/round5/experiment')
    decision=json.loads((root/'decision.json').read_text())
    reports={g:json.loads((root/f'development-{g}-128.json').read_text()) for g in ('baseline','control','prefix')}
    experiment_fp=reports['baseline']['config']['fingerprints'];release_fp=fingerprints()
    if any(experiment_fp[k]!=release_fp[k] for k in ('items','rules','search','oracle')):
        raise ValueError('finalization requires the same battle rules and search as the locked experiment')
    db=load_items();stocks={s['name']:s for s in m['states'] if s['split']=='development'};checked=0
    baseline_cfg=reports['baseline']['config']
    protocol_keys=('seed','seconds','fights','split_digest','inventory_workers','combat_workers_per_inventory','protocol','opponent_digest')
    for report in reports.values():
        if report['states']!=128 or report['role']!='development':raise ValueError('incomplete development report')
        cfg=report['config']
        if any(cfg[k]!=baseline_cfg[k] for k in protocol_keys):raise ValueError('unmatched experiment protocol')
        if cfg['inventory_workers']!=4 or cfg['combat_workers_per_inventory']!=1 or cfg['fights']!=128:
            raise ValueError('unmatched worker/fight protocol')
        for row in report['rows']:
            for result in row['results']:
                layout=result['layout']
                if result['fights']!=128 or len(result['outcomes'])!=128 or sum(result['outcomes'])!=result['wins']:
                    raise ValueError('incomplete or inconsistent independent confirmation')
                if not validate_layout(layout['items'],db).valid:raise ValueError('illegal output')
                if inventory(layout['items']+layout.get('storage',[]))!=inventory(stocks[row['name']]['items']):
                    raise ValueError('changed inventory attributes')
                checked+=1
    humans={row['name']:next(r['outcomes'] for r in row['results'] if r['layout']['method']=='human_reference')
        for row in reports['baseline']['rows']}
    for group in ('control','prefix'):
        for row in reports[group]['rows']:
            actual=next(r['outcomes'] for r in row['results'] if r['layout']['method']=='human_reference')
            if actual!=humans[row['name']]:raise ValueError('unmatched human reference outcomes')
    comparisons={
        'control_minus_baseline':comparison(reports['control']['rows'],reports['baseline']['rows']),
        'prefix_minus_baseline':comparison(reports['prefix']['rows'],reports['baseline']['rows']),
        'prefix_minus_control':comparison(reports['prefix']['rows'],reports['control']['rows'])}
    cohorts={}
    def chess(row):
        return any('ChessPiece' in db[e['id']].get('behavior',{}).get('extends_chain',[]) or
                   any(t in db[e['id']].get('types',[]) for t in ('chess_piece','chesspiece'))
                   for e in stocks[row['name']]['items'])
    for label,test in [(c,lambda r,c=c:r['character']==c) for c in sorted({r['character'] for r in reports['baseline']['rows']})]+[
        ('R1-6',lambda r:r['round']<=6),('R7-12',lambda r:7<=r['round']<=12),('R13-18',lambda r:r['round']>=13),
        ('Mage_with_ChessPiece',lambda r:r['character']=='Mage' and chess(r)),
        ('Mage_without_ChessPiece',lambda r:r['character']=='Mage' and not chess(r))]:
        if not any(test(r) for r in reports['baseline']['rows']):
            cohorts[label]={'states':0};continue
        cohorts[label]={key:comparison([r for r in reports[a]['rows'] if test(r)],
                                      [r for r in reports[b]['rows'] if test(r)])
            for key,a,b in [('prefix_minus_control','prefix','control'),('prefix_minus_baseline','prefix','baseline')]}
    training={}
    for group in ('control','prefix'):
        state=torch.load(root/f'policy-{group}.pt',map_location='cpu',weights_only=False)
        steps=max(int(v['step']) for v in state['optimizer']['state'].values())
        training[group]={'epochs':state['epoch'],'updates':steps,'sampling':state['sampling'],
            'initialization':state['migration']['source_sha256'],'kind':state['kind'],
            'best_validation_nll':state['best_validation'],
            'selected_epoch':min(state['history'],key=lambda h:h['validation'])['epoch'],
            'sample_counts':dict(sum((collections.Counter(h['sample_counts']) for h in state['history']),collections.Counter()))}
    if (training['control']['updates'],training['control']['initialization'])!=(training['prefix']['updates'],training['prefix']['initialization']):
        raise ValueError('unmatched control initialization/update count')
    teacher=audit(root/'prefix-teacher','output/backpack_ai/round5/experiment')
    if not teacher['passed']:raise ValueError('teacher audit failed')
    tm=json.loads((root/'prefix-teacher/manifest.json').read_text())
    accepted_by_class=collections.Counter();prefixes_by_class=collections.Counter();success_by_class=collections.Counter()
    battle_counts=collections.Counter();removed=0;core_omissions={'student':[],'teacher':[]}
    from backpack_ai.lns import Geometry
    from simulator.gd_core_engine import runtime_data
    from backpack_ai.board import is_bag
    geo=Geometry(db,runtime_data())
    for i,s in enumerate(tm['states']):
        row=json.loads((root/'prefix-teacher'/f'state-{i:05d}.json').read_text());c=s['character']
        success_by_class[c]+=row['student_rollouts']
        top=sorted((e for e in s['items'] if not is_bag(db,e['id'])),key=geo.importance,reverse=True)[:3]
        proxy=inventory(top)
        for record in row['records']:
            prefixes_by_class[c]+=1;accepted_by_class[c]+=int(record['accepted']);removed+=bool(record['removed'])
            battle_counts['discovery']+=record['discovery']['combat_calls']
            battle_counts['confirmation']+=record['confirmation']['combat_calls']
            if record['accepted']:
                for label,result in zip(('student','teacher'),record['confirmation']['results']):
                    core_omissions[label].append(sum((inventory(result['layout'].get('storage',[]))&proxy).values()))
    teacher.update(accepted_by_class=dict(accepted_by_class),prefixes_by_class=dict(prefixes_by_class),
        successful_student_rollouts_by_class=dict(success_by_class),
        student_trajectory_success_rate=teacher['student_rollouts']/256,
        battle_counts=dict(battle_counts),prefixes_with_recorded_removals=removed,
        core_omission_proxy_top3_on_accepted_pairs={k:sum(v)/max(1,len(v)) for k,v in core_omissions.items()})
    selected='baseline'
    ctrl=comparisons['control_minus_baseline']
    if ctrl['difference']>0 and ctrl['group_bootstrap_95'][0]>0:selected='control'
    pref=comparisons['prefix_minus_baseline']
    if (decision.get('validation_run') and decision.get('eligible_for_512') and
            pref['difference']>0 and pref['group_bootstrap_95'][0]>0):selected='prefix'
    source=Path('output/backpack_ai/checkpoints/layout-policy-round6-best.pt') if selected=='baseline' else root/f'policy-{selected}.pt'
    checkpoint=root/'layout-policy-round7-best.pt';shutil.copy2(source,checkpoint)
    # This alias records the actually accepted choice, including a legitimate
    # fallback. Never label an unpromoted teacher checkpoint as the winner.
    summary={'schema':1,'passed':True,'formal_test_used':False,'independently_checked_layout_records':checked,
        'delivery_complete_source_digest':complete_source_digest,
        'strength_promotion_passed':bool(decision.get('eligible_for_512')),
        'experiment_fingerprints':experiment_fp,'release_fingerprints':release_fp,
        'split_digest':m['split_digest'],'training':training,'teacher':teacher,'decision':decision,
        'development':{g:{'win_rate':r['methods']['ai_search']['win_rate'],
            'human_win_rate':r['methods']['human_reference']['win_rate'],
            'paired_human':r['paired']['ai_search - human_reference'],'latency':r['latency']} for g,r in reports.items()},
        'comparisons':comparisons,'cohorts':cohorts,
        'selected_policy':{'group':selected,'source':str(source),'path':str(checkpoint),
            'sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()},
        'scope':'paired simulator development comparison; validation has pretraining/old-teacher exposure; formal test sealed'}
    latency=root/'online-latency.json'
    if latency.exists():summary['online_latency']=json.loads(latency.read_text())
    diagnostics={}
    for key,filename in [('storage','storage-diagnostic.json'),('pool','pool-diagnostic-28.json'),
                          ('legacy_value','pool-legacy-value-28.json'),('generation','generation-transfer.json')]:
        path=root/filename
        if path.exists():
            data=json.loads(path.read_text())
            diagnostics[key]={k:v for k,v in data.items() if k not in ('rows','methods')}
    summary['diagnostics']=diagnostics
    atomic_json(root/'final-audit.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k in ('passed','development','comparisons','selected_policy','training')},ensure_ascii=False))


if __name__=='__main__':main()
