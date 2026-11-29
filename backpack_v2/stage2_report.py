"""Offline audit of the frozen stage-2 study; no proposals, training or selection."""
from collections import Counter
from pathlib import Path

from backpack_ai.budget import schedule
from backpack_ai.joint_benchmark import seeded
from backpack_ai.provenance import atomic_json,digest
from backpack_v2.gems import battle_key
from backpack_v2.semantics import get_catalog
from backpack_v2.stage0_diagnose import panels,evaluate
from backpack_v2.stage2_evaluate import ROOT,OUT,read,hashes,summarize


def snake_pool_comparison(rows,case):
    pool,_=panels(case['input'],'confirmation')
    excluded={o['group'] for o in pool[:3]}
    plan=schedule([o for o in pool if o['group'] not in excluded],128,seeded('stage2-confirm',case['id']))
    output=[]
    for row in rows:
        folder=OUT/('exam' if row['seed']==17 else 'exam-repeats')/case['id']/str(row['seed'])
        audit=read(folder/'resource-audit.json')
        by_id={c['id']:c for c in audit['candidates']}
        boards=[row['boards']['resource']];details=[dict(kind='returned')];seen={battle_key(boards[0],get_catalog())}
        for qualified in row['recall']['resource']['qualified']:
            if qualified['dynamic']['passes']<1:continue
            candidate=by_id[qualified['id']]
            key=battle_key(candidate['board'],get_catalog())
            if key in seen:continue
            seen.add(key);boards.append(candidate['board'])
            details.append({k:candidate[k] for k in ('id','origin','status','selected','eval_count')})
        scores=evaluate(boards,plan,threads=4,live=True)
        assert scores[0]['outcomes']==row['outcomes']['resource']
        output.append(dict(seed=row['seed'],results=[dict(detail,**score) for detail,score in zip(details,scores,strict=True)],
                           meaning='All fixed full-geometry candidates with an observed wish are remeasured. No offline winner is fed back into the solver.'))
    return output


def report():
    frozen=read(OUT/'development-freeze.json')
    if hashes()!=frozen['source_hashes']:raise ValueError('Implementation or inputs changed after freezing')
    dev=read(OUT/'development/rows.json');exam=read(OUT/'exam/rows.json');repeats=read(OUT/'exam-repeats/rows.json')
    assert len(dev)==96 and len({r['group'] for r in dev})==96 and len(exam)==10 and len(repeats)==2
    exposed=set(frozen['first_budget_attempt_started_groups'])
    fresh=[r for r in dev if r['name'] not in exposed]
    case=read(ROOT/'output/backpack_v2/stage0/exam.json')['cases'][0]
    snake=[r for r in exam+repeats if r['name']==case['id']]
    snake.sort(key=lambda r:r['seed'])
    allrows=dev+exam+repeats
    derived_winners=[];ancestry_unknown=[];statuses=Counter();invalid=0
    for role,rows in [('exam',exam),('exam-repeats',repeats),('development',dev)]:
        for row in rows:
            folder=OUT/role/row['name']/str(row['seed'])
            saved=read(folder/'resource-solve.json')
            key=battle_key(row['boards']['resource'],get_catalog())
            matches=[t for t in saved['trace'] if battle_key(t['board'],get_catalog())==key]
            derived=any(t['board'].get('_resource_repaired') for t in matches)
            if role!='development':
                audit=read(folder/'resource-audit.json')
                derived=bool(audit['candidates'][audit['winner_id']]['board'].get('_resource_repaired'))
            elif not matches and row['stats']['resource']['resource_evaluated']>0:
                ancestry_unknown.append(dict(name=row['name'],origin=row['stats']['resource']['origin'],
                     reason='Existing return_trace excludes final gem-polish candidates; no inferred ancestry assigned'))
            if derived:derived_winners.append(dict(role=role,name=row['name'],seed=row['seed'],origin=row['stats']['resource']['origin']))
            if role!='development':
                statuses.update(c['status'] for c in audit['candidates'] if c['origin']=='resource_joint')
                invalid+=len(row['recall']['resource']['invalid'])+len(row['recall']['control']['invalid'])
    summary=summarize(dev);fresh_summary=summarize(fresh)
    snake_summary=[dict(seed=r['seed'],pool_complete=r['recall']['resource']['mechanism_recalled'],
                        returned_complete=r['recall']['resource']['returned_geometry']['passed'],
                        resource_trigger_passes=r['recall']['resource']['returned_dynamic']['passes'],
                        control_trigger_passes=r['recall']['control']['returned_dynamic']['passes']) for r in snake]
    gates=dict(late_significant=summary['R16-18']['paired_delta']['ci95'][0]>0,
               fresh_late_significant=fresh_summary['R16-18']['paired_delta']['ci95'][0]>0,
               early_nonregression=summary['R1-12']['paired_delta']['ci95'][0]>=0,
               within_budget=all(r['stats'][a]['wall_s']<=28 for r in allrows for a in ('control','resource')),
               snake_complete_and_triggered=all(r['returned_complete'] and r['resource_trigger_passes']>=2 for r in snake_summary))
    early=[r for r in dev if r['round']<=12]
    facts=dict(development=summary,fresh_development=fresh_summary,fresh_inventories=len(fresh),
        exam=summarize(exam),snake=snake_summary,snake_pool_comparison=snake_pool_comparison(snake,case),
        known_repaired_ancestry_winners=derived_winners,ancestry_unknown=ancestry_unknown,
        exam_new_candidate_statuses=dict(statuses),invalid_exam_proposals=invalid,
        total_timed_solves=2*len(allrows),gates=gates,promoted=all(gates.values()),
        timing_max={a:max(r['stats'][a]['wall_s'] for r in allrows) for a in ('control','resource')},
        early=dict(inventories=len(early),diagnostic_fights=sum(r['stats']['resource']['resource_repair']['diagnostic_fights'] for r in early),
                   offered=sum(r['stats']['resource']['resource_repair']['offered'] for r in early),
                   identical_boards=sum(battle_key(r['boards']['control'],get_catalog())==battle_key(r['boards']['resource'],get_catalog()) for r in early),
                   identical_outcomes=sum(r['outcomes']['control']==r['outcomes']['resource'] for r in early)),
        note='Final-budget study only. Earlier budget-debugging artifacts are excluded. Fresh slice excludes every game started in that attempt. No formal holdout, new training, or offline candidate injection.')
    atomic_json(OUT/'facts.json',facts)
    print('Gates:',gates,'promoted:',facts['promoted'],flush=True)
    return facts


if __name__=='__main__':report()
