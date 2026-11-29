"""Audit real-life episodes and compare frozen purchasing controllers."""
from collections import Counter
import argparse
import json
from pathlib import Path
import statistics
import math
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backpack_v2.purchase_lookahead_run import repository,saved_confirmation
from backpack_v2.purchase_pool import seed_for
from backpack_v2.run_rules import RunProgress,settle_battle
from tools.run_purchase_ai import paired_summary


def audit(run,scenario):
    if run.get('error') or not run.get('terminated'):
        raise ValueError('A failed or unfinished game cannot enter acceptance')
    if run['seed']!=scenario.seed:raise AssertionError('Wrong shopping seed')
    turns=run['turns'];last=None
    for i,turn in enumerate(turns):
        before=RunProgress(**turn['before']);combat=turn['combat']
        assert before.round==i+1 and not before.terminated
        assert before.hearts>0 and before.wins+before.losses==i
        if last:
            for key in ('round','wins','losses','hearts','survival','subclass_heart_granted','survival_heart_granted'):
                assert getattr(before,key)==getattr(last,key),(key,before,last)
        assert turn['opponent']==scenario.actual[i].identifier
        assert turn['opponent_group']==scenario.actual[i].group
        assert turn['search_opponents']==[o.identifier for o in scenario.search[i]]
        assert scenario.actual[i].group not in {o.group for o in scenario.search[i]}
        assert combat['live_deferred'] and combat['seed']==seed_for('battle',scenario.seed,i+1)
        for decision in turn['decisions']:
            if 'scalars' not in decision:continue
            assert len(decision['scalars'])==4
            assert decision['scalars'][:3]==[i+1,before.wins,before.hearts]
            assert decision['scalars'][3]>=0
            assert decision['native_fights']>=16
            for candidate in decision['candidates']:
                assert math.isfinite(candidate['value'])
                assert all(math.isfinite(v) for v in candidate['features'].values())
                assert 0<=candidate['score']['wr']<=1
        last,reward,_=settle_battle(before,combat['won'])
        assert reward==int(combat['won'])
        assert combat['hearts_after']==last.hearts and combat['wins_after']==last.wins
        assert combat['terminated']==last.terminated
    assert last is not None and last.terminated
    assert run['rounds']==len(turns)==last.rounds_played<=18
    assert run['wins']==run['reward']==run['score']==last.wins
    assert run['hearts']==last.hearts and run['reason']==last.termination_reason
    return len(turns)


def load_runs(directory):
    return [json.loads(p.read_text()) for p in sorted((directory/'runs').glob('*.json'))]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--baselines',type=Path,required=True)
    parser.add_argument('--champion',type=Path,required=True)
    parser.add_argument('--evolution',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();allowed=ROOT/'output/backpack_v2/stage3_2b'
    if allowed not in args.output.resolve().parents:raise ValueError('Output must stay in stage3_2b')
    repo=repository();saved=saved_confirmation(repo);seedset={s.seed for s in saved}
    # Read the exact recorded search extension rather than reconstruct a later
    # historical epoch. The confirmation actual opponents remain unchanged.
    recorded=json.loads((args.baselines/'opponents.json').read_text())
    mapping={o.identifier:o for roles in repo.human.values() for rows in roles.values() for o in rows}
    mapping.update({o.identifier:o for rows in repo.past.values() for o in rows})
    from backpack_v2.purchase_pool import Scenario
    scenarios={r['seed']:Scenario(r['seed'],tuple(mapping[k] for k in r['actual']),
        tuple(tuple(mapping[k] for k in p) for p in r['search'])) for r in recorded}
    assert {s.seed:[o.identifier for o in s.actual] for s in saved}=={
        s.seed:[o.identifier for o in s.actual] for s in scenarios.values()}
    assert json.loads((args.champion/'opponents.json').read_text())==recorded
    rows=load_runs(args.baselines)
    if args.champion.resolve()!=args.baselines.resolve():rows+=load_runs(args.champion)
    grouped={label:[r for r in rows if r['label']==label] for label in ('random_buy4','old_champion','pure','macro')}
    for label,runs in grouped.items():
        assert len(runs)==24 and {r['seed'] for r in runs}==seedset,label
    frozen=json.loads((args.champion/'frozen-weights.json').read_text())
    assert frozen==json.loads((args.evolution/'champion.json').read_text())
    assert all(r['weights']==frozen['identifier'] for r in grouped['macro'])
    fights=sum(audit(r,scenarios[r['seed']]) for r in rows)
    result=dict(objective='actual_total_wins',n=24,actual_fights=fights,errors=0,
                life_rule_audit=True,common_opponent_seed_audit=True,methods={},paired={})
    for label,runs in grouped.items():
        decisions=[d for r in runs for t in r['turns'] for d in t['decisions']]
        actions=Counter(a['type'] for d in decisions for a in d['actions'])
        timed=[d for d in decisions if 'wall_s' in d]
        # Timing includes candidate placement and all native race overhead.
        quick=[p['meta']['wall_s'] for d in decisions for p in d.get('candidates',[]) if 'wall_s' in p['meta']]
        result['methods'][label]=dict(mean_wins=statistics.mean(r['wins'] for r in runs),
            wins_by_seed={str(r['seed']):r['wins'] for r in runs},
            max_round=max(r['rounds'] for r in runs),mean_rounds=statistics.mean(r['rounds'] for r in runs),
            ten_win_rate=sum(r['wins']>=10 for r in runs)/len(runs),
            reached_r8=sum(r['rounds']>=8 for r in runs),reached_r12=sum(r['rounds']>=12 for r in runs),
            reached_r16=sum(r['rounds']>=16 for r in runs),
            mean_wall_s=statistics.mean(r['wall_s'] for r in runs),
            mean_decision_s=statistics.mean(d['wall_s'] for d in timed) if timed else None,
            mean_decisions_per_round=len(decisions)/sum(len(r['turns']) for r in runs),
            cores=dict(Counter(r['niche_evidence']['core'] for r in runs)),
            families=dict(Counter(r['niche_evidence']['family'] for r in runs)),
            actions=dict(actions),preview_errors=sum(len(r.get('preview_errors',[])) for r in runs),
            mean_quick_candidate_s=statistics.mean(quick) if quick else None,
            native_preview_fights=sum(d.get('native_fights',0) for d in decisions))
    for label,baseline in [('pure','random_buy4'),('pure','old_champion'),('macro','random_buy4'),('macro','old_champion'),('macro','pure')]:
        result['paired'][f'{label}_vs_{baseline}']=paired_summary(grouped[label],grouped[baseline],seed=3202)
    summary=json.loads((args.evolution/'summary.json').read_text())
    result['evolution']={k:v for k,v in summary.items() if k not in ('champion','evaluations')}
    result['evolution']['evaluated_parameter_sets']=len({e['weights'] for e in summary['evaluations']})
    result['evolution']['policy_evaluations']=len(summary['evaluations'])
    archives=sorted(args.evolution.glob('archive-*.json'));final=json.loads(archives[-1].read_text())
    result['ecology']=dict(niches=len(final['cells']),
        core_equipment=sorted({c['niche'][0] for c in final['cells']}),
        source_families=sorted({c['niche'][1] for c in final['cells']}),
        criterion='policy modal phenotype; quality is full-eight-game mean wins, separate from deployed champion')
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('paired','methods')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
