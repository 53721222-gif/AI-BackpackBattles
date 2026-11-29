"""Step 3.2: evolve bounded shopping controllers, retain MAP-Elites, then freeze.

Only whole, actual five-heart episodes produce quality. No network training or
layout imitation is performed. All new artifacts stay in stage3_2.
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from backpack_v2.purchase_policy import Genome,EvolutionPolicy,load_archived_buyer,fingerprint
from tools.purchase_baselines import UniformPolicy,BuyFourBaseline
from backpack_v2.purchase_archive import MapElites
from backpack_v2.purchase_pool import OpponentRepository,epoch_of,seed_for
from backpack_v2.purchase_rollout import RolloutConfig,evaluate,run_episode


def write(path,value):
    temporary=path.with_suffix('.writing');temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def brief(evaluation):
    return {key:value for key,value in evaluation.items() if key!='runs'}


def paired_summary(rows,baseline,*,seed=0):
    a={r['seed']:r for r in rows};b={r['seed']:r for r in baseline}
    if a.keys()!=b.keys() or any(r.get('error') for r in rows+baseline):raise ValueError('Incomplete paired validation')
    differences=[a[s]['wins']-b[s]['wins'] for s in sorted(a)];rng=random.Random(seed)
    means=sorted(statistics.mean(rng.choices(differences,k=len(differences))) for _ in range(4000))
    return dict(n=len(differences),mean_wins=statistics.mean(r['wins'] for r in rows),
        baseline_mean_wins=statistics.mean(r['wins'] for r in baseline),paired_delta=statistics.mean(differences),
        paired_seed_bootstrap_95=[means[100],means[3899]],
        ten_win_rate=statistics.mean(r['wins']>=10 for r in rows),
        mean_rounds=statistics.mean(r['rounds'] for r in rows),
        cores=dict(Counter(r['niche_evidence']['core'] for r in rows)),
        damage_families=dict(Counter(r['niche_evidence']['family'] for r in rows)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='output/backpack_v2/stage3_2/prototype-v1')
    parser.add_argument('--seed',type=int,default=20261121)
    parser.add_argument('--generations',type=int,default=3)
    parser.add_argument('--initial',type=int,default=12)
    parser.add_argument('--offspring',type=int,default=8)
    parser.add_argument('--fitness-runs',type=int,default=4)
    parser.add_argument('--validation-runs',type=int,default=16)
    parser.add_argument('--placement-budget',type=float,default=.6)
    parser.add_argument('--max-actions',type=int,default=12)
    parser.add_argument('--exclude-confirmation-from',nargs='*',default=[])
    args=parser.parse_args()
    out=(ROOT/args.output).resolve();allowed=(ROOT/'output/backpack_v2/stage3_2').resolve()
    if allowed not in out.parents:raise ValueError('Outputs must use an independent stage3_2 subdirectory')
    if out.exists():raise FileExistsError('Refusing to overwrite an existing purchase experiment')
    if min(args.generations,args.initial,args.offspring,args.fitness_runs,args.validation_runs)<=0:raise ValueError('Empty experiment')
    out.mkdir(parents=True);(out/'evaluations').mkdir();(out/'confirmation').mkdir()
    config=RolloutConfig(max_actions=args.max_actions,placement_budget_s=args.placement_budget)
    import torch
    from backpack_v2.solver import load_solver_context
    from backpack_v2.shop_solver import prepare_shop_solver
    torch.set_num_threads(1);started=time.monotonic()
    ctx=load_solver_context(surrogate_ckpt=ROOT/'output/backpack_v2/checkpoints/surrogate_v4_best.pt',
        policy_ckpt=ROOT/'output/backpack_v2/checkpoints/policy_v4.pt',device='cpu',n_threads=4,allow_missing=False)
    prepare_shop_solver()
    repository=OpponentRepository(json.loads((ROOT/'output/backpack_v2/late119b/frozen/search-train.json').read_text()))
    excluded_ids=set()
    for directory in args.exclude_confirmation_from:
        for path in (ROOT/directory/'confirmation').glob('*.json'):
            excluded_ids.update(turn['opponent'] for turn in json.loads(path.read_text()).get('turns',[]))
    repository.exclude_confirmation_ids(excluded_ids)
    write(out/'protocol.json',dict(arguments=vars(args),config=vars(config),
        objective='actual terminal total wins under five-heart death and 18-round cap',
        network_training=False,imitation=False,item_or_build_name_rules=False,step3_3=False,
        confirmation_used_for_selection=False,created_utc=datetime.now(timezone.utc).isoformat()))
    write(out/'partitions.json',repository.report())
    rng=random.Random(args.seed);archive=None;lineage=[];generations=[];evaluated=[];all_errors=[]
    fitness_seeds=[seed_for('fitness-shop',args.seed,i) for i in range(args.fitness_runs)]
    for generation in range(args.generations):
        scenarios=repository.scenarios(fitness_seeds,purpose='fitness')
        epoch=epoch_of(scenarios);fresh=MapElites(epoch)
        write(out/f'opponents-generation-{generation}.json',[s.to_record() for s in scenarios])
        previous=archive
        # Every surviving policy is replayed under the same new historical
        # opponent snapshot before new children compete. Old scores never mix.
        candidates=[]
        if previous is not None:
            candidates.extend((elite.genome,'reevaluate',[]) for elite in previous.cells.values())
        for _ in range(args.initial if previous is None else args.offspring):
            if previous is None or rng.random()<.2:
                genome=Genome.random(rng);origin='random_restart';parents=[]
            else:
                a,b=previous.parent(rng),previous.parent(rng)
                genome=a.offspring(b,rng);origin='crossover_mutation';parents=[a.identifier,b.identifier]
            candidates.append((genome,origin,parents))
        seen=set()
        for index,(genome,origin,parents) in enumerate(candidates):
            if genome.identifier in seen:continue
            seen.add(genome.identifier)
            result=evaluate(genome,scenarios,ctx=ctx,config=config)
            result.update(genome=genome.to_record(),generation=generation,origin=origin,parents=parents)
            write(out/'evaluations'/f'g{generation}-{genome.identifier}.json',result)
            evaluated.append(brief(result));lineage.append(dict(generation=generation,genome=genome.identifier,origin=origin,parents=parents))
            if result['errors']:all_errors.extend(result['errors'])
            else:fresh.insert(genome,result)
            print('generation',generation,'candidate',index+1,'/',len(candidates),genome.identifier,
                'wins',result.get('quality'),'niche',result.get('niche'),'errors',len(result['errors']),flush=True)
            write(out/'progress.json',dict(generation=generation,evaluations=len(evaluated),niches=len(fresh.cells),
                champion_quality=fresh.champion().quality if fresh.cells else None,errors=all_errors))
        if not fresh.cells:raise RuntimeError('No completely evaluated policies; inspect recorded environment failures')
        archive=fresh
        generations.append(dict(generation=generation,epoch=epoch,cells=len(archive.cells),
            champion=archive.champion().genome.identifier,champion_quality=archive.champion().quality,
            cores=len({k[0] for k in archive.cells}),damage_families=sorted({k[1] for k in archive.cells})))
        write(out/f'archive-generation-{generation}.json',dict(epoch=epoch,cells=archive.records()))
        # Old AI boards are opponents only. No Policy/Surrogate training set,
        # target labels, or training invocation is produced here.
        for elite in archive.cells.values():
            for run in elite.evaluation['runs']:repository.add_completed_training_run(run,elite.genome.identifier,generation)
        write(out/'history-pool.json',repository.report())
    # Freeze selection before opening the internal confirmation opponent role.
    deploy_cells=archive.records()
    for cell in deploy_cells:cell['evaluation']=brief(cell['evaluation'])
    frozen=dict(epoch=archive.epoch,cells=deploy_cells,champion=archive.champion().genome.to_record(),
        deployment='sample one archived niche per game for exploration; champion mode also available',
        objective='actual_total_wins',lineage=lineage)
    write(out/'frozen-archive.json',frozen)
    archive_sha=hashlib.sha256((out/'frozen-archive.json').read_bytes()).hexdigest()
    confirmation_seeds=[seed_for('confirmation-shop',args.seed,i) for i in range(args.validation_runs)]
    scenarios=repository.scenarios(confirmation_seeds,purpose='confirmation')
    write(out/'confirmation-opponents.json',[s.to_record() for s in scenarios])
    policies=dict(uniform=lambda s:UniformPolicy(),random_buy4=lambda s:BuyFourBaseline(),
        champion=lambda s:load_archived_buyer(out/'frozen-archive.json',run_seed=s.seed,mode='champion'),
        portfolio=lambda s:load_archived_buyer(out/'frozen-archive.json',run_seed=s.seed,mode='portfolio'))
    validation={}
    for label,factory in policies.items():
        runs=[]
        for scenario in scenarios:
            policy=factory(scenario);run=run_episode(policy,scenario,ctx=ctx,config=config,purpose='confirmation')
            if isinstance(policy,EvolutionPolicy):run['genome']=policy.genome.identifier
            runs.append(run);write(out/'confirmation'/f'{label}-{scenario.seed}.json',run)
            print('confirmation',label,scenario.seed,'wins',run.get('wins'),'rounds',run.get('rounds'),'error',bool(run['error']),flush=True)
        validation[label]=runs
    assert hashlib.sha256((out/'frozen-archive.json').read_bytes()).hexdigest()==archive_sha
    errors=[dict(policy=label,seed=r['seed'],error=r['error']) for label,runs in validation.items() for r in runs if r['error']]
    summary=dict(generations=generations,evaluations=len(evaluated),evolution_errors=all_errors,confirmation_errors=errors,
        training_games=sum(len(json.loads(path.read_text())['runs']) for path in (out/'evaluations').glob('*.json')),
        frozen_archive_sha256=archive_sha,wall_s=time.monotonic()-started,
        network_training=False,step3_3=False,confirmation_used_for_selection=False)
    if not errors:
        summary['paired_vs_random_buy4']={label:paired_summary(rows,validation['random_buy4'],seed=args.seed)
            for label,rows in validation.items()}
    summary['evolution_history_actual_fights']=sum(
        turn['opponent_source']=='past_policy' for path in (out/'evaluations').glob('*.json')
        for run in json.loads(path.read_text())['runs'] for turn in run.get('turns',[]))
    summary['evolution_history_search_uses']=sum(
        turn['search_sources'].count('past_policy') for path in (out/'evaluations').glob('*.json')
        for run in json.loads(path.read_text())['runs'] for turn in run.get('turns',[]))
    write(out/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return bool(errors or all_errors)


if __name__=='__main__':sys.exit(main())
