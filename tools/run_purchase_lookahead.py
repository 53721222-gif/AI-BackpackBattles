"""Step 3.2b staged experiments; all outputs are new and immutable by default."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import random
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backpack_v2.purchase_lookahead import MacroWeights,LookaheadConfig
from backpack_v2.purchase_lookahead_run import repository,saved_confirmation,expand_panels,worker_setup,worker_game
from backpack_v2.purchase_pool import seed_for,epoch_of
from backpack_v2.purchase_archive import MapElites


def write(path,data):
    tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def collect(executor,jobs,out):
    records=[]
    for future in as_completed({executor.submit(worker_game,job):job for job in jobs}):
        run=future.result();records.append(run)
        print(run['label'],run['seed'],'wins',run.get('wins'),'round',run.get('rounds'),
              'seconds',round(run['wall_s'],2),'error',bool(run['error']),flush=True)
        write(out/'progress.json',dict(completed=len(records),jobs=len(jobs),
            errors=[dict(seed=r['seed'],error=r['error']) for r in records if r['error']]))
    return records


def summary(rows,baseline):
    from tools.run_purchase_ai import paired_summary
    result=paired_summary(rows,baseline,seed=3202)
    result.update(max_round=max(r['rounds'] for r in rows),mean_wall_s=statistics.mean(r['wall_s'] for r in rows),
        preview_errors=sum(len(r.get('preview_errors',[])) for r in rows))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--phase',choices=('pilot','pure','evolve','champion','compare'),default='pilot')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--count',type=int,default=2)
    parser.add_argument('--quick',type=float,default=.25)
    parser.add_argument('--final',type=float,default=3.)
    parser.add_argument('--max-actions',type=int,default=12)
    parser.add_argument('--fitness-runs',type=int,default=8)
    parser.add_argument('--weights',type=Path)
    args=parser.parse_args()
    if args.phase in ('champion','compare') and args.weights is None:parser.error('champion confirmation requires frozen --weights')
    if min(args.workers,args.threads,args.fitness_runs,args.max_actions,args.count)<=0:parser.error('Empty experiment')
    out=(ROOT/args.output).resolve();allowed=ROOT/'output/backpack_v2/stage3_2b'
    if allowed not in out.parents or out.exists():raise ValueError('A new stage3_2b subdirectory is required')
    out.mkdir(parents=True);(out/'runs').mkdir()
    sources=['backpack_v2/purchase_potential.py','backpack_v2/purchase_recipe_preview.py',
             'backpack_v2/purchase_lookahead.py','backpack_v2/purchase_lookahead_run.py',
             'backpack_v2/shop_scripts.py','tools/run_purchase_lookahead.py']
    source_hashes={}
    for name in sources:
        data=(ROOT/name).read_bytes();target=out/'implementation'/name
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        source_hashes[name]=hashlib.sha256(data).hexdigest()
    write(out/'implementation-sha256.json',source_hashes)
    config=LookaheadConfig(quick_budget_s=args.quick,final_budget_s=args.final,max_actions=args.max_actions)
    repo=repository();scenarios=expand_panels(repo,saved_confirmation(repo))
    write(out/'protocol.json',dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},config=vars(config),
        objective='actual terminal total wins under original life rules',
        confirmation_source='exact saved Step3.2 24 shop seeds and actual opponents; saved searches extended to 16 distinct search-only opponents',
        shared_final_placement=True,preview_hidden_rng_resampled=True,network_training=False,step3_3=False,
        created_utc=datetime.now(timezone.utc).isoformat()))
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),
                             initializer=worker_setup,initargs=(args.threads,)) as executor:
        if args.phase in ('pilot','pure','champion','compare'):
            if args.phase=='pilot':
                scenarios=repo.scenarios([seed_for('lookahead-pilot',i) for i in range(args.count)],purpose='fitness',panel_size=16)
                labels=['pure']
            elif args.phase=='pure':labels=['random_buy4','old_champion','pure']
            elif args.phase=='compare':labels=['random_buy4','old_champion','pure','macro']
            else:labels=['macro']
            weights=MacroWeights.from_record(json.loads(args.weights.read_text())) if args.weights else MacroWeights.initial()
            if args.phase in ('champion','compare'):write(out/'frozen-weights.json',weights.to_record())
            jobs=[(label,s,config,weights if label=='macro' else None,'fitness' if args.phase=='pilot' else 'confirmation',
                   str(out/'runs'/f'{label}-{s.seed}.json')) for s in scenarios for label in labels]
            write(out/'opponents.json',[s.to_record() for s in scenarios]);runs=collect(executor,jobs,out)
            errors=[dict(seed=r['seed'],error=r['error']) for r in runs if r['error']]
            result=dict(wall_s=time.monotonic()-start,errors=errors,runs=len(runs),
                summary={label:dict(mean_wins=statistics.mean(r['wins'] for r in runs if r['label']==label),
                    max_round=max(r['rounds'] for r in runs if r['label']==label),mean_wall_s=statistics.mean(r['wall_s'] for r in runs if r['label']==label))
                    for label in labels} if not errors else {})
            if not errors and args.phase in ('pure','compare'):
                baseline=[r for r in runs if r['label']=='random_buy4']
                result['paired']={label:summary([r for r in runs if r['label']==label],baseline) for label in labels}
            write(out/'summary.json',result);print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
            return bool(errors)
        # Small macro evolution. Eight shopping seeds and sixteen common-random
        # fights per decision replace the old four-seed/one-opponent signal.
        seeds=[seed_for('macro-fitness',3202,i) for i in range(args.fitness_runs)]
        rng=random.Random(3202);archive=None;history=[]
        candidates=[MacroWeights.pure(),MacroWeights.initial()]
        candidates += [MacroWeights.initial().child(MacroWeights.initial(),rng) for _ in range(2)]
        for generation in range(2):
            scenarios=repo.scenarios(seeds,purpose='fitness',panel_size=16);epoch=epoch_of(scenarios);fresh=MapElites(epoch)
            write(out/f'opponents-generation-{generation}.json',[s.to_record() for s in scenarios])
            if archive:
                previous=[e.genome for e in archive.cells.values()]
                # Keep controls in every new opponent epoch, so an old score
                # cannot accidentally make a weaker policy the new champion.
                candidates=previous+[MacroWeights.pure(),MacroWeights.initial()]+[
                    archive.parent(rng).child(archive.parent(rng),rng) for _ in range(4)]
            candidates=list({w.identifier:w for w in candidates}.values())
            generation_dir=out/f'generation-{generation}';generation_dir.mkdir();jobs=[]
            for weights in candidates:
                target=out/f'g{generation}-{weights.identifier}';target.mkdir()
                jobs.extend(('macro',s,config,weights,'fitness',str(target/f'run-{s.seed}.json')) for s in scenarios)
            completed=collect(executor,jobs,generation_dir)
            for weights in candidates:
                target=out/f'g{generation}-{weights.identifier}'
                runs=[run for run in completed if run['weights']==weights.identifier]
                if len(runs)!=len(scenarios):raise AssertionError('Incomplete macro cohort')
                errors=[r['error'] for r in runs if r['error']]
                if errors:write(target/'errors.json',errors);raise RuntimeError('Macro evaluation did not complete; see recorded failures')
                counts=Counter((r['niche_evidence']['core'],r['niche_evidence']['family']) for r in runs)
                evaluation=dict(epoch=epoch,quality=statistics.mean(r['wins'] for r in runs),niche=list(min(counts,key=lambda k:(-counts[k],k))),
                    errors=[],all_terminal=True,runs=runs)
                fresh.insert(weights,evaluation);write(target/'evaluation.json',dict(evaluation,weights=weights.to_record()))
                history.append(dict(generation=generation,weights=weights.identifier,quality=evaluation['quality'],niche=evaluation['niche']))
                print('macro',generation,weights.identifier,evaluation['quality'],evaluation['niche'],flush=True)
            archive=fresh;write(out/f'archive-{generation}.json',dict(epoch=epoch,cells=archive.records()))
            for elite in archive.cells.values():
                for run in elite.evaluation['runs']:repo.add_completed_training_run(run,elite.genome.identifier,generation)
        write(out/'champion.json',archive.champion().genome.to_record())
        write(out/'history-opponents.json',repo.history_record())
        write(out/'summary.json',dict(wall_s=time.monotonic()-start,evaluations=history,
            champion=archive.champion().genome.to_record(),niches=len(archive.cells),
            confirmation_used_for_selection=False,network_training=False,step3_3=False))
    return 0


if __name__=='__main__':sys.exit(main())
