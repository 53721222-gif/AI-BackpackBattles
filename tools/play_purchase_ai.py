"""Replay a frozen buyer for complete real-life games, without evolution."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',required=True)
    parser.add_argument('--mode',choices=('champion','portfolio'),default='portfolio')
    parser.add_argument('--seed',type=int,default=1234)
    parser.add_argument('--episodes',type=int,default=1)
    parser.add_argument('--output',default='output/backpack_v2/stage3_2/replay-v1')
    parser.add_argument('--placement-budget',type=float,default=.6)
    args=parser.parse_args()
    out=(ROOT/args.output).resolve();allowed=(ROOT/'output/backpack_v2/stage3_2').resolve()
    if allowed not in out.parents:raise ValueError('Replay outputs must stay in stage3_2')
    if out.exists():raise FileExistsError('Refusing to overwrite replay results')
    if args.episodes<=0:raise ValueError('Episode count must be positive')
    out.mkdir(parents=True)
    import torch
    from backpack_v2.solver import load_solver_context
    from backpack_v2.shop_solver import prepare_shop_solver
    from backpack_v2.purchase_policy import load_archived_buyer
    from backpack_v2.purchase_pool import OpponentRepository
    from backpack_v2.purchase_rollout import run_episode,RolloutConfig
    torch.set_num_threads(1)
    ctx=load_solver_context(surrogate_ckpt=ROOT/'output/backpack_v2/checkpoints/surrogate_v4_best.pt',
        policy_ckpt=ROOT/'output/backpack_v2/checkpoints/policy_v4.pt',device='cpu',n_threads=4,allow_missing=False)
    prepare_shop_solver()
    repository=OpponentRepository(json.loads((ROOT/'output/backpack_v2/late119b/frozen/search-train.json').read_text()))
    rows=[]
    for scenario in repository.scenarios(range(args.seed,args.seed+args.episodes),purpose='confirmation'):
        policy=load_archived_buyer(ROOT/args.archive,run_seed=scenario.seed,mode=args.mode)
        row=run_episode(policy,scenario,ctx=ctx,config=RolloutConfig(placement_budget_s=args.placement_budget),purpose='replay')
        row.update(genome=policy.genome.identifier,mode=args.mode)
        rows.append(row);(out/f'run-{scenario.seed}.json').write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n')
        print(scenario.seed,row.get('wins'),row.get('rounds'),row.get('reason'),bool(row['error']),flush=True)
    return any(row['error'] for row in rows)


if __name__=='__main__':sys.exit(main())
