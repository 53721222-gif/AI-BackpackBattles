"""Play the frozen two-stage buying prototype; no training or history updates."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,required=True);parser.add_argument('--tier',type=int,choices=range(1,6),default=1)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    out=args.output.resolve();allowed=ROOT/'output/backpack_v2/stage3_2c_2'
    if allowed not in out.parents:parser.error('New output must stay inside stage3_2c_2/')
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    from backpack_v2.ranked_pool import repository
    from backpack_v2.purchase_fast import FastBuyingConfig
    from backpack_v2.purchase_fast_run import worker_setup,worker_fast
    repo=repository(json.loads((ROOT/f'output/backpack_v2/stage3_2c_1/ranked-pools/tier-{args.tier}.json').read_text()),args.tier)
    scenario=repo.scenarios([args.seed],purpose='fitness',panel_size=16,history_fraction=0)[0]
    worker_setup(2);run=worker_fast((scenario,FastBuyingConfig(),'fitness',str(out)))
    print(json.dumps({k:run.get(k) for k in ('wins','rounds','fusion_successes','fusion_two','fusion_three_plus','wall_s','error')},ensure_ascii=False,indent=2))
    return int(bool(run['error']))
if __name__=='__main__':raise SystemExit(main())
