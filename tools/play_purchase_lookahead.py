"""Play one real-life arena episode with a frozen lookahead controller."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backpack_v2.purchase_lookahead import MacroWeights,LookaheadConfig
from backpack_v2.purchase_lookahead_run import repository,worker_setup,worker_game


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args();out=args.output.resolve()
    if ROOT/'output/backpack_v2/stage3_2b' not in out.parents or out.exists():
        raise ValueError('Use a new output file under stage3_2b')
    out.parent.mkdir(parents=True,exist_ok=True)
    weights=MacroWeights.from_record(json.loads(args.weights.read_text())) if args.weights else None
    scenario=repository().scenarios([args.seed],purpose='fitness',panel_size=16)[0]
    worker_setup(args.threads)
    run=worker_game(('macro' if weights else 'pure',scenario,LookaheadConfig(),weights,'fitness',str(out)))
    print(json.dumps({k:run.get(k) for k in ('seed','label','wins','rounds','hearts','reason','wall_s','error')},indent=2))
    return bool(run['error'])


if __name__=='__main__':sys.exit(main())
