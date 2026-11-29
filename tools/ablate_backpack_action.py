"""Separate network-feature and inference-prior effects (opt-in experiment)."""
import argparse
import hashlib
import sys
import math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    from tools.round7_source_guard import verify_current_sources
    verify_current_sources()
    import torch
    from backpack_ai.joint_policy import train_joint
    from backpack_ai.stage4 import evaluate_search,require_gate
    from backpack_ai.provenance import atomic_json
    p=argparse.ArgumentParser();p.add_argument('action',choices=['train','evaluate'])
    p.add_argument('--root',default='output/backpack_ai/round7/action-ablation')
    p.add_argument('--cache',default='output/backpack_ai/round7/prefix-distill.jsonl')
    p.add_argument('--init',default='output/backpack_ai/checkpoints/layout-policy-round6-best.pt')
    p.add_argument('--epochs',type=int,default=4);p.add_argument('--examples',type=int,default=24000)
    p.add_argument('--limit',type=int,default=28);a=p.parse_args()
    require_gate('output/backpack_ai/round7/scorer-gate.json')
    root=Path(a.root);root.mkdir(parents=True,exist_ok=True)
    for variant in ('anchor','action'):
        trained=root/f'{variant}-prior022.pt'
        if a.action=='train':
            completed=torch.load(trained,map_location='cpu',weights_only=False)['epoch'] if trained.exists() else 0
            if completed<a.epochs:
                train_joint(a.cache,trained,epochs=a.epochs-completed,examples_per_epoch=a.examples,seed=829,
                    init_checkpoint=None if completed else a.init,resume=bool(completed),
                    network_variant=variant,manual_prior=.22,teacher_fraction=.25,max_seconds=14400,
                    allow_voluntary_storage=True)
            state=torch.load(trained,map_location='cpu',weights_only=False)
            state['manual_prior']=0.
            state['inference_ablation']={'source_sha256':hashlib.sha256(trained.read_bytes()).hexdigest(),
                'same_weights_and_training':True,'manual_prior':0.}
            torch.save(state,root/f'{variant}-prior0.pt')
        else:
            for prior in ('prior022','prior0'):
                evaluate_search('output/backpack_ai/round5/experiment',root/f'development-{variant}-{prior}-{a.limit}.json',
                    policy=str(root/f'{variant}-{prior}.pt'),workers=4,seconds=30,fights=128,seed=647,limit=a.limit,
                    baseline_report='output/backpack_ai/round7/development-baseline-128.json')
    atomic_json(root/'scope.json',{'network_variants':['anchor','action'],'manual_priors':[0,.22],
        'same_initialization':a.init,'same_updates_requested':a.epochs*math.ceil(a.examples/32),
        'role':'development','formal_test_used':False,'voluntary_storage':True,
        'scope':'separate opt-in ablation; no claim of strength until paired evaluation completes'})


if __name__=='__main__':main()
