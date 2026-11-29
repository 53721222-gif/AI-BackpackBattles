"""Explicit, resumable Round 7 commands. Formal test is deliberately absent."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    from tools.round7_source_guard import verify_current_sources
    verify_current_sources()
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['teacher','distill','baseline','train-control','train-prefix','evaluate-control','evaluate-prefix'])
    p.add_argument('--root',default='output/backpack_ai/round7')
    p.add_argument('--experiment',default='output/backpack_ai/round5/experiment')
    p.add_argument('--policy',default='output/backpack_ai/checkpoints/layout-policy-round6-best.pt')
    p.add_argument('--cache',default='output/backpack_ai/round5/repair-pretrain.jsonl')
    p.add_argument('--replay');p.add_argument('--limit',type=int,default=8)
    p.add_argument('--seconds',type=float,default=120)
    p.add_argument('--epochs',type=int,default=4);p.add_argument('--examples',type=int,default=24000)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();root=Path(a.root);root.mkdir(parents=True,exist_ok=True)
    from backpack_ai.stage4 import require_gate
    gate=require_gate(root/'scorer-gate.json')
    if not gate.get('round7_relationship_checks_passed'):raise ValueError('Round 7 relationship gates must pass first')
    if a.action=='teacher':
        from backpack_ai.prefix_teacher import generate
        generate(a.experiment,a.replay or root/'prefix-smoke',root/'scorer-gate.json',a.policy,
                 limit=a.limit,seconds=a.seconds);return
    if a.action=='distill':
        from backpack_ai.prefix_teacher import distill
        print(json.dumps({'teacher_records':distill(a.replay or root/'prefix-teacher',a.cache,root/'prefix-distill.jsonl')}));return
    if a.action.startswith('train-'):
        from backpack_ai.joint_policy import train_joint
        prefix=a.action=='train-prefix'
        train_joint(root/'prefix-distill.jsonl' if prefix else a.cache,
            root/('policy-prefix.pt' if prefix else 'policy-control.pt'),
            epochs=a.epochs,examples_per_epoch=a.examples,seed=821,teacher_fraction=.25 if prefix else 0,
            init_checkpoint=None if a.resume else a.policy,resume=a.resume,
            max_seconds=14400);return
    from backpack_ai.stage4 import evaluate_search
    from backpack_ai.provenance import atomic_json
    from backpack_ai.protocol import PROTOCOL
    label='baseline' if a.action=='baseline' else a.action.removeprefix('evaluate-')
    policy=a.policy if label=='baseline' else str(root/f'policy-{label}.pt')
    report=evaluate_search(a.experiment,root/f'development-{label}-{a.limit}.json',
        policy=policy,role='development',workers=4,seconds=30,fights=128,seed=647,limit=a.limit,
        baseline_report=str(root/f'development-baseline-{a.limit}.json') if label!='baseline' else None)
    print(json.dumps({k:v for k,v in report.items() if k not in ('rows','methods')},ensure_ascii=False))


if __name__=='__main__':main()
