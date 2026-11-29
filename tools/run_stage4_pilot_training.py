"""Finish a running atomic teacher pilot, audit it, then train both students.

This is a local foreground pipeline, not a scheduled automation. It refuses
partial, stale or cross-split replay. Re-run with --resume after interruption.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--replay',default='output/backpack_ai/stage4/teacher-pilot-v2')
    ap.add_argument('--experiment',default='output/backpack_ai/stage4/experiment')
    ap.add_argument('--resume',action='store_true');ap.add_argument('--wait-seconds',type=float,default=3600)
    args=ap.parse_args();root=Path(args.replay);start=time.monotonic()
    m=json.loads((root/'manifest.json').read_text());total=len(m['states'])
    while sum((root/f'state-{i:05d}.json').exists() for i in range(total))<total:
        if time.monotonic()-start>args.wait_seconds:raise TimeoutError('teacher replay still incomplete')
        time.sleep(10)
    from backpack_ai.stage4 import audit_teacher,distill_cache
    from backpack_ai.provenance import atomic_json
    audit=audit_teacher(root,args.experiment);atomic_json(root/'audit.json',audit)
    if not audit['passed']:raise ValueError(str(audit['errors']))
    from backpack_ai.combat_training import train_value
    value='output/backpack_ai/checkpoints/layout-value-stage4-pilot.pt'
    if not Path(value).exists() or args.resume:
        train_value(root,value,epochs=30,batch_size=32,device='mps',seed=659,
                    resume=args.resume,feature_version=3,split_digest=m['split_digest'])
    cache='output/backpack_ai/stage4/repair-distill.jsonl'
    distill_cache(root,'output/backpack_ai/stage4/repair-pretrain.jsonl',cache)
    from backpack_ai.repair_policy import train_repair
    policy='output/backpack_ai/checkpoints/repair-policy-stage4-distilled.pt'
    if not Path(policy).exists() or args.resume:
        train_repair(cache,policy,epochs=3,batch_size=32,device='mps',seed=661,
                     limit_examples=12000,resume=args.resume,
                     init_checkpoint=None if args.resume else 'output/backpack_ai/checkpoints/repair-policy-stage4.pt')
    atomic_json(root/'training-complete.json',{'value':value,'policy':policy,'split_digest':m['split_digest'],
                                               'scope':'32 train / 8 validation pilot; no formal test accessed'})


if __name__=='__main__':main()
