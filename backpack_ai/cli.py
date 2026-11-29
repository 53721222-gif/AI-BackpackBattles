"""Command line for local corpus prep, training, and placement inference."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.data import load_items, load_characters


def _maps():
    item_path = ROOT / "assets" / "item_index_map_live.json"
    if not item_path.exists():
        item_path = ROOT / "assets" / "item_index_map.json"
    return json.loads(item_path.read_text(encoding="utf-8"))


def prepare(args):
    from .corpus import write_cache
    stats, item_to_idx = write_cache(Path(args.corpus), Path(args.output), load_items(),
                                     _maps(), args.limit_runs)
    Path(str(args.output) + ".meta.json").write_text(
        json.dumps({"item_to_idx": item_to_idx, "stats": stats,
                    "source": str(args.corpus)}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def train_cmd(args):
    from .train import train
    meta_path = Path(args.cache_meta or (str(args.cache) + ".meta.json"))
    if not meta_path.exists():
        raise FileNotFoundError(f"缺少语料元数据: {meta_path}，先运行 prepare")
    item_to_idx = json.loads(meta_path.read_text(encoding="utf-8"))["item_to_idx"]
    train(args.cache, args.checkpoint, item_to_idx, epochs=args.epochs,
          batch_size=args.batch_size, device=args.device, seed=args.seed,
          resume=args.resume)


def _policy(checkpoint_path, payload, item_to_idx, item_db, device_name="auto"):
    if not checkpoint_path:
        return None
    import torch
    from .model import LayoutPolicy
    from .train import device_for
    device = device_for(device_name)
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = LayoutPolicy(len(state["item_to_idx"])).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    if state["item_to_idx"] != item_to_idx:
        raise ValueError("检查点物品索引与当前数据不匹配")
    ids = [item_to_idx[e["id"]] for e in payload["items"]]
    cindex = ["Ranger", "Reaper", "Berserker", "Pyromancer", "Mage", "Adventurer", "Engineer"].index(payload["character"]) + 1
    tensor_ids = torch.tensor([ids], dtype=torch.long, device=device)
    chars = torch.tensor([cindex], dtype=torch.long, device=device)
    rounds = torch.tensor([float(payload["round"]) / 20], device=device)
    coords = torch.tensor([[(c / 4.0) - 1, (r / 3.0) - 1]
                           for r in range(7) for c in range(9)], device=device)
    with torch.no_grad():
        logits, _, _ = model(tensor_ids, chars, rounds, coords)
    scores = logits[0].float().cpu()
    def propose(entry, _payload):
        index = int(entry["_input_index"])
        values = scores[index]
        return {(cell // 9, cell % 9, rot): float(values[cell, rot])
                for cell in range(63) for rot in range(4)}
    return propose


def solve(args):
    from .search import load_opponents
    from .inference import solve_layout
    item_db, character_db = load_items(), load_characters()
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if payload.get("character") not in character_db:
        raise ValueError(f"未知职业: {payload.get('character')}")
    if "round" not in payload or int(payload["round"]) < 1:
        raise ValueError("round 必须是正整数")
    item_to_idx = {name: i + 1 for i, name in enumerate(sorted(item_db))}
    policy = _policy(args.checkpoint, payload, item_to_idx, item_db) if args.search=='legacy' else None
    opponents = None
    if args.opponents:
        opponent_path = Path(args.opponents)
        if opponent_path.is_file() and opponent_path.suffix == '.json':
            saved = json.loads(opponent_path.read_text())
            if isinstance(saved, list) and args.search in ('joint-online', 'joint-deep'):
                if any(row.get('purpose') != 'search' for row in saved):
                    raise ValueError('联合求解器需要搜索对手池')
                opponents = saved
            else:
                opponents = saved['snapshots']
                if saved.get('audit', {}).get('schema') != 2:
                    raise ValueError('对手缓存版本不兼容，请重新构建')
        else:
            opponents = load_opponents(args.opponents, item_db, _maps())
    if args.search in ('joint-online', 'joint-deep'):
        from .joint_search import solve as solve_joint
        ranker = proposal = None
        if args.value_checkpoint:
            from .joint_learning import load_ranker
            ranker, proposal = load_ranker(args.value_checkpoint, item_db, opponents, payload)
        if args.joint_ranking_only:
            proposal = None
        output = solve_joint(payload, item_db, character_db, checkpoint=args.checkpoint,
                             opponents=opponents, seed=args.seed, seconds=args.time_budget,
                             combat_workers=args.combat_workers, mode=args.search,
                             ranker=ranker, proposal=proposal)
    elif args.search.startswith('round11-'):
        from .round11 import solve as solve_round11
        if args.value_checkpoint:
            raise ValueError('Round 11 does not yet use a Value checkpoint')
        output = solve_round11(payload, item_db, character_db, checkpoint=args.checkpoint,
                               opponents=opponents, seed=args.seed, seconds=args.time_budget,
                               fights=args.fights, combat_workers=args.combat_workers,
                               mode=args.search.removeprefix('round11-'))
    elif args.search.startswith('round10-'):
        from .round10_search import solve as solve_round10
        if args.value_checkpoint:
            raise ValueError('Round 10 uses combat feedback and the policy checkpoint')
        output = solve_round10(payload, item_db, character_db, arm=args.search[-1],
                               checkpoint=args.checkpoint, opponents=opponents,
                               seed=args.seed, seconds=args.time_budget,
                               fights=args.fights, combat_workers=args.combat_workers)
    elif args.search=='lns':
        from .inference import solve_lns
        output=solve_lns(payload,item_db,character_db,policy_checkpoint=args.checkpoint,
                         value_checkpoint=args.value_checkpoint,opponents=opponents,
                         count=args.candidates,combat_candidates=args.combat_candidates,
                         fights=args.fights,seed=args.seed,seconds=args.time_budget,
                         max_operations=args.max_operations,combat_workers=args.combat_workers)
    else:
        output = solve_layout(payload, item_db, character_db, policy=policy,
                          value_checkpoint=args.value_checkpoint, opponents=opponents,
                          count=args.candidates, combat_candidates=args.combat_candidates,
                          fights=args.fights, seed=args.seed)
    rendered = json.dumps(output, ensure_ascii=False, indent=2)
    if args.output == "-":
        print(rendered)
    else:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")


def combat_replay_cmd(args):
    from .pool import build_pool
    from .combat_training import generate_replay
    excluded_runs=()
    if args.exclude_replay:
        for replay_path in args.exclude_replay.split(','):
            previous=json.loads((Path(replay_path)/'manifest.json').read_text())
            excluded_runs += tuple(s['run'] for s in previous['states'])
    build_pool(Path(args.corpus), load_items(), _maps(), cache=args.pool)
    generate_replay(args.pool,args.output,train_states=args.train_states,
                    validation_states=args.validation_states,test_states=args.test_states,
                    candidates=args.candidates,fights=args.fights,workers=args.workers,
                    seed=args.seed,proposal_checkpoint=args.proposal_checkpoint,
                    min_round=args.min_round,max_round=args.max_round,gate=args.gate,
                    cold_start=args.cold_start,exclude_runs=excluded_runs)


def train_value_cmd(args):
    from .combat_training import train_value
    train_value(args.replay,args.checkpoint,epochs=args.epochs,batch_size=args.batch_size,
                device=args.device,seed=args.seed,resume=args.resume)


def evaluate_value_cmd(args):
    from .combat_evaluation import evaluate
    evaluate(args.replay,args.checkpoint,args.pool,args.output,fights=args.fights,
             workers=args.workers,seed=args.seed,include_proposals=not args.finalists_only)


def stage4_cmd(args):
    from .experiment import make_manifest,audit_manifest,prepare_experiment
    from .provenance import atomic_json
    root=Path(args.experiment)
    if args.action=='lock':
        report=make_manifest(args.corpus,args.pool,root,seed=args.seed,
            train_states=args.train_states,development_states=128,validation_states=128,test_states=256,
            historical_replays=filter(None,args.exclude_replay.split(',')))
        print(json.dumps({'split_digest':report['split_digest'],'counts':report['counts']}));return
    if args.action=='audit':
        report=audit_manifest(root);print(json.dumps(report))
        if not report['passed']:raise ValueError('split audit failed')
        return
    if args.action=='prepare':
        print(prepare_experiment(args.corpus,args.cache,root,load_items(),_maps()));return
    if args.action=='train-policy':
        from .repair_policy import train_repair
        train_repair(args.cache,args.checkpoint,epochs=args.epochs,batch_size=args.batch_size,
                     device=args.device,seed=args.seed,limit_examples=args.limit_examples,resume=args.resume,
                     init_checkpoint=args.init_checkpoint);return
    from .stage4 import generate_teacher,distill_cache,evaluate_search
    if args.action=='teacher':
        generate_teacher(root,args.output,args.gate,policy=args.checkpoint,value=args.value_checkpoint,
            workers=args.workers,candidates=args.candidates,seconds=args.time_budget,
            operations=args.max_operations,seed=args.seed,train_limit=args.train_states,
            validation_limit=args.validation_states,milestone_report=args.milestone_report);return
    if args.action=='distill':
        print(distill_cache(args.replay,args.cache,args.output));return
    if args.action=='train-value':
        from .combat_training import train_value
        from .stage4 import audit_teacher
        report=audit_teacher(args.replay,root)
        if not report['passed']:raise ValueError('teacher audit failed: '+str(report['errors']))
        split=json.loads((root/'manifest.json').read_text())['split_digest']
        train_value(args.replay,args.value_checkpoint,epochs=args.epochs,batch_size=args.batch_size,
                    device=args.device,seed=args.seed,resume=args.resume,feature_version=3,split_digest=split);return
    if args.action=='evaluate':
        report=evaluate_search(root,args.output,role=args.role,policy=args.checkpoint,
            value=args.value_checkpoint,workers=args.workers,seconds=args.time_budget,
            fights=args.fights,seed=args.seed,limit=args.limit_states,legacy_checkpoint=args.legacy_checkpoint,
            legacy_value_checkpoint=args.legacy_value_checkpoint)
        print(json.dumps({k:v for k,v in report.items() if k not in ('rows','methods')},ensure_ascii=False));return
    if args.action=='benchmark':
        from .stage4 import benchmark_workers
        print(json.dumps(benchmark_workers(root,args.output,seed=args.seed)));return


def main(argv=None):
    parser = argparse.ArgumentParser(prog="backpack-ai",
        description="本机训练与运行背包乱斗 7x9 摆盘 AI")
    sub = parser.add_subparsers(dest="command", required=True)
    from .round5 import add_parser
    add_parser(sub)
    p=sub.add_parser('stage4',help='统一隔离、冷启动教师搜索、逐步放置训练和固定评测')
    p.add_argument('action',choices=['lock','audit','prepare','train-policy','teacher','distill','train-value','evaluate','benchmark'])
    p.add_argument('--experiment',default='output/backpack_ai/stage4/experiment')
    p.add_argument('--corpus',default='shards');p.add_argument('--pool',default='output/backpack_ai/pool-v2.json')
    p.add_argument('--cache',default='output/backpack_ai/stage4/repair-pretrain.jsonl')
    p.add_argument('--checkpoint');p.add_argument('--value-checkpoint');p.add_argument('--init-checkpoint')
    p.add_argument('--output',default='output/backpack_ai/stage4/result.json');p.add_argument('--replay')
    p.add_argument('--gate',default='output/backpack_ai/stage4/scorer-gate.json')
    p.add_argument('--milestone-report',help='扩大教师规模所需的完整固定开发集通过报告')
    p.add_argument('--exclude-replay',default='output/backpack_ai/stage2-pilot,output/backpack_ai/stage3-cold-pilot-v3,output/backpack_ai/stage3-cold-pilot-v4,output/backpack_ai/stage3-cold-pilot-v5')
    p.add_argument('--seed',type=int,default=611);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--train-states',type=int,default=512);p.add_argument('--validation-states',type=int,default=128)
    p.add_argument('--candidates',type=int,default=8);p.add_argument('--max-operations',type=int,default=256)
    p.add_argument('--time-budget',type=float,default=120);p.add_argument('--fights',type=int,default=128)
    p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    p.add_argument('--limit-examples',type=int);p.add_argument('--resume',action='store_true')
    p.add_argument('--role',choices=['development','validation','test'],default='development')
    p.add_argument('--limit-states',type=int);p.add_argument('--legacy-checkpoint')
    p.add_argument('--legacy-value-checkpoint',default='output/backpack_ai/checkpoints/layout-value-stage3-cold-v4.pt')
    p.set_defaults(func=stage4_cmd)
    p = sub.add_parser("prepare", help="流式解码/校验语料并生成预训练缓存")
    p.add_argument("--corpus", required=True, help="官方分片目录或解码 JSONL 目录")
    p.add_argument("--output", required=True, help="JSONL 训练缓存")
    p.add_argument("--limit-runs", type=int)
    p.set_defaults(func=prepare)
    p = sub.add_parser("train", help="MPS/CPU 训练并可从检查点续训")
    p.add_argument("--cache", required=True)
    p.add_argument("--cache-meta")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=train_cmd)
    p = sub.add_parser("combat-replay", help="并行模拟合法变体，原子保存可续跑战斗样本")
    p.add_argument("--corpus", default="shards")
    p.add_argument("--pool", default="output/backpack_ai/pool-v2.json")
    p.add_argument("--output", required=True)
    p.add_argument("--gate", required=True)
    p.add_argument("--train-states", type=int, default=128)
    p.add_argument("--validation-states", type=int, default=24)
    p.add_argument("--test-states", type=int, default=32)
    p.add_argument("--candidates", type=int, default=8)
    p.add_argument("--fights", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--min-round", type=int, default=3)
    p.add_argument("--max-round", type=int, default=12)
    p.add_argument("--proposal-checkpoint")
    p.add_argument("--cold-start", action="store_true",
                   help="每局从纯物品清单重新装包；不使用人类坐标")
    p.add_argument("--exclude-replay", help="排除该训练清单中已经使用的对局")
    p.set_defaults(func=combat_replay_cmd)
    p = sub.add_parser("train-value", help="用战斗样本训练相对关系图价值模型")
    p.add_argument("--replay", required=True, help="一个或逗号分隔的多个 replay；整局必须互不重叠，test 始终排除")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=train_value_cmd)
    p = sub.add_parser("evaluate-value", help="独立整局/随机种子基线对比")
    p.add_argument('--finalists-only', action='store_true', help='仅独立复核网络选盘、战斗选盘和人类参考')
    p.add_argument("--replay", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--pool", default="output/backpack_ai/pool-v2.json")
    p.add_argument("--output", required=True)
    p.add_argument("--fights", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=197)
    p.set_defaults(func=evaluate_value_cmd)
    p = sub.add_parser("solve", help="为当前物品清单生成合法 7x9 布局")
    p.add_argument('--search', choices=['lns','legacy','round10-a','round10-b','round10-c','round11-win','round11-margin','round11-macro','round11-macro-margin','joint-online','joint-deep'], default='lns')
    p.add_argument('--joint-ranking-only', action='store_true', help='联合实验只使用模型排序候选')
    p.add_argument('--time-budget',type=float,default=30)
    p.add_argument('--max-operations',type=int,default=256)
    p.add_argument('--combat-workers',type=int,default=4)
    p.add_argument("--input", required=True, help="请求 JSON")
    p.add_argument("--output", default="-", help="结果 JSON，默认 stdout")
    p.add_argument("--checkpoint", help="可选策略检查点")
    p.add_argument("--value-checkpoint", help="相对关系图价值模型检查点")
    p.add_argument("--opponents", help="官方解码 JSONL 或 .bin.gz 语料目录")
    p.add_argument("--candidates", type=int, default=16)
    p.add_argument("--combat-candidates", type=int, default=8, help="模型排序后参加战斗筛选的候选数")
    p.add_argument("--fights", type=int, default=64)
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=solve)
    args = parser.parse_args(argv)
    try:
        args.func(args)
        return 0
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
