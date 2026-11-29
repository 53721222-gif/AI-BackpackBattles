#!/usr/bin/env python3
"""Prepare, replay and train the experimental joint-layout benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from backpack_ai.joint_benchmark import benchmark
    from backpack_ai.joint_data import prepare

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    data = commands.add_parser('prepare')
    data.add_argument('--shards', default=ROOT / 'shards', type=Path)
    data.add_argument('--masters', default=ROOT / 'human_masters', type=Path)
    data.add_argument('--output', required=True, type=Path)

    def paths(command):
        command.add_argument('--data', required=True, type=Path)
        command.add_argument('--output', required=True, type=Path)

    bench = commands.add_parser('benchmark')
    paths(bench)
    bench.add_argument('--role', choices=['development', 'validation', 'test', 'master'], default='development')
    bench.add_argument('--methods', nargs='+', choices=['human', 'round6', 'round6-clean', 'joint-deep',
                       'joint-online', 'round6-restarts', 'human-seeded', 'joint-rank', 'joint-proposal'])
    bench.add_argument('--budgets', nargs='+', type=int)
    bench.add_argument('--workers', type=int, default=4)
    bench.add_argument('--fights', type=int, default=128)
    bench.add_argument('--seed', type=int, default=1423)
    bench.add_argument('--limit', type=int)
    bench.add_argument('--max-repairs', type=int)
    bench.add_argument('--clean-policy')
    bench.add_argument('--ranker')
    bench.add_argument('--freeze')
    bench.add_argument('--oracle-report', type=Path)

    full = commands.add_parser('experiment')
    paths(full)
    full.add_argument('--checkpoint', required=True, type=Path)
    full.add_argument('--oracle-report', required=True, type=Path)
    full.add_argument('--workers', type=int, default=4)

    baseline = commands.add_parser('clean-baseline')
    paths(baseline)
    baseline.add_argument('--epochs', type=int, default=4)
    baseline.add_argument('--examples', type=int, default=24000)

    collect = commands.add_parser('collect')
    paths(collect)
    collect.add_argument('--benchmark', required=True, type=Path)
    collect.add_argument('--workers', type=int, default=4)
    collect.add_argument('--limit', type=int)
    collect.add_argument('--student', type=Path)
    collect.add_argument('--expansion-proof', type=Path)

    learn = commands.add_parser('learn')
    paths(learn)
    learn.add_argument('--labels', required=True, type=Path)
    learn.add_argument('--seed', type=int, choices=[1423, 1427, 1433], required=True)
    learn.add_argument('--epochs', type=int, default=8)

    ablate = commands.add_parser('ablate')
    paths(ablate)
    ablate.add_argument('--labels', required=True, type=Path)
    ablate.add_argument('--checkpoint', required=True, type=Path)
    ablate.add_argument('--oracle-report', required=True, type=Path)
    ablate.add_argument('--epochs', type=int, default=8)
    ablate.add_argument('--workers', type=int, default=4)
    timing = commands.add_parser('latency')
    paths(timing)
    timing.add_argument('--checkpoint')
    timing.add_argument('--ranker')
    timing.add_argument('--limit', type=int, default=42)
    timing.add_argument('--workers', type=int, default=4)
    timing.add_argument('--online', choices=['joint-online', 'joint-rank', 'joint-proposal'], default='joint-online')
    locking = commands.add_parser('freeze')
    paths(locking)
    for name in ('development', 'validation', 'deep-benchmark', 'latency-report', 'oracle-report'):
        locking.add_argument('--' + name, required=True, type=Path)
    locking.add_argument('--online', choices=['joint-online', 'joint-rank', 'joint-proposal'], default='joint-online')
    locking.add_argument('--ranker')
    locking.add_argument('--clean-policy')
    human = commands.add_parser('human-report')
    human.add_argument('--ranked', type=Path, required=True)
    human.add_argument('--masters', type=Path, required=True)
    human.add_argument('--output', type=Path, required=True)

    args = parser.parse_args()
    if args.action == 'prepare':
        from backpack_ai.cli import _maps
        from engine.data import load_items
        from simulator.gd_core_engine import runtime_data
        report = prepare(args.shards, args.masters, args.output, _maps(), load_items(), runtime_data())
        report = {key: report[key] for key in ('split_digest', 'audit', 'master_audit', 'isolation')}
    elif args.action == 'benchmark':
        report = benchmark(args.data, args.output, role=args.role, methods=args.methods, budgets=args.budgets,
                           workers=args.workers, fights=args.fights, seed=args.seed, limit=args.limit,
                           max_repairs=args.max_repairs, clean_policy=args.clean_policy,
                           ranker=args.ranker, freeze=args.freeze, oracle_report=args.oracle_report)
    elif args.action == 'experiment':
        from backpack_ai.joint_release import experiment
        report = experiment(args.data, args.output, args.checkpoint, args.oracle_report, workers=args.workers)
    elif args.action == 'clean-baseline':
        from backpack_ai.joint_learning import train_clean_baseline
        report = train_clean_baseline(args.data, args.output, args.epochs, args.examples)
    elif args.action == 'collect':
        from backpack_ai.joint_learning import collect_labels
        report = collect_labels(args.data, args.benchmark, args.output, workers=args.workers,
                                limit=args.limit, student=args.student, expansion_proof=args.expansion_proof)
    elif args.action == 'learn':
        from backpack_ai.joint_learning import train_ranker
        report = train_ranker(args.data, args.labels, args.output, args.seed, args.epochs)
    elif args.action == 'ablate':
        from backpack_ai.joint_release import ablation
        report = ablation(args.data, args.output, args.labels, args.checkpoint, args.oracle_report,
                          workers=args.workers, epochs=args.epochs)
    elif args.action == 'latency':
        from backpack_ai.joint_release import latency
        report = latency(args.data, args.output, checkpoint=args.checkpoint, ranker=args.ranker,
                         limit=args.limit, workers=args.workers, online=args.online)
    elif args.action == 'freeze':
        from backpack_ai.joint_release import freeze
        report = freeze(args.data, args.output, args.development, args.validation, args.deep_benchmark,
                        args.latency_report, args.oracle_report, online=args.online, ranker=args.ranker,
                        clean_policy=args.clean_policy)
    else:
        from backpack_ai.joint_release import human_report
        report = human_report(args.ranked, args.masters, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
