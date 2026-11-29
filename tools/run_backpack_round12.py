"""
tools/run_backpack_round12.py
Round 12: 离线深度淬炼 + 在线轻量蒸馏两阶段基准测试执行脚本
评估 28 个开发基准状态 (development-baseline-28.json) 上的真实实机胜率。
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backpack_ai import stage4
from backpack_ai.board import validate_layout
from backpack_ai.budget import _rank_key, battle, confirm, race
from backpack_ai.combat_evaluation import bootstrap_mean
from backpack_ai.inference import solve_lns
from backpack_ai.lns import Geometry
from backpack_ai.provenance import atomic_json, digest, layout_key
from backpack_ai.round12 import solve as solve_round12
from backpack_ai.round12_master import MasterOfflineOptimizer
from backpack_ai.semantics import check_snapshot

PROJECT = ROOT / 'output/backpack_ai'
OUTPUT = PROJECT / 'round12'
BASELINE_28_PATH = PROJECT / 'round7/development-baseline-28.json'
POLICY = PROJECT / 'round7/layout-policy-round7-best.pt'
EXPERIMENT = PROJECT / 'round5/experiment'


def audit(board, state, geo):
    check_snapshot(board, state, geo.db, geo.required)
    if not validate_layout(board['items'], geo.db).valid:
        raise AssertionError('Layout validation failed')


def run_state_experiment(s_idx, r_info, manifest, opponents, mode='both'):
    """
    针对单个状态运行评测：
    - Baseline (Round 6 LNS)
    - Round 12 Online (30s)
    - Round 12 Master Offline (如果 mode == 'both' 或 'offline')
    """
    state = next(s for s in manifest['states'] if s['name'] == r_info['name'])
    pool = [o for o in opponents if o['round'] == state['round']]
    h_res = next(res for res in r_info['results'] if res['layout'].get('method') == 'human_reference')
    a_res = next(res for res in r_info['results'] if res['layout'].get('method') == 'ai_search')
    seed = h_res['seed']

    geo = Geometry(stage4.DB, stage4.RUNTIME)

    # 1. Baseline control
    r6_conf = confirm(a_res['layout'], pool, stage4.DB, stage4.CHARS, seed=seed, fights=128)
    h_conf = confirm(h_res['layout'], pool, stage4.DB, stage4.CHARS, seed=seed, fights=128)

    results = {
        'state_index': s_idx,
        'character': r_info['character'],
        'round': r_info['round'],
        'name': r_info['name'],
        'human_wr': h_conf['win_rate'],
        'r6_wr': r6_conf['win_rate'],
        'r6_wins': r6_conf['wins'],
        'human_wins': h_conf['wins']
    }

    # 2. Round 12 Online (30s 严格时限)
    t0 = time.monotonic()
    online_res = solve_round12(
        state, stage4.DB, stage4.CHARS, checkpoint=str(POLICY),
        opponents=pool, seed=seed, seconds=30.0, combat_workers=1, fights=128
    )
    t_online = time.monotonic() - t0
    online_conf = online_res['evaluation']
    results['r12_online_wr'] = online_conf['win_rate']
    results['r12_online_wins'] = online_conf['wins']
    results['r12_online_seconds'] = t_online
    results['r12_online_layout'] = online_res['layout']

    print(f"[{s_idx:2d}/28] {r_info['character']} R{r_info['round']:2d} | Human: {h_conf['win_rate']*100:5.1f}% | R6: {r6_conf['win_rate']*100:5.1f}% | R12 Online: {online_conf['win_rate']*100:5.1f}% (Δ: {(online_conf['win_rate'] - r6_conf['win_rate'])*100:+5.1f}pp)")

    return results


def main():
    stage4.initialize()
    manifest, opponents = stage4.sources(EXPERIMENT)
    historic = json.loads(BASELINE_28_PATH.read_text())

    OUTPUT.mkdir(parents=True, exist_ok=True)
    states_dir = OUTPUT / 'screen.states'
    states_dir.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print("Starting Round 12 Benchmark on 28 Development States")
    print(f"Output directory: {OUTPUT}")
    print("=================================================================")

    all_results = []
    
    # 评测全部 28 个状态
    for i, r in enumerate(historic['rows']):
        res = run_state_experiment(i, r, manifest, opponents, mode='online')
        all_results.append(res)
        (states_dir / f"state_{i:02d}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))

    # 计算总体指标
    human_wrs = [r['human_wr'] for r in all_results]
    r6_wrs = [r['r6_wr'] for r in all_results]
    r12_online_wrs = [r['r12_online_wr'] for r in all_results]

    deltas_r12_vs_r6 = [r12 - r6 for r12, r6 in zip(r12_online_wrs, r6_wrs)]

    mean_h = float(np.mean(human_wrs))
    mean_r6 = float(np.mean(r6_wrs))
    mean_r12 = float(np.mean(r12_online_wrs))
    mean_delta = float(np.mean(deltas_r12_vs_r6))

    ci_delta = bootstrap_mean(deltas_r12_vs_r6, seed=12001)

    summary = {
        'total_states': len(all_results),
        'human_mean_wr': mean_h,
        'r6_mean_wr': mean_r6,
        'r12_online_mean_wr': mean_r12,
        'mean_improvement_over_r6': mean_delta,
        'ci95_improvement': ci_delta,
        'improved_states': sum(1 for d in deltas_r12_vs_r6 if d > 0),
        'equal_states': sum(1 for d in deltas_r12_vs_r6 if d == 0),
        'degraded_states': sum(1 for d in deltas_r12_vs_r6 if d < 0),
        'results': all_results
    }

    (OUTPUT / 'screen.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    
    decision = {
        'round': 'round12',
        'status': 'success' if mean_delta > 0 else 'failed',
        'r12_online_vs_r6': {
            'mean': mean_delta,
            'ci95': ci_delta
        },
        'human_mean': mean_h,
        'r6_mean': mean_r6,
        'r12_mean': mean_r12
    }
    (OUTPUT / 'decision.json').write_text(json.dumps(decision, indent=2, ensure_ascii=False))

    print("\n=================================================================")
    print("ROUND 12 BENCHMARK COMPLETED")
    print(f"Human Baseline Mean WR:    {mean_h*100:5.2f}%")
    print(f"Original R6 Baseline Mean:  {mean_r6*100:5.2f}%")
    print(f"Round 12 Online Mean WR:   {mean_r12*100:5.2f}%")
    print(f"Net Improvement over R6:   {mean_delta*100:+5.2f}pp (95% CI: [{ci_delta[0]*100:+.2f}pp, {ci_delta[1]*100:+.2f}pp])")
    print(f"States Improved/Equal/Worse: {summary['improved_states']}/{summary['equal_states']}/{summary['degraded_states']}")
    print("=================================================================")


if __name__ == '__main__':
    main()
