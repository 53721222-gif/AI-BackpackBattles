"""
tools/run_backpack_round13.py
Round 13: 动态相性、层级重要性与防过拟合基准测试执行脚本
评估 28 个开发基准状态 (development-baseline-28.json) 上的实机胜率。
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backpack_ai import stage4
from backpack_ai.board import validate_layout
from backpack_ai.budget import confirm
from backpack_ai.combat_evaluation import bootstrap_mean
from backpack_ai.lns import Geometry
from backpack_ai.round13 import solve as solve_round13
from backpack_ai.semantics import check_snapshot

PROJECT = ROOT / 'output/backpack_ai'
OUTPUT = PROJECT / 'round13'
BASELINE_28_PATH = PROJECT / 'round7/development-baseline-28.json'
POLICY = PROJECT / 'round7/layout-policy-round7-best.pt'
EXPERIMENT = PROJECT / 'round5/experiment'


def run_state_experiment(s_idx, r_info, manifest, opponents):
    state = next(s for s in manifest['states'] if s['name'] == r_info['name'])
    pool = [o for o in opponents if o['round'] == state['round']]
    h_res = next(res for res in r_info['results'] if res['layout'].get('method') == 'human_reference')
    a_res = next(res for res in r_info['results'] if res['layout'].get('method') == 'ai_search')
    seed = h_res['seed']

    # 1. 历史基线
    r6_conf = confirm(a_res['layout'], pool, stage4.DB, stage4.CHARS, seed=seed, fights=128)
    h_conf = confirm(h_res['layout'], pool, stage4.DB, stage4.CHARS, seed=seed, fights=128)

    # 2. Round 13 Online 求解 (严格 30s)
    t0 = time.monotonic()
    r13_res = solve_round13(
        state, stage4.DB, stage4.CHARS, checkpoint=str(POLICY),
        opponents=pool, seed=seed, seconds=30.0, combat_workers=1, fights=128
    )
    t_solve = time.monotonic() - t0
    r13_conf = r13_res['evaluation']

    delta = r13_conf['win_rate'] - r6_conf['win_rate']

    result = {
        'state_index': s_idx,
        'character': r_info['character'],
        'round': r_info['round'],
        'name': r_info['name'],
        'human_wr': h_conf['win_rate'],
        'r6_wr': r6_conf['win_rate'],
        'r13_wr': r13_conf['win_rate'],
        'delta_over_r6': delta,
        'r13_wins': r13_conf['wins'],
        'r6_wins': r6_conf['wins'],
        'human_wins': h_conf['wins'],
        'elapsed_seconds': t_solve,
        'layout': r13_res['layout'],
        'storage': r13_res.get('storage', [])
    }

    print(f"[{s_idx:2d}/28] {r_info['character']} R{r_info['round']:2d} | Human: {h_conf['win_rate']*100:5.1f}% | R6: {r6_conf['win_rate']*100:5.1f}% | R13: {r13_conf['win_rate']*100:5.1f}% (Δ: {delta*100:+5.1f}pp)")
    return result


def main():
    stage4.initialize()
    manifest, opponents = stage4.sources(EXPERIMENT)
    historic = json.loads(BASELINE_28_PATH.read_text())

    OUTPUT.mkdir(parents=True, exist_ok=True)
    states_dir = OUTPUT / 'screen.states'
    states_dir.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print("Starting Round 13 Benchmark on 28 Development States")
    print(f"Output directory: {OUTPUT}")
    print("=================================================================")

    all_results = []
    for i, r in enumerate(historic['rows']):
        res = run_state_experiment(i, r, manifest, opponents)
        all_results.append(res)
        (states_dir / f"state_{i:02d}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))

    human_wrs = [r['human_wr'] for r in all_results]
    r6_wrs = [r['r6_wr'] for r in all_results]
    r13_wrs = [r['r13_wr'] for r in all_results]
    deltas = [r['delta_over_r6'] for r in all_results]

    mean_h = float(np.mean(human_wrs))
    mean_r6 = float(np.mean(r6_wrs))
    mean_r13 = float(np.mean(r13_wrs))
    mean_delta = float(np.mean(deltas))

    ci_delta = bootstrap_mean(deltas, seed=13001)

    summary = {
        'total_states': len(all_results),
        'human_mean_wr': mean_h,
        'r6_mean_wr': mean_r6,
        'r13_mean_wr': mean_r13,
        'mean_improvement_over_r6': mean_delta,
        'ci95_improvement': ci_delta,
        'improved_states': sum(1 for d in deltas if d > 0),
        'equal_states': sum(1 for d in deltas if d == 0),
        'degraded_states': sum(1 for d in deltas if d < 0),
        'results': all_results
    }
    (OUTPUT / 'screen.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    decision = {
        'round': 'round13',
        'status': 'success' if mean_delta > 0 else 'failed',
        'r13_vs_r6': {
            'mean': mean_delta,
            'ci95': ci_delta
        },
        'human_mean': mean_h,
        'r6_mean': mean_r6,
        'r13_mean': mean_r13
    }
    (OUTPUT / 'decision.json').write_text(json.dumps(decision, indent=2, ensure_ascii=False))

    print("\n=================================================================")
    print("ROUND 13 BENCHMARK COMPLETED")
    print(f"Human Baseline Mean WR:    {mean_h*100:5.2f}%")
    print(f"Original R6 Baseline Mean:  {mean_r6*100:5.2f}%")
    print(f"Round 13 Online Mean WR:   {mean_r13*100:5.2f}%")
    print(f"Net Improvement over R6:   {mean_delta*100:+5.2f}pp (95% CI: [{ci_delta[0]*100:+.2f}pp, {ci_delta[1]*100:+.2f}pp])")
    print(f"States Improved/Equal/Worse: {summary['improved_states']}/{summary['equal_states']}/{summary['degraded_states']}")
    print("=================================================================")


if __name__ == '__main__':
    main()
