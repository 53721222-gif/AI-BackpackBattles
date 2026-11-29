"""
backpack_ai/round12_master.py
Round 12 Stage 1: 离线深度淬炼大师优化器 (Offline Master Optimizer)
彻底打破 30 秒时限，运行深层模拟退火强化搜索 (Simulated Annealing RL)
针对复杂后期阵容输出大师级对战盘面 (Teacher Layouts)。
"""
from __future__ import annotations

import collections
import copy
import math
import random
import time
from typing import Dict, List, Tuple, Any, Optional

from .board import is_bag, validate_layout, occupied
from .budget import _rank_key, battle, confirm, race
from .lns import (
    Geometry, _entry, _index_layout, _quarter_turn, _serialize,
    _pack_bags, improve, repair, shortlist
)
from .provenance import digest, fingerprints, layout_key, unpositioned
from .round12 import (
    HIGH_TIER_WEAPONS, SPECIAL_BAGS, identify_primary_weapon,
    generate_composite_megablocks, margin_rank
)
from .semantics import check_snapshot


class MasterOfflineOptimizer:
    """离线深度强化优化器"""
    def __init__(self, db: Dict[str, Any], chars: Dict[str, Any], geo: Geometry, pool: List[Dict[str, Any]], seed: int = 12001):
        self.db = db
        self.chars = chars
        self.geo = geo
        self.pool = pool
        self.seed = seed
        self.cache = {}

    def evaluate_board(self, board: Dict[str, Any], fights: int = 24) -> Tuple[float, float, float]:
        """评估盘面实力：返回 (综合评分, 胜率, 平均归一化血量差)"""
        key = layout_key(board)
        if key in self.cache and len(self.cache[key][0]) >= fights:
            outcomes, margins = self.cache[key][0][:fights], self.cache[key][1][:fights]
        else:
            outcomes, margins = [], []
            for i in range(fights):
                opp = self.pool[(self.seed + i) % len(self.pool)]
                b_seed = self.seed + 10007 * (i + 1)
                res = battle(board, opp, self.db, self.chars, b_seed)
                if res is not None:
                    win = res[0]
                    hp_m = res[1].get('margin', 0.0)
                    outcomes.append(win)
                    margins.append(hp_m)
            self.cache[key] = (outcomes, margins)

        if not outcomes:
            return 0.0, 0.0, 0.0

        wr = sum(outcomes) / len(outcomes)
        avg_m = sum(margins) / len(margins) if margins else 0.0
        norm_m = max(-1.0, min(1.0, avg_m / 50.0))
        score = wr + 0.25 * norm_m
        return score, wr, norm_m

    def optimize_state(self, state: Dict[str, Any], seconds: float = 180.0,
                       policy=None) -> Dict[str, Any]:
        """
        对单个状态执行离线长时间深度淬炼：
        1. 多起点骨架与启发式生成
        2. 深层模拟退火强化搜索
        3. 产出大师级高胜率布局
        """
        start_time = time.monotonic()
        deadline = start_time + seconds
        entries = state['items']
        rng = random.Random(self.seed + 42)

        # 1. 种子库生成
        cands = generate_composite_megablocks(state, self.geo, rng, max_candidates=8, deadline=time.monotonic() + 15.0)
        
        std_cands, _ = improve(state, self.db, self.geo.runtime, seed=self.seed, policy=policy,
                               count=16, seconds=min(20.0, deadline - time.monotonic()))
        std_short = [std_cands[i] for i in shortlist(std_cands, self.geo, 6, self.seed + 103)]

        seeds = []
        seen = set()
        for b in (cands + std_short):
            k = layout_key(b)
            if k not in seen:
                seen.add(k)
                seeds.append(b)

        if not seeds:
            seeds = std_cands[:2]

        # 评估所有种子，选出最佳初始解
        best_board = seeds[0]
        best_score, best_wr, _ = self.evaluate_board(best_board, fights=24)

        for b in seeds[1:]:
            s, wr, _ = self.evaluate_board(b, fights=24)
            if s > best_score:
                best_score = s
                best_wr = wr
                best_board = b

        current_board = best_board
        current_score = best_score

        # 2. 模拟退火强化主循环
        temp = 0.30
        cooling = 0.965
        iterations = 0

        while time.monotonic() < deadline:
            iterations += 1
            active, stored = _index_layout(entries, current_board)

            # 扰动策略选择
            strat = rng.choice(['cluster_nudge', 'storage_offload', 'random_repack'])
            neighbor_board = None

            if strat == 'storage_offload':
                # 识别低效益或高耗耐非关键武器，放入 storage
                board_items = [i for i, e in active.items() if not is_bag(self.geo.db, e['id'])]
                if len(board_items) >= 4:
                    # 挑出重要性最低的物品
                    drop_candidate = min(board_items, key=lambda i: self.geo.importance(entries[i]))
                    fixed = {i: e for i, e in active.items() if i != drop_candidate}
                    res = repair(entries, self.geo, rng, time.monotonic() + 3.0, fixed=fixed,
                                 force_storage=[drop_candidate])
                    if res is not None:
                        ans, stor = res
                        neighbor_board = _serialize(state, entries, ans, stor, 'storage_offload')

            elif strat == 'cluster_nudge':
                # 重新组织主力武器周围的星位联动件
                w_idx = identify_primary_weapon(entries, self.geo)
                if w_idx is not None and w_idx in active:
                    w_pos = self.geo.position(active[w_idx])
                    star_m = w_pos.stars[0] if w_pos.stars else 0
                    
                    # 释放落在星位上的非背包物品
                    affected = [
                        i for i, e in active.items()
                        if not is_bag(self.geo.db, e['id']) and i != w_idx and (self.geo.position(e).mask & star_m)
                    ]
                    if affected:
                        fixed = {i: e for i, e in active.items() if i not in affected}
                        res = repair(entries, self.geo, rng, time.monotonic() + 3.0, fixed=fixed)
                        if res is not None:
                            ans, stor = res
                            neighbor_board = _serialize(state, entries, ans, stor, 'cluster_nudge')

            if neighbor_board is None:
                # 随机局部置换
                items = [i for i, e in active.items() if not is_bag(self.geo.db, e['id'])]
                if len(items) >= 3:
                    to_remove = rng.sample(items, min(4, len(items)))
                    fixed = {i: e for i, e in active.items() if i not in to_remove}
                    res = repair(entries, self.geo, rng, time.monotonic() + 3.0, fixed=fixed)
                    if res is not None:
                        ans, stor = res
                        neighbor_board = _serialize(state, entries, ans, stor, 'random_repack')

            if neighbor_board is None:
                continue

            audit_res = validate_layout(neighbor_board['items'], self.geo.db)
            if not audit_res.valid:
                continue

            neighbor_score, neighbor_wr, _ = self.evaluate_board(neighbor_board, fights=24)
            delta = neighbor_score - current_score

            if delta > 0 or math.exp(delta / max(1e-4, temp)) > rng.random():
                current_board = neighbor_board
                current_score = neighbor_score

                if current_score > best_score:
                    best_score = current_score
                    best_wr = neighbor_wr
                    best_board = neighbor_board

            temp *= cooling

        # 3. 终局独立 128 场确定性复核
        conf = confirm(best_board, self.pool, self.db, self.chars, seed=self.seed + 90001, fights=128)
        elapsed = time.monotonic() - start_time

        return {
            'layout': best_board,
            'confirmation': conf,
            'iterations': iterations,
            'elapsed_seconds': elapsed,
            'best_score': best_score,
            'initial_score': seeds[0]
        }
