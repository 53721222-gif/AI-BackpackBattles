"""
backpack_ai/round13.py
Round 13: 通用物理场交互、动态频率共振与层级重要性求解器
(Universal Physical Field, Dynamic Frequency Resonance & Hierarchical Importance Solver)

核心原则与工程架构：
1. 摒弃僵化互斥的人工分类器 (Multi-Channel Affinity Generation without Mutex)
   - 不预设单一流派标签，盘面允许存在多重重叠场（长矛/长戟核心、电气回路、宠物乐器环、食品锅等）
   - 多通道并行生成候选盘面，交由多阶段实战锦标赛 (Tournament Arena) 进行物理对决
2. 动态触发频率共振与层级重要性 (Dynamic Frequency Resonance & Hierarchical Importance)
   - 区分 Apex Core (顶级输出引擎) 与 Peripheral Clutter (外围杂物)
   - 顶级独立武器 (Holy Spear, Halberd, Lightsaber, Double Axe 等) 优先锚定核心位置，并紧密耦合加速背包 (Fanny Pack, Berserker Bag)
   - 严禁将专用功能背包 (Engineer Box, Potion Belt, Storage Coffin) 垫在武器下方，防止破坏功能背包自身的星位回路
   - 弱势过渡武器 (Hungry Blade, Wooden Sword 等) 严禁强套巨核骨架
   - 空星位保护掩码 (Reserved Empty Mask) 确保长矛与长戟的前端攻击格不被杂物阻碍
3. 两阶段实战反馈 LNS 兜底 (Two-Pass Combat Feedback LNS Baseline)
   - 集成第 1 轮全局探索 -> 3 场实机初筛对抗 -> 实战胜者父本变异精炼的闭环反馈
   - 保证过渡期构筑、防御性护盾/食物、未见新流派具备坚不可摧的通用底限
4. 战力血量差平局决胜 (HP Margin Tie-Breaker)
   - 胜率相同以归一化血量差决胜，选出具备极强压制力的致胜盘面
"""
from __future__ import annotations

import collections
import copy
import math
import random
import time
from typing import Dict, List, Tuple, Any, Optional, Set

from .board import is_bag, validate_layout, occupied
from .budget import _rank_key, battle, confirm, race, CombatPool
from .lns import (
    Geometry, _entry, _index_layout, _quarter_turn, _serialize,
    _pack_bags, improve, repair, shortlist
)
from .provenance import digest, fingerprints, layout_key, unpositioned
from .semantics import check_snapshot

VERSION = 'round13-universal-resonance-v3'

# 顶级核心独立发动机武器 (Apex Core Weapons)
HIGH_TIER_WEAPONS = [
    'Halberd', 'Holy Spear', 'Darksaber', 'Lightsaber', 'Flame Whip',
    'Bloodthorne', 'Eggscalibur', 'Falcon Blade', 'Double Axe',
    'Fancy Fencing Rapier', 'Manathirst', 'Burning Blade',
    'Critwood Staff', 'Magic Staff'
]

# 纯速度背包（能够真正赋予武器 +10% 攻速）
SPEED_BAG_NAMES = {'Fanny Pack', 'Berserker Bag'}

# 武器支撑背包候选（优先腰包/战狂包，其次耐力包/保护包）
WEAPON_SUPPORT_BAGS = {
    'Fanny Pack', 'Berserker Bag', 'Protective Purse', 'Stamina Sack', 'Ranger Bag', 'Toolbox'
}

# 专用功能背包（绝对禁止垫在武器脚下，破坏其自身功能回路！）
FORBIDDEN_WEAPON_BAGS = {'Engineer Box', 'Potion Belt', 'Storage Coffin', 'Vineweave Basket', 'Puzzlebox', 'Fire Pit'}

# 高频触发受体（对星位邻居的触发动作频率极度敏感）
FREQUENCY_SENSITIVE_RECEPTORS = {
    'Goobert', 'Steel Goobert', 'Blood Goobert', 'Light Goobert',
    'Poison Goobert', 'Carrot Goobert', 'Rainbow Goobert',
    'Rainbow Goobert Deathbringer', 'Rainbow Goobert Megacool',
    'Magic Staff', 'Critwood Staff'
}


def margin_rank(wins, margins):
    """保真胜率作为主信号，归一化血量差作为平局决胜信号"""
    base = _rank_key(wins)
    if wins and len(margins) == len(wins) and all(x is not None for x in margins):
        return base + .25 * sum(max(-1., min(1., x)) for x in margins) / len(margins)
    return base


def compute_effective_frequency(entry: Dict[str, Any], db: Dict[str, Any]) -> float:
    """计算物品的实际动作/触发频率 (次/秒)"""
    d = db.get(entry['id'], {})
    cd = float(d.get('cd') or 0.0)
    if cd <= 0:
        return 0.0
    return 1.0 / max(0.35, cd)


def identify_primary_weapon(entries: List[Dict[str, Any]], geo: Geometry) -> Optional[int]:
    """识别当前库存的主力顶级核心武器 (严格过滤掉初级过渡武器)"""
    for name in HIGH_TIER_WEAPONS:
        for i, e in enumerate(entries):
            if e['id'] == name:
                return i
    # 退化识别：按 importance 选最高价值武器，但排除弱势初级武器
    candidates = [
        i for i, e in enumerate(entries)
        if not is_bag(geo.db, e['id']) and 'weapon' in geo.db[e['id']].get('types', [])
        and e['id'] not in ('Hungry Blade', 'Wooden Sword', 'Broom', 'Shovel', 'Pan')
    ]
    if candidates:
        candidates.sort(key=lambda i: -geo.importance(entries[i]))
        if geo.importance(entries[candidates[0]]) >= 6.0:
            return candidates[0]
    return None


def generate_composite_megablocks(
    state: Dict[str, Any], geo: Geometry, rng: random.Random,
    max_candidates: int = 6, deadline: float = float('inf')
) -> List[Dict[str, Any]]:
    """
    通道 1：核心武器与速度背包复合骨架发生器
    将核心武器与速度/增益背包在摆盘初期紧密绑定为原子复合体。
    严禁挪用 Engineer Box / Potion Belt 等功能背包垫底。
    """
    entries = state['items']
    w_idx = identify_primary_weapon(entries, geo)
    if w_idx is None:
        return []

    w_name = entries[w_idx]['id']
    geo.positions(w_name)
    w_wants_empty = geo.wants_empty(w_name, 0)

    # 提取所有可用于支撑武器的特殊背包
    special_bag_indices = [
        i for i, e in enumerate(entries)
        if is_bag(geo.db, e['id']) and e['id'] in WEAPON_SUPPORT_BAGS
    ]
    for b_idx in special_bag_indices:
        geo.positions(entries[b_idx]['id'])

    if not special_bag_indices:
        return []

    # 如果有至少 2 个纯速度背包，要求至少覆盖 2 个背包；否则不勉强
    speed_bags_count = sum(1 for i in special_bag_indices if entries[i]['id'] in SPEED_BAG_NAMES)
    min_bags_required = 2 if speed_bags_count >= 2 else 1

    candidates = []
    w_positions = list(geo.positions(w_name))
    rng.shuffle(w_positions)

    # 优先度：腰包 > 战力背包 > 耐力包
    bag_prio = sorted(
        special_bag_indices,
        key=lambda i: (0 if entries[i]['id'] == 'Fanny Pack' else (1 if 'Bag' in entries[i]['id'] else 2))
    )

    for p_w in w_positions:
        if len(candidates) >= max_candidates or time.monotonic() >= deadline:
            break

        w_occ = occupied(geo.db, w_name, p_w.row, p_w.col, p_w.rotation)
        fixed_bags = {}
        used_bag_cells = set()

        for b_idx in bag_prio:
            b_name = entries[b_idx]['id']
            b_opts = list(geo.positions(b_name))
            rng.shuffle(b_opts)

            best_p = None
            best_overlap = 0

            for bp in b_opts:
                bp_occ = occupied(geo.db, b_name, bp.row, bp.col, bp.rotation)
                if any(c in used_bag_cells for c in bp_occ):
                    continue
                overlap = sum(1 for c in bp_occ if c in w_occ)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_p = bp
                    if overlap >= len(bp_occ):
                        break

            if best_p is not None and best_overlap > 0:
                fixed_bags[b_idx] = _entry(entries[b_idx], best_p)
                used_bag_cells.update(occupied(geo.db, b_name, best_p.row, best_p.col, best_p.rotation))

        # 若覆盖武器的特殊背包过少，放弃该位置
        if len(fixed_bags) < min(min_bags_required, len(special_bag_indices)):
            continue

        pack_deadline = min(deadline, time.monotonic() + 1.2)
        all_bags = _pack_bags(entries, geo, rng, pack_deadline, fixed=fixed_bags.items())
        if all_bags is None:
            continue

        bag_mask = sum(geo.position(b).mask for b in all_bags.values())
        if p_w.mask & ~bag_mask:
            continue

        empty_mask = (p_w.stars[0] & bag_mask) if w_wants_empty else 0
        all_fixed = dict(all_bags)
        all_fixed[w_idx] = _entry(entries[w_idx], p_w)

        repair_deadline = min(deadline, time.monotonic() + 2.5)
        res = repair(entries, geo, rng, repair_deadline, fixed=all_fixed, reserved_empty=empty_mask)
        if res is not None:
            ans, stor = res
            board = _serialize(state, entries, ans, stor, 'round13_megablock')
            if validate_layout(board['items'], geo.db).valid:
                candidates.append(board)

    return candidates


def generate_frequency_resonance_candidates(
    state: Dict[str, Any], geo: Geometry, rng: random.Random,
    max_candidates: int = 3, deadline: float = float('inf')
) -> List[Dict[str, Any]]:
    """
    通道 2：高频受体共振发生器 (Goobert / Receptive Frequency Resonance)
    当存在黏黏 (Goobert) 或魔杖时，为星位锁定高频触发源 (快速武器、急速手套、快速食物)。
    """
    entries = state['items']
    receptor_indices = [
        i for i, e in enumerate(entries)
        if not is_bag(geo.db, e['id']) and e['id'] in FREQUENCY_SENSITIVE_RECEPTORS
    ]
    if not receptor_indices:
        return []

    r_idx = receptor_indices[0]
    r_name = entries[r_idx]['id']
    geo.positions(r_name)

    activator_indices = []
    for i, e in enumerate(entries):
        if i == r_idx or is_bag(geo.db, e['id']):
            continue
        freq = compute_effective_frequency(e, geo.db)
        if freq >= 0.7 or e['id'] in ('Gloves of Haste', 'Banana', 'Blueberries', 'Garlic'):
            activator_indices.append(i)

    if len(activator_indices) < 2:
        return []

    activator_indices.sort(key=lambda i: -compute_effective_frequency(entries[i], geo.db))

    candidates = []
    r_positions = list(geo.positions(r_name))
    rng.shuffle(r_positions)

    for p_r in r_positions:
        if len(candidates) >= max_candidates or time.monotonic() >= deadline:
            break

        fixed_items = {r_idx: _entry(entries[r_idx], p_r)}
        filled_mask = p_r.mask

        for a_idx in activator_indices[:3]:
            a_name = entries[a_idx]['id']
            a_opts = list(geo.positions(a_name))
            rng.shuffle(a_opts)

            best_p = None
            best_score = -1.0
            for ap in a_opts:
                if ap.mask & filled_mask:
                    continue
                if p_r.stars and (p_r.stars[0] & ap.mask):
                    score = compute_effective_frequency(entries[a_idx], geo.db) + 2.0
                    if score > best_score:
                        best_score = score
                        best_p = ap

            if best_p is not None:
                fixed_items[a_idx] = _entry(entries[a_idx], best_p)
                filled_mask |= best_p.mask

        if len(fixed_items) < 2:
            continue

        pack_deadline = min(deadline, time.monotonic() + 0.8)
        all_bags = _pack_bags(entries, geo, rng, pack_deadline)
        if all_bags is None:
            continue

        bag_mask = sum(geo.position(b).mask for b in all_bags.values())
        if filled_mask & ~bag_mask:
            continue

        all_fixed = dict(all_bags)
        all_fixed.update(fixed_items)

        repair_deadline = min(deadline, time.monotonic() + 1.5)
        res = repair(entries, geo, rng, repair_deadline, fixed=all_fixed)
        if res is not None:
            b = _serialize(state, entries, res[0], res[1], 'round13_freq_resonance')
            if validate_layout(b['items'], geo.db).valid:
                candidates.append(b)

    return candidates


def solve(
    payload: Dict[str, Any], db: Dict[str, Any], chars: Dict[str, Any], *,
    checkpoint: str, opponents: List[Dict[str, Any]], seed: int = 1,
    seconds: float = 30., combat_workers: int = 1, fights: int = 128,
    split_digest: Optional[str] = None
) -> Dict[str, Any]:
    """
    Round 13 在线求解器入口：
    严格遵守 30 秒预算，多通道并行生成 + 两阶段实战反馈 LNS + 多阶段锦标赛决斗。
    """
    import torch
    from simulator.gd_core_engine import runtime_data
    from .inference import validate_request
    from .repair_policy import PolicyAdapter

    start_time = time.monotonic()
    search_deadline = start_time + min(seconds * 0.70, 21.0)  # 留出 9-10 秒给 128 场全量对局确认
    final_deadline = start_time + seconds

    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('invalid time budget')

    torch.set_num_threads(1)
    runtime = runtime_data()
    state = {k: v for k, v in payload.items() if k not in ('items', 'storage', 'human_reference')}
    state.update(items=[unpositioned(e) for e in validate_request(payload, db, runtime)], storage=[])

    pool = [o for o in opponents if o['round'] == state['round']
            and (not state.get('run') or o.get('run') != state['run'])
            and (not state.get('group') or o.get('group') != state['group'])]
    if not pool:
        raise ValueError('no independent round-matched opponents')

    geo = Geometry(db, runtime)
    policy = PolicyAdapter(checkpoint, db, runtime, state, split_digest=split_digest) if checkpoint else None
    rng = random.Random(seed + 12001)

    workers = CombatPool(combat_workers) if combat_workers > 1 else None
    batch_fn = workers.batch if workers else None

    try:
        # 通道 1：核心武器与速度背包复合骨架 (0.5s ~ 2.0s)
        t_w = min(search_deadline, time.monotonic() + 2.5)
        mega_cands = generate_composite_megablocks(state, geo, rng, max_candidates=6, deadline=t_w)

        # 通道 2：高频受体共振发生器 (0.5s ~ 1.2s)
        t_f = min(search_deadline, time.monotonic() + 1.2)
        freq_cands = generate_frequency_resonance_candidates(state, geo, rng, max_candidates=3, deadline=t_f)

        # 通道 3：两阶段实战反馈 LNS (Round 6 官方基准保障)
        t_lns1 = min(search_deadline, time.monotonic() + 4.5)
        cands1, _ = improve(
            state, db, runtime, seed=seed, policy=policy, count=10,
            seconds=max(0.5, t_lns1 - time.monotonic())
        )
        shortlist_1 = [cands1[i] for i in shortlist(cands1, geo, min(6, len(cands1)), seed + 103)]

        # 初筛：3 场实机初赛决斗，筛选出战力最佳的 2 个父本
        prelim_deadline = min(search_deadline, time.monotonic() + 2.5)
        _, prelim = race(
            shortlist_1, pool, db, chars, seed=seed + 3000017,
            deadline=prelim_deadline, stages=(3,), batch_fn=batch_fn
        )
        ranked = sorted(
            prelim['results'],
            key=lambda r: r['win_rate'] if r['win_rate'] is not None else -1,
            reverse=True
        )
        parents = [r['layout'] for r in ranked[:2] if r.get('fights', 0) > 0]

        # 第二轮 LNS：基于实战优胜父本进行突变精炼
        cands2 = []
        if parents and time.monotonic() < search_deadline - 5.0:
            t_lns2 = min(search_deadline - 5.0, time.monotonic() + 3.0)
            cands2, _ = improve(
                state, db, runtime, seed=seed + 200003, count=8,
                seconds=max(0.5, t_lns2 - time.monotonic()),
                policy=policy, initial_layouts=parents
            )

        # 合并所有通道候选盘面并按布局去重
        candidate_pool = []
        seen = set()
        for b in (mega_cands + freq_cands + cands2 + shortlist_1):
            k = layout_key(b)
            if k not in seen:
                seen.add(k)
                candidate_pool.append(b)

        if not candidate_pool:
            candidate_pool = cands1[:4]

        # 候选池控制在 8 个以内，确保锦标赛在预算内收敛
        candidate_pool = candidate_pool[:8]

        # 实战决斗锦标赛 (Tournament Race)
        tournament_deadline = min(search_deadline, time.monotonic() + 6.0)
        winner, selection = race(
            candidate_pool, pool, db, chars, seed=seed,
            deadline=tournament_deadline, stages=(6, 16, 64), batch_fn=batch_fn,
            ranker=margin_rank
        )

        # 终极 128 场全量独立实机对局复核 (Confirm)
        evidence = confirm(
            winner, pool, db, chars, seed=seed + 1000003, fights=fights,
            deadline=final_deadline, batch_fn=batch_fn
        )

    finally:
        if workers:
            workers.close()

    check_snapshot(winner, state, db, geo.required)
    elapsed = time.monotonic() - start_time

    return {
        'status': 'ok',
        'game_version': '1.1.9',
        'board': [7, 9],
        'layout': winner['items'],
        'storage': winner.get('storage', []),
        'evaluation': evidence,
        'search': {
            'generator': VERSION,
            'megablock_candidates': len(mega_cands),
            'frequency_candidates': len(freq_cands),
            'total_candidates': len(candidate_pool),
            'selection': selection,
            'elapsed_seconds': elapsed,
            'time_budget_seconds': seconds
        },
        'fingerprints': {**fingerprints(), 'split': policy.split_digest if policy else None},
        'notice': None if evidence['fights'] else '未完成独立战斗确认'
    }
