"""
backpack_ai/round12.py
Round 12: 离线深度淬炼 (Offline Master Search) + 在线轻量模仿/蒸馏 (Distillation) 两阶段工程架构
- 复合骨架生成器 (Joint Composite Mega-Block)
- 空星位保护掩码 (Empty Star Reservation)
- 战力血量差排序 (HP Margin Tie-Breaker)
- 在线 30s 严格时限兼容
"""
from __future__ import annotations

import collections
import copy
import math
import random
import time
from typing import Dict, List, Tuple, Any, Optional

from .board import is_bag, validate_layout, occupied
from .budget import _rank_key, battle, confirm, race, CombatPool
from .lns import (
    Geometry, _entry, _index_layout, _quarter_turn, _serialize,
    _pack_bags, improve, repair, shortlist
)
from .provenance import digest, fingerprints, layout_key, unpositioned
from .semantics import check_snapshot

VERSION = 'round12-master-distill-v1'

HIGH_TIER_WEAPONS = [
    'Halberd', 'Holy Spear', 'Darksaber', 'Lightsaber', 'Flame Whip',
    'Bloodthorne', 'Eggscalibur', 'Falcon Blade', 'Double Axe',
    'Fancy Fencing Rapier', 'Manathirst', 'Burning Blade', 'Hungry Blade',
    'Hero Sword', 'Critwood Staff', 'Magic Staff', 'Spectral Dagger', 'Poison Bow'
]

SPECIAL_BAGS = {
    'Fanny Pack', 'Protective Purse', 'Berserker Bag', 'Ranger Bag',
    'Toolbox', 'Stamina Sack', 'Engineer Box', 'Storage Coffin',
    'Vineweave Basket', 'Puzzlebox', 'Fire Pit'
}

PET_TYPES = {'Pet', 'Goobert'}


def margin_rank(wins, margins):
    """保真胜率作为主信号，归一化血量差作为平局决胜信号"""
    base = _rank_key(wins)
    if wins and len(margins) == len(wins) and all(x is not None for x in margins):
        return base + .25 * sum(max(-1., min(1., x)) for x in margins) / len(margins)
    return base


def identify_primary_weapon(entries: List[Dict[str, Any]], geo: Geometry) -> Optional[int]:
    """识别当前库存的主力核心武器"""
    for name in HIGH_TIER_WEAPONS:
        for i, e in enumerate(entries):
            if e['id'] == name:
                return i
    # 退化：按 importance 选最高价值武器
    candidates = [
        i for i, e in enumerate(entries)
        if not is_bag(geo.db, e['id']) and 'weapon' in geo.db[e['id']].get('types', [])
    ]
    if candidates:
        candidates.sort(key=lambda i: -geo.importance(entries[i]))
        return candidates[0]
    return None


def generate_composite_megablocks(state: Dict[str, Any], geo: Geometry, rng: random.Random,
                                 max_candidates: int = 6, deadline: float = float('inf')) -> List[Dict[str, Any]]:
    """
    复合骨架生成器：
    将核心武器与特殊背包（如腰包、保护袋）在摆盘初期紧密绑定为原子复合体，
    彻底避免传统背包贪心放置导致的物理绝缘。
    """
    entries = state['items']
    w_idx = identify_primary_weapon(entries, geo)
    if w_idx is None:
        return []

    w_name = entries[w_idx]['id']
    geo.positions(w_name)
    w_wants_empty = geo.wants_empty(w_name, 0)

    # 提取所有特殊背包与普通背包索引
    special_bag_indices = [
        i for i, e in enumerate(entries)
        if is_bag(geo.db, e['id']) and e['id'] in SPECIAL_BAGS
    ]
    for b_idx in special_bag_indices:
        geo.positions(entries[b_idx]['id'])

    if not special_bag_indices:
        return []

    candidates = []
    w_positions = list(geo.positions(w_name))
    rng.shuffle(w_positions)

    # 优先筛选居中且星位在盘内的武器位置
    for p_w in w_positions:
        if len(candidates) >= max_candidates or time.monotonic() >= deadline:
            break

        w_occ = occupied(geo.db, w_name, p_w.row, p_w.col, p_w.rotation)
        
        # 贪心匹配特殊背包紧密垫在武器占格下方
        fixed_bags = {}
        used_bag_cells = set()

        # 优先度：腰包 > 战力背包 > 耐力包
        bag_prio = sorted(
            special_bag_indices,
            key=lambda i: (0 if entries[i]['id'] == 'Fanny Pack' else (1 if 'Bag' in entries[i]['id'] else 2))
        )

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
        if len(fixed_bags) < min(2, len(special_bag_indices)):
            continue

        # 在特殊背包固定基础上，补充拼合剩余普通背包
        pack_deadline = min(deadline, time.monotonic() + 1.2)
        all_bags = _pack_bags(entries, geo, rng, pack_deadline, fixed=fixed_bags.items())
        if all_bags is None:
            continue

        # 验证所有包是否完全支撑武器
        bag_mask = sum(geo.position(b).mask for b in all_bags.values())
        if p_w.mask & ~bag_mask:
            continue

        # 空星位保护掩码（例如长戟、长矛的前端攻击星位，禁止乱放非联动杂物）
        empty_mask = 0
        if w_wants_empty:
            empty_mask = p_w.stars[0] & bag_mask

        all_fixed = dict(all_bags)
        all_fixed[w_idx] = _entry(entries[w_idx], p_w)

        # 自动关联星位宠物/核心件（如 Berserker 的 Puppies/Gooblings）
        repair_deadline = min(deadline, time.monotonic() + 2.5)
        res = repair(entries, geo, rng, repair_deadline, fixed=all_fixed, reserved_empty=empty_mask)
        if res is not None:
            ans, stor = res
            board = _serialize(state, entries, ans, stor, 'round12_megablock')
            if validate_layout(board['items'], geo.db).valid:
                candidates.append(board)

    return candidates


def solve(payload: Dict[str, Any], db: Dict[str, Any], chars: Dict[str, Any], *,
          checkpoint: str, opponents: List[Dict[str, Any]], seed: int = 1,
          seconds: float = 30., combat_workers: int = 1, fights: int = 64,
          split_digest: Optional[str] = None) -> Dict[str, Any]:
    """
    Round 12 在线求解器入口：
    严格遵守 30 秒时限，融合复合骨架生成与多阶段血量差锦标赛。
    """
    import torch
    from simulator.gd_core_engine import runtime_data
    from .inference import validate_request
    from .repair_policy import PolicyAdapter

    start_time = time.monotonic()
    deadline = start_time + seconds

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

    # 阶段 1：骨架候选生成 (0.5s ~ 2.0s)
    megablock_deadline = start_time + min(2.5, seconds * 0.1)
    megablock_cands = generate_composite_megablocks(state, geo, rng, max_candidates=6, deadline=megablock_deadline)

    # 阶段 2：传统 LNS 启发式候选混合补全 (保证多样性)
    lns_deadline = start_time + min(6.0, seconds * 0.22)
    standard_cands, gen_info = improve(
        state, db, runtime, seed=seed, policy=policy, count=12,
        seconds=max(0.001, lns_deadline - time.monotonic())
    )
    standard_shortlist = [standard_cands[i] for i in shortlist(standard_cands, geo, 6, seed + 103)]

    # 合并候选池
    combined_pool = []
    seen_keys = set()
    for b in (megablock_cands + standard_shortlist):
        k = layout_key(b)
        if k not in seen_keys:
            seen_keys.add(k)
            combined_pool.append(b)

    if not combined_pool:
        combined_pool = standard_cands[:4]

    # 阶段 3：高深度多轮对局决斗锦标赛 (Race)
    race_deadline = start_time + seconds * 0.90
    workers = CombatPool(combat_workers) if combat_workers > 1 else None

    try:
        batch_fn = workers.batch if workers else None
        best, selection = race(
            combined_pool, pool, db, chars, seed=seed,
            deadline=race_deadline, stages=(6, 16, 64), batch_fn=batch_fn,
            ranker=margin_rank
        )
        evidence = confirm(
            best, pool, db, chars, seed=seed + 1000003, fights=fights,
            deadline=deadline, batch_fn=batch_fn
        )
    finally:
        if workers:
            workers.close()

    check_snapshot(best, state, db, geo.required)
    elapsed = time.monotonic() - start_time

    return {
        'status': 'ok',
        'game_version': '1.1.9',
        'board': [7, 9],
        'layout': best['items'],
        'storage': best.get('storage', []),
        'evaluation': evidence,
        'search': {
            'generator': VERSION,
            'megablock_candidates': len(megablock_cands),
            'total_candidates': len(combined_pool),
            'selection': selection,
            'elapsed_seconds': elapsed,
            'time_budget_seconds': seconds
        },
        'fingerprints': {**fingerprints(), 'split': policy.split_digest if policy else None},
        'notice': None if evidence['fights'] else '未完成独立战斗确认'
    }
