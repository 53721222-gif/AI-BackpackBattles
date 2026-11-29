"""
backpack_ai/deep_offline_rl.py
离线深度强化学习与骨架引导搜索优化器 (Deep Offline RL & Skeleton Optimizer)
彻底打破 30s 束缚，基于 1:1 确定性 gd_core 模拟器进行深层拓扑探索。
"""
from __future__ import annotations

import time
import math
import random
import copy
from typing import Dict, List, Tuple, Any

from .board import is_bag, validate_layout, occupied
from .budget import battle, confirm
from .lns import Geometry, _entry, _index_layout, _quarter_turn, repair
from .provenance import layout_key, unpositioned


# 关键核心武器与收益最高的特殊背包映射
HIGH_TIER_WEAPONS = {
    'Halberd', 'Holy Spear', 'Eggscalibur', 'Bloodthorne', 'Double Axe',
    'Busted Blade', 'Darksaber', 'Lightsaber', 'Falcon Blade', 'Flame Whip',
    'War Scythe', 'Death Scythe', 'Prismatic Sword', 'Katana', 'Null Blade'
}

SPECIAL_BAG_TYPES = {
    'Fanny Pack', 'Ranger Bag', 'Stamina Sack', 'Protective Purse',
    'Berserker Bag', 'Toolbox', 'Vineweave Basket', 'Engineer Box'
}


def identify_primary_engine(entries: List[Dict[str, Any]], geo: Geometry) -> Tuple[int, List[int]]:
    """识别当前库存的主力核心武器与匹配的特殊背包"""
    weapon_indices = []
    bag_indices = []
    
    for i, e in enumerate(entries):
        name = e['id']
        if name in HIGH_TIER_WEAPONS:
            weapon_indices.append(i)
        elif name in SPECIAL_BAG_TYPES:
            bag_indices.append(i)
            
    if not weapon_indices:
        # 退化：按 importance 选攻击力最高的武器
        weapon_indices = [
            i for i, e in enumerate(entries)
            if not is_bag(geo.db, e['id']) and float(geo.db[e['id']].get('cd') or 0) > 0
        ]
        weapon_indices.sort(key=lambda i: -geo.importance(entries[i]))
        
    primary_weapon = weapon_indices[0] if weapon_indices else None
    return primary_weapon, bag_indices


def build_skeleton_composite(primary_idx: int, special_bag_indices: List[int], entries: List[Dict[str, Any]], geo: Geometry):
    """
    将主力核心武器与其可享受的特殊背包（如腰包）预先在局部坐标系中绑定，
    确保核心武器必须紧密覆盖特殊背包的支撑格。
    """
    if primary_idx is None:
        return None
        
    weapon_entry = entries[primary_idx]
    weapon_name = weapon_entry['id']
    
    # 尝试不同旋转下的武器占格
    valid_anchor_pairs = []
    for rot in (0, 90, 180, 270):
        w_occ = occupied(geo.db, weapon_name, 0, 0, rot)
        w_mask = sum(1 << (9 * (r + 3) + (c + 3)) for r, c in w_occ) # 局部偏移坐标
        valid_anchor_pairs.append((rot, w_occ, w_mask))
        
    return {
        'weapon_idx': primary_idx,
        'weapon_name': weapon_name,
        'special_bags': special_bag_indices,
        'variants': valid_anchor_pairs
    }


class DeepOfflineOptimizer:
    """
    离线深度强化优化器：
    利用多起点启发式骨架生成 + 基于真实对局胜率及 Margin 的自适应退火强化搜索 (Simulated Annealing RL)
    """
    def __init__(self, db, chars, geo: Geometry, pool, seed=647):
        self.db = db
        self.chars = chars
        self.geo = geo
        self.pool = pool
        self.seed = seed
        self.battle_cache = {}
        
    def evaluate_board(self, board, fights=16) -> float:
        """评估盘面实力：胜率 + 0.25 * 归一化血量差"""
        key = layout_key(board)
        if key in self.battle_cache and len(self.battle_cache[key]) >= fights:
            outcomes, margins = self.battle_cache[key][:fights], self.battle_cache[key + '_m'][:fights]
        else:
            outcomes = []
            margins = []
            for i in range(fights):
                opp = self.pool[(self.seed + i) % len(self.pool)]
                battle_seed = self.seed + 10007 * (i + 1)
                res = battle(board, opp, self.db, self.chars, battle_seed)
                if res is not None:
                    win = res[0]
                    hp_margin = res[1].get('margin', 0.0)
                    outcomes.append(win)
                    margins.append(hp_margin)
            self.battle_cache[key] = outcomes
            self.battle_cache[key + '_m'] = margins
            
        if not outcomes:
            return 0.0
        win_rate = sum(outcomes) / len(outcomes)
        avg_margin = sum(margins) / len(margins) if margins else 0.0
        norm_margin = max(-1.0, min(1.0, avg_margin / 50.0))
        return win_rate + 0.25 * norm_margin

    def generate_co_placed_initial(self, state: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
        """生成具备骨架协同（武器与特殊背包捆绑）的高质量初始候选"""
        entries = state['items']
        primary_w, special_bags = identify_primary_engine(entries, self.geo)
        
        # 提取所有包与普通物品
        bag_indices = [i for i, e in enumerate(entries) if is_bag(self.geo.db, e['id'])]
        item_indices = [i for i, e in enumerate(entries) if not is_bag(self.geo.db, e['id'])]
        
        # 如果有核心武器与特殊背包，强制联合摆放
        best_board = None
        best_score = -999.0
        
        for attempt in range(8):
            fixed = {}
            forbidden_empty_mask = 0
            
            # 1. 尝试将主力武器横跨特殊背包（例如 Halberd / Holy Spear 横跨多个 Fanny Pack）
            if primary_w is not None and special_bags:
                w_entry = entries[primary_w]
                w_name = w_entry['id']
                # 尝试随机中心位置
                r_w = rng.randint(2, 4)
                c_w = rng.randint(2, 5)
                rot_w = rng.choice([0, 90, 180, 270])
                
                # 检查武器在棋盘边界内
                w_cells = occupied(self.geo.db, w_name, r_w, c_w, rot_w)
                if all(0 <= r < 7 and 0 <= c < 9 for r, c in w_cells):
                    fixed[primary_w] = _entry(w_entry, self.geo.position_from_coords(r_w, c_w, rot_w, w_name))
                    
                    # 武器有 affects_empty 机制（如神圣长矛、长戟），保护枪尖前面的空位
                    if self.geo.affects_empty(w_name):
                        pos = self.geo.position_from_coords(r_w, c_w, rot_w, w_name)
                        star_mask = pos.stars[0] if pos.stars else 0
                        forbidden_empty_mask |= star_mask
                    
                    # 将特殊背包尽可能紧密排在武器脚下
                    used_cells = set(w_cells)
                    bag_cells_occupied = set()
                    
                    # 优先摆放特殊背包
                    cur_bag_support = set()
                    for b_idx in special_bags:
                        b_name = entries[b_idx]['id']
                        # 寻找能够支撑武器或者紧贴武器的位置
                        b_options = [p for p in self.geo.positions(b_name)]
                        rng.shuffle(b_options)
                        
                        best_p = None
                        best_overlap = -1
                        for p in b_options:
                            p_cells = occupied(self.geo.db, b_name, p.row, p.col, p.rotation)
                            # 背包不能重叠
                            if any((r, c) in bag_cells_occupied for r, c in p_cells):
                                continue
                            # 计算与武器的重合度
                            overlap = sum(1 for (r, c) in p_cells if (r, c) in used_cells)
                            if overlap > best_overlap:
                                best_overlap = overlap
                                best_p = p
                                if overlap >= len(p_cells):
                                    break
                                    
                        if best_p is not None:
                            fixed[b_idx] = _entry(entries[b_idx], best_p)
                            p_cells = occupied(self.geo.db, b_name, best_p.row, best_p.col, best_p.rotation)
                            bag_cells_occupied.update(p_cells)
                            cur_bag_support.update(p_cells)

            # 2. 补全剩余普通背包
            remaining_bags = [i for i in bag_indices if i not in fixed]
            # 贪心扩展背包紧凑边界
            for b_idx in remaining_bags:
                b_name = entries[b_idx]['id']
                b_options = [p for p in self.geo.positions(b_name)]
                rng.shuffle(b_options)
                for p in b_options:
                    p_cells = occupied(self.geo.db, b_name, p.row, p.col, p.rotation)
                    if not any((r, c) in bag_cells_occupied for r, c in p_cells):
                        fixed[b_idx] = _entry(entries[b_idx], p)
                        bag_cells_occupied.update(p_cells)
                        break
                        
            # 如果背包摆全，则调用强化 repair 填充剩余普通物品
            if len([i for i in bag_indices if i in fixed]) == len(bag_indices):
                board_candidate = repair(fixed, entries, self.geo, rng, time.monotonic() + 5.0)
                if board_candidate is not None:
                    # 检查是否合法
                    audit_res = validate_layout(board_candidate['items'], self.geo.db)
                    if audit_res.valid:
                        score = self.evaluate_board(board_candidate, fights=12)
                        if score > best_score:
                            best_score = score
                            best_board = board_candidate
                            
        return best_board

    def optimize_offline(self, state: Dict[str, Any], initial_board: Dict[str, Any], 
                         iterations: int = 120, max_time_seconds: float = 300.0) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        离线深度强化优化主循环：
        以初始骨架盘为起点，进行自适应模拟退火探索。
        """
        start_time = time.monotonic()
        deadline = start_time + max_time_seconds
        
        current_board = initial_board
        current_score = self.evaluate_board(current_board, fights=16)
        
        best_board = current_board
        best_score = current_score
        
        history = [(0, current_score)]
        entries = state['items']
        rng = random.Random(self.seed + 42)
        
        temp = 0.25 # 初始退火温度
        cooling_rate = 0.96
        
        for it in range(1, iterations + 1):
            if time.monotonic() >= deadline:
                break
                
            # 策略动作选择：
            # 1. 局部核心簇重构 (30%)
            # 2. 边缘杂物与储物箱置换 (40%)
            # 3. 特殊背包微调与位置交换 (30%)
            action_type = rng.choice(['cluster', 'storage_swap', 'bag_nudge'])
            neighbor_board = None
            
            active, _ = _index_layout(entries, current_board)
            
            if action_type == 'storage_swap':
                # 主动将低效高耗耐小武器或无联动杂物置入 storage
                items_on_board = [i for i, e in active.items() if not is_bag(self.geo.db, e['id'])]
                if items_on_board:
                    # 选一个低重要性或低连接度的物品移除
                    to_remove = min(items_on_board, key=lambda i: self.geo.importance(entries[i]))
                    fixed = {i: e for i, e in active.items() if i != to_remove}
                    neighbor_board = repair(fixed, entries, self.geo, rng, time.monotonic() + 2.0)
                    
            elif action_type == 'cluster':
                # 围绕核心武器重组周围 3~5 个联动件
                primary_w, _ = identify_primary_engine(entries, self.geo)
                if primary_w in active:
                    w_pos = self.geo.position(active[primary_w])
                    star_mask = w_pos.stars[0] if w_pos.stars else 0
                    # 找出落在星位上的物品
                    affected = [i for i, e in active.items() if not is_bag(self.geo.db, e['id']) and i != primary_w and (self.geo.position(e).mask & star_mask)]
                    # 释放这些物品重新填充
                    fixed = {i: e for i, e in active.items() if i not in affected}
                    neighbor_board = repair(fixed, entries, self.geo, rng, time.monotonic() + 2.0)
                    
            else:
                # 随机局部置换
                items_on_board = [i for i, e in active.items() if not is_bag(self.geo.db, e['id'])]
                if len(items_on_board) >= 2:
                    sample_remove = rng.sample(items_on_board, min(4, len(items_on_board)))
                    fixed = {i: e for i, e in active.items() if i not in sample_remove}
                    neighbor_board = repair(fixed, entries, self.geo, rng, time.monotonic() + 2.0)
                    
            if neighbor_board is None:
                continue
                
            audit_res = validate_layout(neighbor_board['items'], self.geo.db)
            if not audit_res.valid:
                continue
                
            # 评估邻域解
            neighbor_score = self.evaluate_board(neighbor_board, fights=16)
            
            # Metropolis 接受准则
            delta = neighbor_score - current_score
            if delta > 0 or math.exp(delta / max(1e-4, temp)) > rng.random():
                current_board = neighbor_board
                current_score = neighbor_score
                
                if current_score > best_score:
                    best_score = current_score
                    best_board = neighbor_board
                    
            temp *= cooling_rate
            history.append((it, best_score))
            
        elapsed = time.monotonic() - start_time
        return best_board, {
            'iterations': it,
            'elapsed_seconds': elapsed,
            'initial_score': history[0][1],
            'final_best_score': best_score,
            'history': history
        }
