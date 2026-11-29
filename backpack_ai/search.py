"""Constrained placement proposals and combat based candidate selection."""
from __future__ import annotations

import json
import math
import random
import contextlib
import io
from pathlib import Path

from .board import (COLS, ROWS, is_bag, occupied, placements,
                    to_engine_lineup, validate_layout)


def _flat_input(payload):
    items = payload.get("items")
    if not isinstance(items, list):
        raise ValueError("input.items 必须是物品数组")
    flat = []
    for i, raw in enumerate(items):
        if not isinstance(raw, dict) or not raw.get("id"):
            raise ValueError(f"items[{i}] 缺少 id")
        entry = {"id": raw["id"], "r": int(raw.get("r", raw.get("rotation", 0))) % 360}
        entry["_input_index"] = i
        if "at" in raw:
            entry["at"] = list(raw["at"])
        elif "row" in raw and "col" in raw:
            entry["at"] = [int(raw["row"]), int(raw["col"])]
        for field in ("gems", "effects", "crafted", "pd"):
            if field in raw:
                entry[field] = raw[field]
        if raw.get("in") is not None:
            entry["in"] = int(raw["in"])
        flat.append(entry)
    return flat


def _place_one(item_db, entry, target, rows, cols, rng, occupied_by_bags,
               occupied_by_items, policy_scores=None):
    candidates = list(placements(item_db, entry["id"], rows, cols))
    rng.shuffle(candidates)
    # Model scores rank positions; exploration keeps diverse layouts available.
    if policy_scores is not None:
        candidates.sort(key=lambda p: policy_scores.get(
            (p["at"][0], p["at"][1], p["r"] // 90), -1e9), reverse=True)
    for p in candidates:
        cells = occupied(item_db, p["id"], *p["at"], p["r"])
        if is_bag(item_db, p["id"]):
            if not cells.isdisjoint(occupied_by_bags):
                continue
        elif not cells <= occupied_by_bags or not cells.isdisjoint(occupied_by_items):
            continue
        target.append({**entry, **p})
        (occupied_by_bags if is_bag(item_db, p["id"]) else occupied_by_items).update(cells)
        return True
    return False


def _pack_bags(item_db, bags, rows, cols, rng, node_limit=1000000):
    """Bounded backtracking avoids rejecting feasible inventories by greedy order."""
    options=[]
    for index, entry in bags:
        placements_by_mask={}
        for placement in placements(item_db, entry['id'], rows, cols):
            cells=occupied(item_db, entry['id'], *placement['at'], placement['r'])
            mask=sum(1 << (r*cols+c) for r,c in cells)
            placements_by_mask.setdefault(mask,[]).append((placement,cells,mask))
        placements_for_bag=[]
        for variants in placements_by_mask.values():
            placements_for_bag.append(rng.choice(variants))
        rng.shuffle(placements_for_bag)
        signature=json.dumps({k:v for k,v in entry.items() if k not in
                              ('at','r','rotation','row','col','_input_index')},
                             sort_keys=True,separators=(',',':'))
        options.append((index,entry,placements_for_bag,signature))
    visited=0;failed=set();answer={}

    def place(remaining,mask):
        nonlocal visited
        if not remaining:return True
        key=(remaining,mask)
        if key in failed:return False
        # Identical bag instances are interchangeable for packing. Only branch
        # on the lowest remaining input index to avoid factorial duplicate paths.
        eligible=[];seen_signatures=set()
        for i,row in enumerate(options):
            if not (remaining & (1<<i)) or row[3] in seen_signatures:
                continue
            seen_signatures.add(row[3])
            choices=[p for p in row[2] if not mask&p[2]]
            if not choices:
                failed.add(key);return False
            eligible.append((len(choices),-len(choices[0][1]),i,choices))
        _,_,chosen,choices=min(eligible,key=lambda x:(x[0],x[1],x[2]))
        index,entry=options[chosen][:2]
        for placement,cells,bits in choices:
            visited+=1
            if visited>node_limit:return False
            answer[index]={**entry,**placement}
            if place(remaining^(1<<chosen),mask|bits):return True
            answer.pop(index,None)
        failed.add(key)
        return False

    if place((1<<len(options))-1,0):
        return answer
    return None


def propose_layout(payload, item_db, *, seed=0, count=8, policy=None,
                   item_to_idx=None, rows=ROWS, cols=COLS):
    if int(payload.get("version", 1)) not in (1, 2):
        raise ValueError("请求版本只支持 1/2")
    if payload.get("game_version", "1.1.9") != "1.1.9":
        raise ValueError("当前模拟内核仅支持 1.1.9 物品数据")
    shape = payload.get("board", [rows, cols])
    if list(shape) != [rows, cols]:
        raise ValueError("摆盘 AI 固定使用 7 行 x 9 列棋盘")
    source = _flat_input(payload)
    unknown = sorted({e["id"] for e in source if e["id"] not in item_db})
    if unknown:
        raise ValueError("未知物品: " + ", ".join(unknown))
    bag_area = sum(len(occupied(item_db, e['id'], 0, 0, 0)) for e in source
                   if is_bag(item_db, e['id']))
    if bag_area > rows * cols:
        raise ValueError(f"无可行布局：全部背包占格 {bag_area} 超过棋盘 {rows * cols}")
    if any(e.get("in") is not None for e in source):
        raise ValueError("当前摆盘与战斗适配器尚不支持特殊容器内部绑定 in")
    layouts = []
    for attempt in range(max(1, count)):
        rng = random.Random(seed + attempt * 104729)
        order = list(range(len(source)))
        # Bags determine extra support regions; always place them before free items.
        order.sort(key=lambda i: (source[i].get("in") is not None,
                                  not is_bag(item_db, source[i]["id"])))
        bags, ordinary, fixed, storage = [], [], [], []
        for i in order:
            e = source[i]
            if e.get("in") is not None:
                fixed.append((i, e))
            elif is_bag(item_db, e["id"]):
                bags.append((i, e))
            else:
                ordinary.append((i, e))
        rng.shuffle(ordinary)
        placed_by_index = _pack_bags(item_db,bags,rows,cols,rng)
        if placed_by_index is None:
            continue
        bag_cells=set().union(*(occupied(item_db,e['id'],*e['at'],e['r'])
                                for e in placed_by_index.values())) if placed_by_index else set()
        item_cells=set()
        if any(is_bag(item_db, e['id']) for e in storage):
            continue
        for i, e in ordinary:
            score_map = None
            if policy is not None and item_to_idx and e["id"] in item_to_idx:
                score_map = policy(e, payload)
            placed = []
            if _place_one(item_db, e, placed, rows, cols, rng,
                          bag_cells, item_cells, score_map):
                placed_by_index[i] = placed[0]
            else:
                storage.append(dict(e))
        for i, e in fixed:
            parent = placed_by_index.get(e["in"])
            if parent is None:
                storage.append(dict(e))
                continue
            pcells = occupied(item_db, parent["id"], *parent["at"], parent["r"])
            ok = False
            for p in placements(item_db, e["id"], rows, cols):
                cells = occupied(item_db, e["id"], *p["at"], p["r"])
                if pcells.issuperset(cells):
                    placed_by_index[i] = {**e, **p, "in": e["in"]}
                    ok = True
                    break
            if not ok:
                storage.append(dict(e))
        result = [{k: v for k, v in placed_by_index[i].items() if k != "_input_index"}
                  for i in sorted(placed_by_index)]
        old_to_new = {old: new for new, old in enumerate(sorted(placed_by_index))}
        for entry in result:
            if entry.get("in") is not None:
                entry["in"] = old_to_new.get(entry["in"], -1)
        # Convert input container contents into engine compatible flat v4.
        for e in result:
            e.pop("rotation", None)
        check = validate_layout(result, item_db, rows, cols)
        if check.valid:
            clean_storage = [{k:v for k,v in e.items() if k != '_input_index'} for e in storage]
            layouts.append({"items": result, "storage": clean_storage})
    if not layouts:
        raise ValueError("搜索预算内没有找到合法布局：检查全部背包占格或增加候选数")
    return layouts


def wilson(wins, n, z=1.96):
    if n <= 0:
        return [0.0, 1.0]
    p = wins / n
    d = 1 + z*z/n
    mid = (p + z*z/(2*n)) / d
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [max(0.0, mid-half), min(1.0, mid+half)]


def load_opponents(path, item_db, index_map, min_rating=300):
    from .pool import build_pool
    return build_pool(Path(path), item_db, index_map, min_rating=min_rating)[0]


def iter_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip(): yield json.loads(line)


CLASS_NAMES = ["Ranger", "Reaper", "Berserker", "Pyromancer", "Mage", "Adventurer", "Engineer"]


def select_with_reference(results):
    """Retain the reference unless paired discordances support an improvement.

    A Wilson interval on the discordant-pair win fraction is a conservative
    approximate sign-test guard. Bonferroni correction accounts for comparing
    multiple candidates to the same reference; it is not a guarantee of gain.
    """
    from statistics import NormalDist
    reference = next((r for r in results if r['layout'].get('method') == 'human'), None)
    if reference is None:
        chosen = max(results, key=lambda r:r['wins'])
        return {**chosen, 'reference_guard': {'available': False}}
    z = NormalDist().inv_cdf(1 - .05/(2*max(1, len(results)-1)))
    eligible = [reference];comparisons=[]
    for result in results:
        if result is reference:
            continue
        differences = [a-b for a,b in zip(result['outcomes'], reference['outcomes'])]
        better = sum(d>0 for d in differences);worse = sum(d<0 for d in differences)
        interval = wilson(better, better+worse, z)
        supported = interval[0] > .5
        comparisons.append({'method': result['layout'].get('method'),
                            'paired_better': better, 'paired_worse': worse,
                            'discordant_win_fraction_interval': interval,
                            'supported_improvement': supported})
        if supported:
            eligible.append(result)
    chosen = max(eligible, key=lambda r:r['wins'])
    return {**chosen, 'reference_guard': {'available': True,
            'kept_reference': chosen is reference, 'comparisons': comparisons,
            'method': 'paired discordance Wilson interval, Bonferroni family alpha=0.05'}}


def score_candidates(layouts, payload, opponents, item_db, character_db,
                     fights=12, seed=1):
    opponents = [o for o in opponents if int(o.get("round", -1)) == int(payload["round"])]
    if not opponents:
        raise ValueError(f"对手池没有第 {payload['round']} 回合的 rating>=300 阵容")
    from simulator.gd_core_engine import GDCoreEngine
    rng = random.Random(seed)
    opponent_weights = [float(o.get("pool_weight", 1)) for o in opponents]
    battle_pool = rng.choices(opponents, weights=opponent_weights, k=fights)
    results = []
    for candidate in layouts:
        wins = 0
        outcomes = []
        per = {name: [0, 0] for name in CLASS_NAMES}
        for i, opponent in enumerate(battle_pool):
            opp_class = opponent["character"]
            battle_seed = seed + i
            player = to_engine_lineup({**payload, **candidate}, character=payload["character"],
                                      round_no=payload["round"],
                                      class_modifiers=payload.get("class_modifiers", {}))
            engine_opponent = to_engine_lineup(
                opponent, character=opponent["character"], round_no=opponent["round"],
                class_modifiers=opponent.get("class_modifiers", {}),
                name=opponent.get("name", "opponent"))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    eng = GDCoreEngine(player, engine_opponent, item_db, character_db,
                                       seed=battle_seed, max_time=180).run()
                if not eng.fight_ended:
                    raise RuntimeError('战斗超过内核预算，拒绝将未结束对局记为负样本')
            except Exception as exc:
                raise ValueError(
                    "当前双方快照无法由 gd_core 内核模拟 "
                    f"(character={opp_class}, round={opponent['round']}, "
                    f"name={opponent.get('name', 'unknown')}): "
                    f"{type(exc).__name__}: {exc}") from exc
            won = int(eng.player_wins())
            wins += won
            outcomes.append(won)
            per[opp_class][0] += won; per[opp_class][1] += 1
        results.append({"layout": candidate, "wins": wins, "fights": fights,
                        "outcomes": outcomes,
                        "win_rate": wins / fights, "confidence_95": wilson(wins, fights),
                        "by_class": {k: {"wins": v[0], "fights": v[1],
                                         "win_rate": v[0]/v[1] if v[1] else None,
                                         "confidence_95": wilson(*v)} for k,v in per.items()}})
    return select_with_reference(results)
