"""Diagnostic exam only. Named cases are never imported by the placement solver."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import time

from backpack_ai.provenance import digest, unpositioned
from backpack_v2.gems import gem_id, gem_inventory, socket_catalog
from backpack_v2.semantics import get_catalog, D_ITEM_CONT, TYPE_INDEX

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/backpack_v2/stage0"


# These assertions describe the exam, not actions or classifiers in the solver.
CASES = [
    dict(id="01-snake-scythe", name="蛇蛇战镰", required=["Snake", "War Scythe", "King Goobert", "Djinn Lamp", "Corrupted Crystal", "Mana Orb"], rules=[
        dict(kind="cells", src="Snake", minimum=5),
        dict(kind="edge", src="Snake", target_type="pet", minimum=3),
        dict(kind="gem", src="King Goobert", gem="Corrupted Crystal", minimum=1),
        dict(kind="edge", src="Djinn Lamp", dst=["War Scythe"], minimum=1),
        dict(kind="edge", src="War Scythe", dst=["Snake", "Poison Frog", "Fly Agaric"], minimum=2)],
         dynamic=[dict(source="Djinn Lamp", event="DamageBuff", minimum=1)]),
    dict(id="02-cards", name="打牌不愈", required=["Frog Prince", "Darkest Lotus", "Staff of Unhealing", "Deck of Cards", "Mana Orb"], rules=[
        dict(kind="all_cards", src="Deck of Cards", minimum=1),
        dict(kind="chain", src="Darkest Lotus", minimum=1),
        dict(kind="edge", src="Frog Prince", dst=["Darkest Lotus"], minimum=1),
        dict(kind="edge", src="Frog Prince", dst=["Mana Orb"], minimum=1)],
         dynamic=[dict(source="Darkest Lotus", event="Activation", minimum=1), dict(source="Frog Prince", event="Activation", minimum=1)],
         note="检查莲花翻出和青蛙启动；现有日志不把不愈伤害可靠归到法杖，暂不判该伤害数值。"),
    dict(id="03-flame-whip", name="火鞭炒火", required=["Flame Whip", "Pine Protector", "Paradise Birb", "Wolpertinger"], rules=[
        dict(kind="edge", src="Pine Protector", target_type="food", minimum=2),
        dict(kind="edge", src="Paradise Birb", dst=["Flame Whip", "Pine Protector"], minimum=2)],
         dynamic=[dict(source="Flame Whip", event="Heat", minimum=1)],
         note="考供刺→命中转火→复制与回耐闭环；真实库存没有国王黏黏，不考该生存分支。"),
    dict(id="04-forest-spear", name="森林巨龙/圣矛", required=["Forest Dragon", "Holy Spear", "Holy Armor", "Falcon Blade"], rules=[
        dict(kind="edge", src="Forest Dragon", target_type="nature", minimum=3),
        dict(kind="edge", src="Holy Armor", target_type="holy", minimum=2),
        dict(kind="edge", src="Falcon Blade", dst=["Forest Dragon", "Holy Spear"], minimum=2),
        dict(kind="effective_stars", src="Holy Spear", minimum=4)], dynamic=[]),
    dict(id="05-engineer", name="工程师电路", required=["Holy Spear", "Battery", "Charge Splitter", "Coil", "Chrome Cube", "Djinn Lamp"], rules=[
        dict(kind="powered", src="Charge Splitter", minimum=1),
        dict(kind="powered", src="Coil", minimum=1),
        dict(kind="edge", src="Chrome Cube", dst=["Holy Spear"], minimum=1),
        dict(kind="edge", src="Djinn Lamp", dst=["Holy Spear"], minimum=1)],
         dynamic=[dict(source="Djinn Lamp", event="DamageBuff", minimum=1)],
         note="电路静态可达与神灯加伤可检查；Coil 使用 miniActivate，现有激活日志不能直接证明其触发次数。"),
    dict(id="06-spicy-pan", name="火辣金锅", required=["Eggscalibur", "Spicy Banana", "Banana", "Mana Orb", "Paradise Birb"], rules=[
        dict(kind="edge", src="Spicy Banana", dst=["Banana"], minimum=2),
        dict(kind="edge", src="Eggscalibur", dst=["Banana"], minimum=2),
        dict(kind="edge", src="Mana Orb", dst=["Eggscalibur", "Spicy Banana", "Banana"], minimum=2),
        dict(kind="edge", src="Paradise Birb", dst=["Spicy Banana"], minimum=1)],
         dynamic=[dict(source="Eggscalibur", event="Activation", minimum=2), dict(source="Spicy Banana", event="Heat", minimum=1)]),
    dict(id="07-twine", name="猎鹰龙跳", required=["Dragon Knight", "Twine", "Falcon Blade"], rules=[
        dict(kind="reciprocal", src="Dragon Knight", dst=["Twine"], minimum=2),
        dict(kind="edge", src="Falcon Blade", dst=["Dragon Knight"], minimum=1)],
         dynamic=[dict(source="Twine", event="Activation", minimum=2), dict(source="Dragon Knight", event="Activation", minimum=2)]),
    dict(id="08-steel-daggers", name="钢龙铜指虎锤匕", required=["Steel Dragon", "Spectral Dagger", "Hammer", "Brass Knuckles", "Mana Orb"], rules=[
        dict(kind="edge", src="Steel Dragon", dst=["Spectral Dagger"], minimum=2),
        dict(kind="edge", src="Mana Orb", dst=["Spectral Dagger", "Hammer", "Brass Knuckles"], minimum=2)],
         dynamic=[dict(source="Spectral Dagger", event="Activation", minimum=2)]),
    dict(id="09-poison-spear", name="毒矛冰", required=["Cursed Dagger", "Poison Spear", "Darksaber", "Ice Dragon", "Deck of Cards"], rules=[
        dict(kind="edge", src="Cursed Dagger", dst=["Poison Spear", "Darksaber", "Ice Dragon"], minimum=3),
        dict(kind="chain", src="Darkest Lotus", minimum=1)], dynamic=[]),
    dict(id="10-hardwood", name="投石/硬木钢", required=["Hardwood", "Amulet of Steel", "Bag of Stones", "Stone", "Stoned"], rules=[
        dict(kind="edge", src="Amulet of Steel", dst=["Hardwood"], minimum=1),
        dict(kind="edge", src="Amulet of Steel", dst=["Stoned"], minimum=1),
        dict(kind="edge", src="Bag of Stones", dst=["Stone"], minimum=2)], required_counts={"Stone": 3},
         dynamic=[dict(source="Stoned", event="Block", minimum=1), dict(source="Amulet of Steel", event="Empower", minimum=1)],
         note="原版投石护甲事件由 Stoned 发出，护符须看到该来源；一袋石头只有两个星格。"),
]


def check_rules(board, rules):
    """Evaluate general geometry predicates, with thresholds supplied by the exam."""
    cat = get_catalog()
    cb = cat.compile_board(board)
    entries = [e for e in board.get("items", []) if "at" in e and not e.get("storage")]
    ids = [e["id"] for e in entries]
    specs = [cat.spec_of(k) for k in ids]
    edges = {(int(u), int(v), int(t)) for u, v, t, f in zip(cb.edge_src, cb.edge_dst, cb.edge_type, cb.edge_feat) if f[0] > 0}
    result = []
    for rule in rules:
        kind, src, color = rule["kind"], rule["src"], rule.get("color", 0)
        values = []
        for u, entry in enumerate(entries):
            if ids[u] != src:
                continue
            targets = {v for v in range(len(entries)) if (not rule.get("dst") or ids[v] in rule["dst"])
                       and (not rule.get("target_type") or specs[v].feat[D_ITEM_CONT+TYPE_INDEX[rule["target_type"]]])}
            neighbors = {v for a, v, t in edges if a == u and t == color and v in targets}
            if kind == "edge":
                value = len(neighbors)
            elif kind == "reciprocal":
                value = sum((v, u, color) in edges for v in neighbors)
            elif kind == "gem":
                value = sum(gem_id(g) == rule["gem"] for g in entry.get("gems", []))
            elif kind == "chain":
                value = int(cb.node_struct[u, 0] > 0)
            elif kind == "powered":
                value = int(cb.node_struct[u, 2] > 0)
            elif kind == "all_cards":
                cards = [i for i, sp in enumerate(specs) if sp.is_card]
                stored = any(cat.spec_of(e["id"]).is_card for e in board.get("storage", []))
                value = int(bool(cards) and not stored and all(cb.node_struct[i, 0] for i in cards))
            elif kind in ("cells", "effective_stars"):
                value = len(neighbors) if kind == "effective_stars" else 0
                for dr, dc in specs[u].aff_cells[int(entry.get("r", 0))//90][color]:
                    r, c = entry["at"][0]+dr, entry["at"][1]+dc
                    if not (0 <= r < 7 and 0 <= c < 9):
                        continue
                    v = int(cb.item_occ[r, c])
                    if (kind == "cells" and v >= 0 and (u, v, color) in edges) or (kind == "effective_stars" and v < 0 and cb.bag_occ[r, c] >= 0):
                        value += 1
            else:
                raise ValueError(kind)
            values.append(value)
        # chain/powered ask how many named instances have the property.
        value = sum(values) if kind in ("chain", "powered") else max(values, default=0)
        result.append(dict(rule=rule, value=value, passed=value >= rule["minimum"]))
    return dict(passed=all(r["passed"] for r in result), checks=result,
                progress=sum(min(1, r["value"]/r["rule"]["minimum"]) for r in result))


def geometric_witness(reference, case, seconds=8):
    """Offline feasibility witness only; never supplied to online search or training.

    Enumerate single-item moves, optionally storing obstructing filler. No new items,
    changes to bags or gem hosts; each move must improve this exam's geometry.
    """
    from backpack_v2.board_ops import get_placement_table, item_occ_mask
    cat, table = get_catalog(), get_placement_table()
    best, score = reference, check_rules(reference, case["rules"])
    stop = time.monotonic()+seconds
    core = set(case["required"]) | {r["src"] for r in case["rules"]}
    for rule in case["rules"]:
        core.update(rule.get("dst", []))
    for _ in range(4):
        if score["passed"] or time.monotonic() > stop:
            break
        parent = best
        specs = [cat.spec_of(e["id"]) for e in parent["items"]]
        masks = [item_occ_mask(s, *e["at"], e.get("r", 0)) for e, s in zip(parent["items"], specs)]
        bagmask = 0
        for sp, mask in zip(specs, masks):
            if sp.is_bag:
                bagmask |= mask
        old_progress = score["progress"]
        for i, (entry, sp) in enumerate(zip(parent["items"], specs)):
            if sp.is_bag or entry["id"] not in core:
                continue
            for place in table.get(sp.idx):
                if time.monotonic() > stop:
                    break
                if place.occ_mask & ~bagmask:
                    continue
                blockers = [j for j, mask in enumerate(masks) if j != i and not specs[j].is_bag and mask & place.occ_mask]
                if any(parent["items"][j]["id"] in core for j in blockers):
                    continue
                entries = [deepcopy(e) for j, e in enumerate(parent["items"]) if j not in blockers]
                index = i-sum(j < i for j in blockers)
                entries[index].update(at=[place.r, place.c], r=place.rot_idx*90)
                board = {**parent, "items": entries, "storage": parent.get("storage", [])+
                         [unpositioned(parent["items"][j]) for j in blockers]}
                check = check_rules(board, case["rules"])
                if check["progress"] > score["progress"]:
                    best, score = board, check
                    if score["passed"]:
                        return best
        if score["progress"] <= old_progress:
            break
    return best if score["passed"] else None


def cold_exam(reference):
    """Remove all placement, storage assignment, instance ordering and gem-host answers."""
    gem_ids, _ = socket_catalog()
    gear, gems = [], list(reference.get("gem_pool", []))
    for e in reference["items"]+reference.get("storage", []):
        if e["id"] in gem_ids:
            gems.append(e["id"])
        else:
            gems.extend(gem_id(g) for g in e.get("gems", []) if g)
            gear.append({**unpositioned(e), "gems": []})
    out = {**reference, "items": sorted(gear, key=digest), "storage": [], "gem_pool": sorted(gems)}
    if gem_inventory(out) != gem_inventory(reference):
        raise ValueError("cold input changed inventory")
    return out


def prepare(output=OUT):
    from backpack_ai.board import validate_layout
    from backpack_ai.provenance import atomic_json
    from engine.data import load_items
    path = output / "exam.json"
    if path.exists():
        return json.loads(path.read_text())
    sources = [ROOT/"output/backpack_v2/corpus/train_boards.json",
               ROOT/"output/backpack_v2/direct119b/independent-development.json"]
    rows = [(p, st) for p in sources for st in json.loads(p.read_text()) if 16 <= st["round"] <= 18]
    chosen, used = [], set()
    db = load_items()
    for case in CASES:
        possible = []
        for p, st in rows:
            if st.get("run", st["name"]) in used:
                continue
            _, gems = gem_inventory(st)
            names = Counter(e["id"] for e in st["items"]+st.get("storage", []))+gems
            if not all(names[k] for k in case["required"]):
                continue
            if any(names[k] < n for k, n in case.get("required_counts", {}).items()):
                continue
            checks = check_rules(st, case["rules"])
            possible.append((checks["passed"], checks["progress"], digest(st["name"]), p, st, checks))
        possible.sort(key=lambda r: (-r[0], -r[1], r[2]))
        if not possible:
            raise ValueError("No complete inventory: "+case["id"])
        _, _, _, p, reference, checks = possible[0]
        witness = reference if checks["passed"] else geometric_witness(reference, case)
        if not validate_layout(reference["items"], db).valid:
            raise ValueError("illegal reference "+reference["name"])
        if witness:
            if not validate_layout(witness["items"], db).valid or gem_inventory(witness) != gem_inventory(reference):
                raise ValueError("invalid feasibility witness")
        used.add(reference.get("run", reference["name"]))
        chosen.append(dict(**case, reference=deepcopy(reference), input=cold_exam(reference),
                           source=str(p.relative_to(ROOT)), reference_checks=checks,
                           witness="human_reference" if checks["passed"] else "offline_geometric" if witness else "not_yet_verified",
                           witness_board=witness))
    exam = dict(schema=1, game="1.1.9b", cases=chosen, formal_test_read=False,
                selection="Inventory availability and geometry only; no win rates used. One inventory per run.")
    atomic_json(path, exam)
    return exam


if __name__ == "__main__":
    for case in prepare()["cases"]:
        print(case["id"], case["reference"]["name"], case["witness"],
              [r["value"] for r in case["reference_checks"]["checks"]])
