"""Legal socket, board, and storage moves for already-owned gems."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import combinations
import json

from backpack_ai.provenance import digest, unpositioned
from backpack_v2.semantics import D_ITEM_CONT, TYPE_INDEX
from backpack_v2.board_ops import assemble_for_sim, get_placement_table, item_occ_mask


@lru_cache(maxsize=1)
def socket_catalog():
    from backpack_v2.semantics import ROOT
    data = json.loads((ROOT / "assets/item_index_map_live.json").read_text(encoding="utf-8"))
    return frozenset(data["gem_order"]), data["num_sockets"]


def gem_id(value):
    return value if isinstance(value, str) else (value.get("id") or value.get("key")) if isinstance(value, dict) else None


def prepare_gem_pool(state):
    """Represent loose gems as ordinary inventory instances inside the solver."""
    values = state.get("gem_pool", [])
    if not isinstance(values, list):
        raise ValueError("gem_pool must be an array of gem IDs")
    gem_ids, _ = socket_catalog()
    if any(not isinstance(value, str) or value not in gem_ids for value in values):
        raise ValueError("gem_pool contains an unknown gem ID")
    return {**state, "gem_pool": [], "storage": [
        *(state.get("storage") or []), *({"id": gem, "gems": []} for gem in values)]}


def split_gem_pool(board):
    gem_ids, _ = socket_catalog()
    pool = list(board.get("gem_pool") or [])
    storage = []
    for item in board.get("storage") or []:
        if item["id"] in gem_ids:
            pool.append(item["id"])
        else:
            storage.append(item)
    return {**board, "gem_pool": pool, "storage": storage}


def gem_inventory(board):
    gem_ids, socket_counts = socket_catalog()
    gear, gems = Counter(), Counter()
    for item in (board.get("items") or []) + (board.get("storage") or []):
        name = item["id"]
        sockets = item.get("gems", [])
        if not isinstance(sockets, list) or len(sockets) > socket_counts.get(name, 0):
            raise ValueError(f"invalid socket array for {name}")
        for gem in sockets:
            if gem is not None:
                name_in_socket = gem_id(gem)
                if name_in_socket not in gem_ids:
                    raise ValueError(f"invalid gem {gem!r} on {name}")
                gems[name_in_socket] += 1
        if name in gem_ids:
            if set(unpositioned(item)) - {"id", "gems", "instance_id", "fusion_locked"}:
                raise ValueError(f"unsupported mutable gem metadata on {name}")
            gems[name] += 1
        else:
            gear[digest({k: v for k, v in unpositioned(item).items() if k not in ("gems","fusion_locked")})] += 1
    values = board.get("gem_pool", [])
    if not isinstance(values, list):
        raise ValueError("gem_pool must be an array of gem IDs")
    for name in values:
        if not isinstance(name, str) or name not in gem_ids:
            raise ValueError(f"invalid loose gem {name!r}")
        gems[name] += 1
    return gear, gems


def check_gem_inventory(board, source):
    if gem_inventory(board) != gem_inventory(source):
        raise ValueError("equipment instances or total gems changed")
    for field in ("health_override", "snapshot_stamina", "base_max_stamina", "class_modifiers"):
        if field in source and source[field] != board.get(field):
            raise ValueError(f"snapshot context changed: {field}")


def battle_key(board, cat):
    """Coordinates, equipped instance order and ordered gem slots all affect replay."""
    entries = assemble_for_sim(board, cat)["items"]
    return digest([unpositioned(e) | {"at": e["at"], "r": e.get("r", 0)} for e in entries
                   if "at" in e and not e.get("storage")])


def _slot_values(item, counts):
    values = [gem_id(value) for value in item.get("gems", [])]
    return values + [None] * max(0, counts.get(item["id"], 0) - len(values))


def _host_value(cat, item, gem):
    if not gem:
        return 0.0
    spec = cat.spec_of(item["id"])
    weapon = bool(spec.feat[D_ITEM_CONT + TYPE_INDEX["weapon"]])
    if weapon:
        # Cooldown weapons activate their gem effects repeatedly, when stamina permits.
        return 1.0 + min(2.0, spec.dps * 0.13) + (0.45 if gem.endswith(" Topaz") else 0.0)
    return 1.35 if gem.endswith((" Amethyst", " Ruby")) else 0.85


def gem_neighbors(board, rng, cat, *, limit=12):
    """Generate ordered socket moves, swaps, removals, and loose placement."""
    gem_ids, counts = socket_catalog()
    items = list(board["items"])
    storage = list(board.get("storage") or [])
    entries = items + storage
    equipment = [(i, _slot_values(e, counts)) for i, e in enumerate(entries) if e["id"] not in gem_ids]
    slots = [(i, j, gem) for i, values in equipment for j, gem in enumerate(values)]
    filled = [(i, j, g) for i, j, g in slots if g]
    loose = [i for i, e in enumerate(entries) if e["id"] in gem_ids]
    values_by_host = dict(equipment)
    moves = []

    def add(score, action, first, second):
        moves.append((score + rng.random() * 0.35, action, first, second))

    for first, second in combinations(slots, 2):
        i, _, g = first
        k, _, h = second
        if g == h or (i >= len(items) and k >= len(items)):
            continue
        delta = 0.0
        for idx, enter, leave in ((i, h, g), (k, g, h)):
            if idx < len(items):
                delta += _host_value(cat, entries[idx], enter) - _host_value(cat, entries[idx], leave)
        add(delta, "swap", first, second)

    bag_mask = occupied = 0
    for item in items:
        spec = cat.spec_of(item["id"])
        mask = item_occ_mask(spec, *item["at"], item.get("r", 0))
        if spec.is_bag:
            bag_mask |= mask
        else:
            occupied |= mask
    vacancies = bag_mask & ~occupied

    def positions(gem):
        opts = [cand for cand in get_placement_table().get(cat.spec_of(gem).idx)
                if cand.occ_mask & vacancies == cand.occ_mask]
        rng.shuffle(opts)
        return opts[:2]

    for index in loose:
        gem = entries[index]["id"]
        for target in slots:
            i, _, old = target
            if i < len(items) and gem != old:
                score = _host_value(cat, entries[i], gem) - _host_value(cat, entries[i], old)
                add(score, "attach", index, target)
        if index >= len(items):
            for place in positions(gem):
                add(0.9, "place", index, place)
        else:
            add(-0.7, "store", index, None)

    for source in filled:
        i, _, gem = source
        for place in positions(gem):
            add(0.95 - (_host_value(cat, entries[i], gem) if i < len(items) else 0.0),
                "detach", source, place)
        if i < len(items):
            add(-0.3, "detach", source, None)

    moves.sort(key=lambda move: move[0], reverse=True)
    # Reserve a sample of each kind; the cheap host prior is deliberately fallible.
    selected = []
    seen_actions = set()
    for move in moves:
        action = move[1]
        if action not in seen_actions:
            selected.append(move)
            seen_actions.add(action)
    for move in moves:
        if len(selected) >= limit:
            break
        if move not in selected:
            selected.append(move)

    for _, action, first, second in selected[:limit]:
        active, reserve = list(items), list(storage)

        def edit_slot(slot, gem):
            index, position, _ = slot
            group = active if index < len(items) else reserve
            offset = index if index < len(items) else index - len(items)
            entry = group[offset]
            values = _slot_values(entry, counts)
            values[position] = gem
            group[offset] = {**entry, "gems": values}

        if action == "swap":
            edit_slot(first, second[2])
            edit_slot(second, first[2])
        elif action == "attach":
            edit_slot(second, entries[first]["id"])
            (_, _, displaced) = second
            (active if first < len(items) else reserve).pop(first if first < len(items) else first - len(items))
            if displaced:
                reserve.append({"id": displaced, "gems": []})
        elif action == "place":
            reserve.pop(first - len(items))
            active.append({**entries[first], "at": [second.r, second.c], "r": second.rot_deg})
        elif action == "store":
            reserve.append(unpositioned(active.pop(first)))
        else:
            edit_slot(first, None)
            entry = {"id": first[2], "gems": []}
            if second is None:
                reserve.append(entry)
            else:
                active.append({**entry, "at": [second.r, second.c], "r": second.rot_deg})
        yield {**board, "items": active, "storage": reserve, "_origin": "gem_" + action}
