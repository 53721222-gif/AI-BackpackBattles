"""Repack a few items and effect bags around a combat anchor with exact placement constraints."""
from collections import defaultdict

from ortools.sat.python import cp_model

from backpack_v2.board_ops import get_placement_table, is_valid_layout_fast, item_aff_masks, item_occ_mask
from backpack_v2.gems import check_gem_inventory
from backpack_v2.semantics import get_catalog, ROWS, COLS


def cells(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def contact_features(board, index, cat):
    """Direct effects at one anchor, measured from the completed layout."""
    graph = cat.compile_board(board)
    entry = board["items"][index]
    spec = cat.spec_of(entry["id"])
    edges = [(int(src), int(dst), int(kind)) for src, dst, kind, attr in
             zip(graph.edge_src, graph.edge_dst, graph.edge_type, graph.edge_feat, strict=True) if attr[8]]
    out = [sum(src == index and kind == color for src, _, kind in edges) for color in range(4)]
    incoming = [sum(dst == index and kind == color for _, dst, kind in edges) for color in range(4)]
    fanny = sum(dst == index and kind == 4 and board["items"][src]["id"] == "Fanny Pack" for src, dst, kind in edges)
    empty = 0
    if spec.key == "Holy Spear":
        for bit in cells(item_aff_masks(spec, *entry["at"], entry.get("r", 0))[0]):
            r, c = divmod(bit.bit_length() - 1, COLS)
            empty += graph.bag_occ[r, c] >= 0 and graph.item_occ[r, c] < 0
    return [int(empty), *out, *incoming, int(fanny)]


def anchors(board, cat):
    for index, entry in enumerate(board["items"]):
        spec = cat.spec_of(entry["id"])
        # Cards and charge need ordered or transitive links. Their existing dedicated
        # operators remain available while this move optimizes immediate effects.
        if not (spec.is_bag or spec.is_card or spec.is_deck or spec.is_charge_source or spec.is_charge_relay):
            yield index, spec


def rank_targets(board, rng, *, limit=8):
    """Try several anchors and several relocations or rotations of each anchor."""
    cat = get_catalog()
    table = get_placement_table()
    specs = [cat.spec_of(e["id"]) for e in board["items"]]
    masks = [item_occ_mask(sp, *e["at"], e.get("r", 0)) for e, sp in zip(board["items"], specs, strict=True)]
    coverage = sum(mask for sp, mask in zip(specs, masks, strict=True) if sp.is_bag)
    fanny = [mask for sp, mask in zip(specs, masks, strict=True) if sp.key == "Fanny Pack"]
    priorities = []
    for i, sp in anchors(board, cat):
        if not (sp.star_out_total or (sp.has_cooldown and fanny)):
            continue
        score = (2.0 * sp.recipient_weight + min(sp.star_out_total, 8) * .33
                 + min(4., sp.dps * .28) + 3 * (sp.key == "Holy Spear") + rng.uniform(0., 2.))
        priorities.append((score, i, sp))
    candidates = []
    for _, i, sp in sorted(priorities, reverse=True)[:4]:
        others = [j for j, other in enumerate(specs) if j != i and not other.is_bag]
        scored = []
        for p in table.get(sp.idx):
            if p.occ_mask & ~coverage:
                continue
            if sum(bool(masks[j] & p.occ_mask) for j in others) > 4:
                continue
            star_cells = sum((mask & coverage).bit_count() for mask in p.aff_masks[:3])
            perk = sum(bool(mask & p.occ_mask) for mask in fanny) if sp.has_cooldown else 0
            score = .7 * star_cells + 1.4 * perk + rng.uniform(0., 2.8)
            scored.append((score, p))
        best = sorted(scored, key=lambda pair: pair[0], reverse=True)[:3]
        current = board["items"][i]
        unchanged = next((p for p in table.get(sp.idx) if (p.r, p.c, p.rot_deg) ==
                          (*current["at"], current.get("r", 0))), None)
        trial = [p for _, p in best]
        if unchanged is not None and unchanged not in trial:
            trial.insert(0, unchanged)
        candidates.append([(i, p) for p in trial])
    return [group[step] for step in range(4) for group in candidates if step < len(group)][:limit]


def repair(board, index, target, rng, *, time_limit=.35):
    """Keep the bag union and distant item positions fixed while rebuilding one local region."""
    cat = get_catalog()
    items = board["items"]
    specs = [cat.spec_of(e["id"]) for e in items]
    table = get_placement_table()
    masks = [item_occ_mask(sp, *e["at"], e.get("r", 0)) for sp, e in zip(specs, items, strict=True)]
    anchor = specs[index]
    coverage = sum(mask for sp, mask in zip(specs, masks, strict=True) if sp.is_bag)
    if target.occ_mask & ~coverage:
        return None
    old_stars = item_aff_masks(anchor, *items[index]["at"], items[index].get("r", 0))
    region = masks[index] | target.occ_mask
    for before, after in zip(old_stars, target.aff_masks, strict=True):
        region |= (before | after) & coverage

    old_effects = cat.compile_board(board)
    watched = defaultdict(list)
    for src, dst, kind, attr in zip(old_effects.edge_src, old_effects.edge_dst,
                                    old_effects.edge_type, old_effects.edge_feat, strict=True):
        if kind <= 3 and attr[8]:
            watched[int(dst)].append((int(src), int(kind)))

    regular = [j for j, spec in enumerate(specs) if j != index and not spec.is_bag]
    forced = [j for j in regular if masks[j] & target.occ_mask]
    if len(forced) > 5:
        return None
    nearby = [j for j in regular if j not in forced and masks[j] & region]
    nearby.sort(key=lambda j: ((masks[j] & region).bit_count(), rng.random()), reverse=True)
    selected = forced + nearby[:max(0, 7 - len(forced))]
    fixed = set(regular) - set(selected)
    free = coverage & ~target.occ_mask
    for j in fixed:
        free &= ~masks[j]

    model = cp_model.CpModel()
    objective = []
    item_options = {}
    item_cells = defaultdict(list)
    for j in selected:
        sp, entry = specs[j], items[j]
        compatible = [cat.star_compatible(anchor.idx, sp.idx, color, bool(entry.get("crafted")))
                      for color in range(4)]
        source_stars = []
        for source, color in watched[j]:
            if source in fixed:
                origin = items[source]
                aff = item_aff_masks(specs[source], *origin["at"], origin.get("r", 0))
                source_stars.append(aff[color])
        placements = []
        for p in table.get(sp.idx):
            if p.occ_mask & ~free:
                continue
            bonus = 0
            for color, stars in enumerate(target.aff_masks):
                if compatible[color] and stars & p.occ_mask:
                    bonus += 20 if color < 3 else 5
            if anchor.key == "Holy Spear":
                # Each empty valid cell counts, and each Holy target counts once.
                bonus -= 20 * (p.occ_mask & target.aff_masks[0]).bit_count()
            for color, stars in enumerate(p.aff_masks):
                if stars & target.occ_mask and cat.star_compatible(sp.idx, anchor.idx, color, bool(items[index].get("crafted"))):
                    bonus += 12 if color < 3 else 3
            bonus += 8 * sum(bool(mask & p.occ_mask) for mask in source_stars)
            bonus += 4 * (p.occ_mask == masks[j]) + rng.randrange(4)
            placements.append((bonus, p))
        # A position untouched by the edit stays available even when heuristic truncation
        # would otherwise remove it. Moving an item to storage is allowed only for a collision.
        placements.sort(key=lambda pair: pair[0], reverse=True)
        options = [(bonus, p) for rank, (bonus, p) in enumerate(placements)
                   if rank < 24 or p.occ_mask == masks[j]]
        variables = []
        for bonus, p in options:
            choose = model.new_bool_var("")
            variables.append((choose, p))
            objective.append(bonus * choose)
            for bit in cells(p.occ_mask):
                item_cells[bit].append(choose)
        if j in forced and not sp.mandatory_static:
            store = model.new_bool_var("")
            variables.append((store, None))
            objective.append(-round(55 + 12 * sp.recipient_weight + min(35., sp.dps * 3)) * store)
        if not variables:
            return None
        model.add_exactly_one([var for var, _ in variables])
        item_options[j] = variables
    for terms in item_cells.values():
        model.add_at_most_one(terms)

    bags = [j for j, sp in enumerate(specs) if sp.is_bag]
    local_bags = sorted((j for j in bags if masks[j] & region),
                        key=lambda j: ((masks[j] & target.occ_mask).bit_count(),
                                       specs[j].key == "Fanny Pack", rng.random()), reverse=True)[:5]
    bag_region = sum(masks[j] for j in local_bags)
    bag_options = {}
    bag_cells = defaultdict(list)
    for j in local_bags:
        sp = specs[j]
        variables = []
        seen = set()
        for p in table.get(sp.idx):
            if p.occ_mask & ~bag_region or p.occ_mask in seen:
                continue
            seen.add(p.occ_mask)
            choose = model.new_bool_var("")
            variables.append((choose, p))
            for bit in cells(p.occ_mask):
                bag_cells[bit].append(choose)
            bonus = 3 * (p.occ_mask == masks[j])
            if sp.key == "Fanny Pack":
                # Value overlap with the main anchor, while preserving most support
                # of already placed cooldown items outside the move.
                if anchor.has_cooldown and p.occ_mask & target.occ_mask:
                    bonus += 21
                bonus += 5 * sum(specs[k].has_cooldown and bool(p.occ_mask & masks[k]) for k in fixed)
            objective.append(bonus * choose)
        if not variables:
            return None
        model.add_exactly_one([var for var, _ in variables])
        bag_options[j] = variables
    for terms in bag_cells.values():
        model.add_exactly_one(terms)

    model.maximize(sum(objective))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.random_seed = rng.randrange(1 << 29)
    if solver.solve(model) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    new = list(items)
    storage = list(board.get("storage") or [])
    new[index] = {**items[index], "at": [target.r, target.c], "r": target.rot_deg}
    for j, options in (item_options | bag_options).items():
        place = next(p for var, p in options if solver.value(var))
        if place is None:
            storage.append({k: v for k, v in items[j].items() if k not in ("at", "r")})
            new[j] = None
        elif not specs[j].is_bag or place.occ_mask != masks[j]:
            new[j] = {**items[j], "at": [place.r, place.c], "r": place.rot_deg}
    candidate = {**board, "items": [e for e in new if e is not None], "storage": storage}
    if not is_valid_layout_fast(candidate["items"], storage, cat):
        raise RuntimeError("invalid core repair")
    check_gem_inventory(candidate, board)
    return candidate
