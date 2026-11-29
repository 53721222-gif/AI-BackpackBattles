"""Core-first geometry moves for dense boards."""
from __future__ import annotations

from itertools import combinations

from backpack_v2.board_ops import get_placement_table, is_valid_layout_fast, item_occ_mask, pack_remaining_items, strip_for_entry


def anchor_repairs(board, rng, cat, *, limit=8, legacy_stamina=False):
    """Move a core across perk-bag seams and refill the items it displaces."""
    items = board["items"]
    bags = [(e, cat.spec_of(e["id"])) for e in items if cat.spec_of(e["id"]).is_bag]
    if not bags:
        return
    table = get_placement_table()
    bag_mask = 0
    perks = []
    for bag, spec in bags:
        mask = item_occ_mask(spec, *bag["at"], bag.get("r", 0))
        bag_mask |= mask
        if spec.bag_speed_bonus or spec.bag_block_bonus or (legacy_stamina and spec.key == "Stamina Sack"):
            perks.append((mask, spec))
    ordinary = [(e, cat.spec_of(e["id"])) for e in items if not cat.spec_of(e["id"]).is_bag]
    if not ordinary:
        return

    # Swap the effects on existing seams even when all bag squares are occupied.
    placed_bags = [e for e, _ in bags]
    swaps = []
    for i, j in combinations(range(len(bags)), 2):
        a, sa = bags[i]
        b, sb = bags[j]
        if sa.key == sb.key or not any(spec.bag_speed_bonus or spec.bag_block_bonus
                                      or (legacy_stamina and spec.key == "Stamina Sack") for spec in (sa, sb)):
            continue
        ra, rb = a.get("r", 0), b.get("r", 0)
        if (sa.occ_cells[(rb // 90) % 4] != sb.occ_cells[(rb // 90) % 4]
                or sb.occ_cells[(ra // 90) % 4] != sa.occ_cells[(ra // 90) % 4]):
            continue
        swaps.append((i, j))
    rng.shuffle(swaps)
    for i, j in swaps[: max(1, limit // 3)]:
        exchanged = list(placed_bags)
        a, b = exchanged[i], exchanged[j]
        exchanged[i] = {**a, "at": b["at"], "r": b.get("r", 0)}
        exchanged[j] = {**b, "at": a["at"], "r": a.get("r", 0)}
        yield {**board, "items": exchanged + [e for e, _ in ordinary], "_origin": "anchor_bag_swap"}

    if not perks:
        return
    top = sorted(ordinary, key=lambda pair: (pair[1].dps * 0.2 + pair[1].recipient_weight
                                              + rng.random() * 0.25), reverse=True)[:3]
    output = 0
    for anchor, spec in top:
        current = item_occ_mask(spec, *anchor["at"], anchor.get("r", 0))
        choices = []
        for place in table.get(spec.idx):
            if place.occ_mask & ~bag_mask or place.occ_mask == current:
                continue
            coverage = 0.0
            for mask, perk in perks:
                if mask & place.occ_mask:
                    coverage += 0.5
                    coverage += perk.bag_speed_bonus * 10 * int(spec.has_cooldown)
                    if legacy_stamina and perk.key == "Stamina Sack":
                        coverage += min(2.0, spec.sps)
            choices.append((coverage + rng.random() * 0.5, place))
        choices.sort(key=lambda pair: pair[0], reverse=True)
        for _, place in choices[:2]:
            kept = [{**anchor, "at": [place.r, place.c], "r": place.rot_deg}]
            evicted = list(board.get("storage") or [])
            used = place.occ_mask
            for item, sp in ordinary:
                if item is anchor:
                    continue
                mask = item_occ_mask(sp, *item["at"], item.get("r", 0))
                if mask & place.occ_mask:
                    evicted.append(strip_for_entry(item, keep_placement=False))
                else:
                    kept.append(item)
                    used |= mask
            filled, storage, _ = pack_remaining_items(placed_bags, bag_mask, kept, used, evicted, rng, noise=0.25)
            active = placed_bags + filled
            if is_valid_layout_fast(active, storage, cat):
                yield {**board, "items": active, "storage": storage, "_origin": "anchor_seam"}
                output += 1
                if output == limit - min(len(swaps), max(1, limit // 3)):
                    return


def card_order_neighbors(board, rng, cat, *, limit=4):
    """Keep chain geometry while exchanging compatible card instances."""
    cards = [(i, e, cat.spec_of(e["id"])) for i, e in enumerate(board["items"])
             if cat.spec_of(e["id"]).is_card]
    swaps = [(a, b) for a, b in combinations(cards, 2) if a[1]["id"] != b[1]["id"]
             and a[2].occ_cells == b[2].occ_cells and a[2].aff_cells == b[2].aff_cells]
    rng.shuffle(swaps)
    for (i, a, _), (j, b, _) in swaps[:limit]:
        items = list(board["items"])
        items[i] = {**b, "at": a["at"], "r": a.get("r", 0)}
        items[j] = {**a, "at": b["at"], "r": b.get("r", 0)}
        yield {**board, "items": items, "_origin": "card_order"}
