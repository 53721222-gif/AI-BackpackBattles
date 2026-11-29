"""Layout perturbation & counterfactual move operators over valid schema-2 boards."""
from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple

from backpack_v2.board_ops import (
    PlacementCand,
    build_layout_full_greedy,
    extract_inventory_parts,
    get_placement_table,
    is_valid_layout_fast,
    item_aff_masks,
    item_occ_mask,
    pack_bags_contiguous,
    pack_remaining_items,
    strip_for_entry,
)
from backpack_v2.semantics import ItemSpec, STAR_COLORS, get_catalog


def perturb_relocate_k(
    layout: dict,
    rng: random.Random,
    k: int = 2,
    *,
    noise: float = 0.4,
) -> Optional[dict]:
    """Remove k non-bag items (or storage items) and re-place them on fixed bags."""
    cat = get_catalog()
    placed_bags = []
    non_bags = []
    bag_mask = 0
    for e in layout.get("items") or []:
        if e.get("storage") or "at" not in e:
            continue
        sp = cat.spec_of(e["id"])
        clean = strip_for_entry(e, keep_placement=True)
        if sp.is_bag:
            placed_bags.append(clean)
            bag_mask |= item_occ_mask(sp, int(clean["at"][0]), int(clean["at"][1]), int(clean.get("r", 0) or 0))
        else:
            non_bags.append(clean)

    storage = [strip_for_entry(e, keep_placement=False) for e in (layout.get("storage") or [])]
    if not non_bags:
        return None

    k_drop = min(len(non_bags), max(1, k))
    drop_indices = set(rng.sample(range(len(non_bags)), k_drop))
    kept = [e for i, e in enumerate(non_bags) if i not in drop_indices]
    dropped = [strip_for_entry(non_bags[i], keep_placement=False) for i in drop_indices] + storage

    kept_mask = 0
    for e in kept:
        sp = cat.spec_of(e["id"])
        kept_mask |= item_occ_mask(sp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))

    new_items, new_storage, _ = pack_remaining_items(
        placed_bags, bag_mask, kept, kept_mask, dropped, rng, noise=noise
    )
    if any(cat.spec_of(s["id"]).mandatory_static for s in new_storage):
        return None
    all_items = placed_bags + new_items
    if not is_valid_layout_fast(all_items, new_storage, cat):
        return None
    return {**layout, "items": all_items, "storage": new_storage}


def perturb_swap_two(layout: dict, rng: random.Random) -> Optional[dict]:
    """Attempt an in-place swap of 2 placed non-bag items (testing nearby positions/rotations)."""
    cat = get_catalog()
    tbl = get_placement_table()
    placed_bags = []
    non_bags = []
    bag_mask = 0
    for e in layout.get("items") or []:
        if e.get("storage") or "at" not in e:
            continue
        sp = cat.spec_of(e["id"])
        clean = strip_for_entry(e, keep_placement=True)
        if sp.is_bag:
            placed_bags.append(clean)
            bag_mask |= item_occ_mask(sp, int(clean["at"][0]), int(clean["at"][1]), int(clean.get("r", 0) or 0))
        else:
            non_bags.append(clean)

    storage = [strip_for_entry(e, keep_placement=False) for e in (layout.get("storage") or [])]
    if len(non_bags) < 2:
        return None

    # Pick two non-identical items if possible
    for _ in range(12):
        i, j = rng.sample(range(len(non_bags)), 2)
        if non_bags[i]["id"] != non_bags[j]["id"] or rng.random() < 0.2:
            break
    else:
        return None

    ei, ej = non_bags[i], non_bags[j]
    others = [e for idx, e in enumerate(non_bags) if idx not in (i, j)]
    other_mask = 0
    for e in others:
        sp = cat.spec_of(e["id"])
        other_mask |= item_occ_mask(sp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))

    ri, ci = int(ei["at"][0]), int(ei["at"][1])
    rj, cj = int(ej["at"][0]), int(ej["at"][1])
    spi, spj = cat.spec_of(ei["id"]), cat.spec_of(ej["id"])

    # Place item i near (rj, cj) and item j near (ri, ci)
    cand_i = [
        c for c in tbl.get(spi.idx)
        if (c.occ_mask & other_mask) == 0 and (c.occ_mask & bag_mask) == c.occ_mask
        and abs(c.r - rj) <= 2 and abs(c.c - cj) <= 2
    ]
    if not cand_i:
        return None
    cand_i.sort(key=lambda c: (abs(c.r - rj) + abs(c.c - cj), rng.random()))
    for ci_pick in cand_i[:6]:
        m_after_i = other_mask | ci_pick.occ_mask
        cand_j = [
            c for c in tbl.get(spj.idx)
            if (c.occ_mask & m_after_i) == 0 and (c.occ_mask & bag_mask) == c.occ_mask
            and abs(c.r - ri) <= 2 and abs(c.c - ci) <= 2
        ]
        if cand_j:
            cand_j.sort(key=lambda c: (abs(c.r - ri) + abs(c.c - ci), rng.random()))
            cj_pick = cand_j[0]
            new_i = {**strip_for_entry(ei, keep_placement=False), "at": [ci_pick.r, ci_pick.c], "r": ci_pick.rot_deg}
            new_j = {**strip_for_entry(ej, keep_placement=False), "at": [cj_pick.r, cj_pick.c], "r": cj_pick.rot_deg}
            all_items = placed_bags + others + [new_i, new_j]
            if is_valid_layout_fast(all_items, storage, cat):
                return {**layout, "items": all_items, "storage": storage}
    return None


def perturb_scramble_items_in_bags(layout: dict, rng: random.Random, *, noise: float = 3.0) -> Optional[dict]:
    """Keep existing bags fixed, re-pack ALL non-bag items with random or noisy scoring."""
    cat = get_catalog()
    placed_bags = []
    bag_mask = 0
    for e in layout.get("items") or []:
        if e.get("storage") or "at" not in e:
            continue
        sp = cat.spec_of(e["id"])
        if sp.is_bag:
            clean = strip_for_entry(e, keep_placement=True)
            placed_bags.append(clean)
            bag_mask |= item_occ_mask(sp, int(clean["at"][0]), int(clean["at"][1]), int(clean.get("r", 0) or 0))
    _, items = extract_inventory_parts(layout, cat)
    placed_items, new_storage, _ = pack_remaining_items(
        placed_bags, bag_mask, (), 0, items, rng, noise=noise
    )
    if any(cat.spec_of(s["id"]).mandatory_static for s in new_storage):
        return None
    all_items = placed_bags + placed_items
    if not is_valid_layout_fast(all_items, new_storage, cat):
        return None
    return {**layout, "items": all_items, "storage": new_storage}


def perturb_toggle_storage(layout: dict, rng: random.Random) -> Optional[dict]:
    """Move a non-mandatory active item into storage (or pull one out of storage if fits)."""
    cat = get_catalog()
    placed_bags = []
    non_bags = []
    bag_mask = 0
    for e in layout.get("items") or []:
        if e.get("storage") or "at" not in e:
            continue
        sp = cat.spec_of(e["id"])
        clean = strip_for_entry(e, keep_placement=True)
        if sp.is_bag:
            placed_bags.append(clean)
            bag_mask |= item_occ_mask(sp, int(clean["at"][0]), int(clean["at"][1]), int(clean.get("r", 0) or 0))
        else:
            non_bags.append(clean)
    storage = [strip_for_entry(e, keep_placement=False) for e in (layout.get("storage") or [])]

    if storage and rng.random() < 0.65:
        # Try placing storage item onto board
        item_mask = 0
        for e in non_bags:
            sp = cat.spec_of(e["id"])
            item_mask |= item_occ_mask(sp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))
        new_items, new_sto, _ = pack_remaining_items(placed_bags, bag_mask, non_bags, item_mask, storage, rng, noise=0.2)
        if len(new_items) > len(non_bags):
            all_items = placed_bags + new_items
            if is_valid_layout_fast(all_items, new_sto, cat):
                return {**layout, "items": all_items, "storage": new_sto}

    optional_idx = [i for i, e in enumerate(non_bags) if not cat.spec_of(e["id"]).mandatory_static]
    if not optional_idx:
        return None
    drop_i = rng.choice(optional_idx)
    new_non_bags = [e for i, e in enumerate(non_bags) if i != drop_i]
    new_sto = storage + [strip_for_entry(non_bags[drop_i], keep_placement=False)]
    all_items = placed_bags + new_non_bags
    if is_valid_layout_fast(all_items, new_sto, cat):
        return {**layout, "items": all_items, "storage": new_sto}
    return None


def generate_counterfactuals(
    state: dict,
    n_target: int,
    rng: random.Random,
    *,
    include_reference: bool = True,
) -> List[dict]:
    """Generate a diverse set of unique valid counterfactual boards including mechanism repairs."""
    from backpack_v2.board_ops import topology_key
    from backpack_v2.lns import (
        card_chain_repair_lns,
        charge_circuit_repair_lns,
        hole_punch_window_lns,
        hub_repack_lns,
        star_reclaim_lns,
    )
    from backpack_v2.policy import construct_layout_policy

    cat = get_catalog()
    candidates: List[dict] = []
    seen = set()

    def try_push(lo: Optional[dict], origin: str) -> None:
        if lo is None:
            return
        if not is_valid_layout_fast(lo.get("items") or [], lo.get("storage") or [], cat):
            return
        tk = topology_key(lo, cat)
        if tk in seen:
            return
        seen.add(tk)
        candidates.append({**lo, "_origin": origin})

    has_placed = any("at" in e and not e.get("storage") for e in (state.get("items") or []))
    if include_reference and has_placed:
        ref = {
            **state,
            "items": [strip_for_entry(e, keep_placement=True) for e in state["items"] if not e.get("storage") and "at" in e],
            "storage": [strip_for_entry(e, keep_placement=False) for e in (state.get("storage") or [])]
            + [strip_for_entry(e, keep_placement=False) for e in state["items"] if e.get("storage") or "at" not in e],
        }
        try_push(ref, "reference")

    all_entries = (state.get("items") or []) + (state.get("storage") or [])
    has_cards = any(cat.spec_of(e["id"]).is_deck for e in all_entries) and any(
        cat.spec_of(e["id"]).is_card for e in all_entries
    )
    has_charge = (
        sum(
            1
            for e in all_entries
            if (
                cat.spec_of(e["id"]).is_charge_source
                or cat.spec_of(e["id"]).is_charge_relay
                or cat.spec_of(e["id"]).reacts_to_charge
            )
        )
        >= 2
    )
    has_stars = any(cat.spec_of(e["id"]).star_out_total > 0 for e in all_entries)

    # Strong semantic greedy & heuristic-policy constructions + noisy baselines
    for temp in (0.05, 0.55):
        if len(candidates) >= n_target:
            break
        try_push(construct_layout_policy(state, rng, policy_net=None, temperature=temp, anchor_first=True), f"pol_h_{temp}")

    for noise in (0.05, 0.35, 1.4, 4.5):
        if len(candidates) >= n_target:
            break
        try_push(build_layout_full_greedy(state, rng, noise=noise), f"greedy_{noise}")

    # Mechanism & local perturbations around existing candidates (producing sharp delta pairs!)
    attempts = 0
    while len(candidates) < n_target and attempts < n_target * 7:
        attempts += 1
        base = candidates[0] if (candidates and rng.random() < 0.45) else (rng.choice(candidates) if candidates else None)
        if base is None:
            try_push(build_layout_full_greedy(state, rng, noise=1.5), "greedy_fill")
            continue

        ops = ["relocate", "swap2", "hole_punch", "hub_repack", "scramble_items", "toggle_storage", "rebuild"]
        wts = [1.4, 1.0, 1.5, 1.4, 0.9, 0.7, 0.5]
        if has_cards:
            ops.append("card_chain")
            wts.append(1.8)
        if has_charge:
            ops.append("charge_circuit")
            wts.append(1.8)
        if has_stars:
            ops.append("star_reclaim")
            wts.append(1.6)
        op = rng.choices(ops, weights=wts, k=1)[0]

        if op == "card_chain":
            try_push(card_chain_repair_lns(base, rng, cat, noise=rng.choice((0.1, 0.35))), "card_chain")
        elif op == "charge_circuit":
            try_push(charge_circuit_repair_lns(base, rng, cat, noise=rng.choice((0.1, 0.35))), "charge_circuit")
        elif op == "star_reclaim":
            try_push(star_reclaim_lns(base, rng, cat, noise=rng.choice((0.1, 0.3))), "star_reclaim")
        elif op == "hole_punch":
            try_push(hole_punch_window_lns(base, rng, cat, noise=rng.choice((0.2, 0.5))), "hole_punch")
        elif op == "hub_repack":
            try_push(hub_repack_lns(base, rng, cat, noise=rng.choice((0.15, 0.4))), "hub_repack")
        elif op == "relocate":
            try_push(perturb_relocate_k(base, rng, k=rng.choice([1, 2, 3]), noise=rng.uniform(0.1, 1.5)), "relocate")
        elif op == "swap2":
            try_push(perturb_swap_two(base, rng), "swap2")
        elif op == "scramble_items":
            try_push(perturb_scramble_items_in_bags(base, rng, noise=rng.uniform(0.5, 4.0)), "scramble_items")
        elif op == "toggle_storage":
            try_push(perturb_toggle_storage(base, rng), "toggle_storage")
        else:
            try_push(build_layout_full_greedy(state, rng, noise=rng.uniform(0.1, 5.0)), "rebuild")

    return candidates[:n_target]
