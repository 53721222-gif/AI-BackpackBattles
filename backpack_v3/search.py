"""Zero-hardcoding universal bitmask LNS + high-throughput v0.7.6 CRN Racing engine.

Strict zero-hardcoding compliance:
- Zero item names, zero archetype templates, zero manual item-pair rules.
- Every operator operates purely on 63-bit occupancy masks, 5-color star masks,
  runtime numeric attributes (gd_core_runtime.json), socket counts, and learned neural guidance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import time
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backpack_v3 import COLS, FULL_BOARD_MASK, ROTATIONS, ROWS
from backpack_v3.catalog import (
    ItemSpecV3,
    PlacementCandV3,
    PlacementTableV3,
    UniversalCatalogV3,
    get_catalog_v3,
    get_placement_table_v3,
)
from backpack_v3.legality import (
    gem_key,
    is_valid_layout_v3,
    layout_signature_v3,
    strip_entry_v3,
)
from backpack_v3.sim_backend import PackedOpponentCache, evaluate_candidates_batch, get_v3_simulator
from backpack_v3.splits import build_crn_schedule

_COL0_MASK = sum(1 << (r * COLS) for r in range(ROWS))
_COL8_MASK = sum(1 << (r * COLS + COLS - 1) for r in range(ROWS))


def _adj4(mask: int) -> int:
    n = mask >> COLS
    s = (mask << COLS) & FULL_BOARD_MASK
    w = (mask & ~_COL0_MASK) >> 1
    e = (mask & ~_COL8_MASK) << 1
    return (n | s | w | e) & FULL_BOARD_MASK


def _extract_inventory(state: dict, cat: UniversalCatalogV3) -> Tuple[List[dict], List[dict]]:
    bags: List[dict] = []
    items: List[dict] = []
    for e in list(state.get("items") or []) + list(state.get("storage") or []):
        key = e.get("id") or e.get("key") or ""
        sp = cat.spec_of(key)
        clean = strip_entry_v3(e, keep_placement=False)
        if sp.is_bag:
            bags.append(clean)
        else:
            items.append(clean)
    # Loose gems in gem_pool become ordinary 1x1 items in inventory
    for g in state.get("gem_pool") or []:
        gk = gem_key(g)
        if gk is not None and gk in cat.key_to_idx:
            items.append({"id": gk, "gems": []})
    return bags, items


def _split_placed(board: dict, cat: UniversalCatalogV3):
    bags: List[dict] = []
    items: List[dict] = []
    bag_mask = 0
    item_mask = 0
    for e in board.get("items") or []:
        if e.get("storage") or "at" not in e:
            continue
        sp = cat.spec_of(e["id"])
        clean = strip_entry_v3(e, keep_placement=True)
        om = cat.item_occ_mask(sp, clean["at"][0], clean["at"][1], clean["r"])
        if sp.is_bag:
            bags.append(clean)
            bag_mask |= om
        else:
            items.append(clean)
            item_mask |= om
    storage = [strip_entry_v3(e, keep_placement=False) for e in (board.get("storage") or [])]
    return bags, items, storage, bag_mask, item_mask


def _bag_is_special(sp: ItemSpecV3) -> bool:
    """Generic runtime property check (zero bag names): has speed/param bonus or casts stars."""
    return (sp.bag_speed_param != 0.0) or (sum(sp.star_counts) > 0) or (sp.block > 0) or (sp.price >= 5)


def _pack_bags_cpsat(
    bags: Sequence[dict],
    cat: UniversalCatalogV3,
    tbl: PlacementTableV3,
    rng: random.Random,
    *,
    fixed_mask: int = 0,
    timeout_s: float = 0.08,
) -> Optional[Tuple[List[dict], int]]:
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        return None

    model = cp_model.CpModel()
    cell_vars: Dict[int, List] = {}
    choices = []
    obj_terms = []
    for b in bags:
        sp = cat.spec_of(b["id"])
        cands = [p for p in tbl.get(sp.idx) if (p.occ_mask & fixed_mask) == 0]
        if not cands:
            return None
        bvars = []
        for p in cands:
            v = model.new_bool_var("")
            bvars.append((v, p))
            m = p.occ_mask
            while m:
                lsb = m & -m
                cell_vars.setdefault(lsb, []).append(v)
                m ^= lsb
            dist = int(abs(p.center_r - 3.0) * 10 + abs(p.center_c - 4.0) * 10)
            jitter = rng.randint(-15, 15)
            obj_terms.append((100 - dist + jitter) * v)
        model.add(sum(v for v, _ in bvars) == 1)
        choices.append((b, bvars))

    for vs in cell_vars.values():
        if len(vs) > 1:
            model.add(sum(vs) <= 1)
    model.maximize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 4
    solver.parameters.max_time_in_seconds = timeout_s
    solver.parameters.random_seed = rng.randrange(1 << 29)
    status = solver.solve(model)
    if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        return None
    placed = []
    mask = fixed_mask
    for b, bvars in choices:
        for v, p in bvars:
            if solver.value(v):
                placed.append({**strip_entry_v3(b, keep_placement=False), "at": [p.r, p.c], "r": p.rot_deg})
                mask |= p.occ_mask
                break
    return placed, mask


def pack_bags_greedy(
    bags: Sequence[dict],
    cat: UniversalCatalogV3,
    tbl: PlacementTableV3,
    rng: random.Random,
    *,
    mode: int = 0,
    fixed_mask: int = 0,
    allow_cpsat: bool = True,
    bag_potentials: Optional[Dict[int, float]] = None,
) -> Optional[Tuple[List[dict], int]]:
    """Fast 63-bit greedy bag packer with universal + combat-potential-clustered strategies."""
    if not bags:
        return [], fixed_mask
    order = list(range(len(bags)))
    if bag_potentials is not None and mode % 4 in (0, 1):
        # Place large structural bags (>=4 cells) or high-potential bags first without stranding large shapes!
        if mode % 4 == 0:
            order.sort(key=lambda i: (-(1 if cat.spec_of(bags[i]["id"]).n_cells >= 4 else 0), -bag_potentials.get(cat.spec_of(bags[i]["id"]).idx, 0.0), bags[i]["id"], -cat.spec_of(bags[i]["id"]).n_cells, rng.random()))
        else:
            order.sort(key=lambda i: (-bag_potentials.get(cat.spec_of(bags[i]["id"]).idx, 0.0), -cat.spec_of(bags[i]["id"]).n_cells, bags[i]["id"], rng.random()))
    elif mode % 4 == 0:
        order.sort(key=lambda i: (-cat.spec_of(bags[i]["id"]).n_cells, rng.random()))
    elif mode % 4 == 1:
        order.sort(key=lambda i: (-int(_bag_is_special(cat.spec_of(bags[i]["id"]))), -cat.spec_of(bags[i]["id"]).n_cells, rng.random()))
    elif mode % 4 == 2:
        order.sort(key=lambda i: (-cat.spec_of(bags[i]["id"]).n_cells + rng.uniform(-1.5, 1.5),))
    else:
        rng.shuffle(order)

    # Attempt up to 4 fast greedy passes before CP-SAT fallback
    for attempt in range(4):
        mask = fixed_mask
        same_type_masks: Dict[int, int] = {}
        placed: List[Optional[dict]] = [None] * len(bags)
        ok = True
        noise_scale = 0.25 + 0.35 * attempt
        for idx in order:
            b = bags[idx]
            sp = cat.spec_of(b["id"])
            cands = tbl.get(sp.idx)
            adj = _adj4(mask) if mask else 0
            same_adj = _adj4(same_type_masks.get(sp.idx, 0)) if same_type_masks.get(sp.idx, 0) else 0
            pot = bag_potentials.get(sp.idx, 0.0) if bag_potentials is not None else 0.0
            best_p = None
            best_s = -1e9
            for p in cands:
                if p.occ_mask & mask:
                    continue
                contact = (p.occ_mask & adj).bit_count() if adj else 0
                same_contact = (p.occ_mask & same_adj).bit_count() if same_adj else 0
                dist = abs(p.center_r - 3.0) + abs(p.center_c - 4.0)
                if mask and contact == 0 and attempt < 2:
                    s = -10.0 - dist + rng.gauss(0.0, noise_scale)
                else:
                    # High-potential identical bags cluster together so weapons/engines can straddle them!
                    cluster_bonus = same_contact * (1.4 if pot > 0.25 else 0.15)
                    center_w = 0.65 if pot > 0.25 else (0.35 if mode % 4 != 2 else 0.15)
                    s = contact * 2.0 + cluster_bonus - dist * center_w + rng.gauss(0.0, noise_scale)
                if s > best_s:
                    best_s = s
                    best_p = p
            if best_p is None:
                ok = False
                break
            mask |= best_p.occ_mask
            same_type_masks[sp.idx] = same_type_masks.get(sp.idx, 0) | best_p.occ_mask
            placed[idx] = {**strip_entry_v3(b, keep_placement=False), "at": [best_p.r, best_p.c], "r": best_p.rot_deg}
        if ok:
            return [p for p in placed if p is not None], mask
        rng.shuffle(order)

    if allow_cpsat:
        return _pack_bags_cpsat(bags, cat, tbl, rng, fixed_mask=fixed_mask, timeout_s=0.35)
    return None


def generate_bag_portfolio(
    bags: Sequence[dict],
    cat: UniversalCatalogV3,
    tbl: PlacementTableV3,
    rng: random.Random,
    *,
    n_target: int = 6,
    bag_potentials: Optional[Dict[int, float]] = None,
    max_time_s: float = 0.12,
) -> List[Tuple[List[dict], int]]:
    """Generate diverse valid 7x9 bag footprints strictly within max_time_s."""
    t_end = time.perf_counter() + max_time_s
    out: List[Tuple[List[dict], int]] = []
    seen: Set[Tuple] = set()
    for i in range(n_target * 3):
        if len(out) >= n_target or (len(out) >= 2 and time.perf_counter() > t_end):
            break
        res = pack_bags_greedy(
            bags, cat, tbl, rng, mode=i, allow_cpsat=(len(out) == 0),
            bag_potentials=bag_potentials if i % 3 != 2 else None,
        )
        if res is None:
            continue
        pbags, bmask = res
        sig = tuple(sorted((e["id"], e["at"][0], e["at"][1], e["r"]) for e in pbags))
        if sig not in seen:
            seen.add(sig)
            out.append((pbags, bmask))
    return out


def _special_bag_mask(placed_bags: Sequence[dict], cat: UniversalCatalogV3) -> int:
    m = 0
    for b in placed_bags:
        sp = cat.spec_of(b["id"])
        if _bag_is_special(sp):
            m |= cat.item_occ_mask(sp, b["at"][0], b["at"][1], b["r"])
    return m


def _compute_existing_star_mask(
    placed_bags: Sequence[dict],
    placed_items: Sequence[dict],
    cat: UniversalCatalogV3,
) -> int:
    sm = 0
    for e in list(placed_bags) + list(placed_items):
        sp = cat.spec_of(e["id"])
        am, _ = cat.item_aff_masks(sp, e["at"][0], e["at"][1], e["r"])
        for x in am:
            sm |= x
    return sm


def pack_items_into_board(
    base_state: dict,
    placed_bags: Sequence[dict],
    bag_mask: int,
    kept_items: Sequence[dict],
    kept_item_mask: int,
    to_place: Sequence[dict],
    cat: UniversalCatalogV3,
    tbl: PlacementTableV3,
    rng: random.Random,
    *,
    noise: float = 0.6,
    temperature: float = 0.0,
    repair_scorer: Optional[Callable] = None,
    item_priority_fn: Optional[Callable[[int], float]] = None,
) -> dict:
    """Fast universal bitmask insertion of `to_place` into free bag cells.

    Zero hardcoded item names: uses purely generic star overlap, bag-perk overlap,
    spatial compactness, and optional neural/affinity repair scorer.
    """
    items = [strip_entry_v3(e, keep_placement=True) for e in kept_items]
    item_mask = kept_item_mask
    storage: List[dict] = []

    spec_bag_mask = _special_bag_mask(placed_bags, cat)
    star_mask = _compute_existing_star_mask(placed_bags, items, cat)

    # Generic ordering: large items & high learned/runtime value items first with small jitter
    def _order_key(e: dict):
        sp = cat.spec_of(e["id"])
        prio = item_priority_fn(sp.idx) if item_priority_fn is not None else (sum(sp.star_counts) * 0.35 + sp.price * 0.15)
        return -(sp.n_cells * 2.2 + prio) + rng.uniform(-1.2, 1.2)

    ordered = sorted(to_place, key=_order_key)

    for e in ordered:
        sp = cat.spec_of(e["id"])
        cands = tbl.get(sp.idx)
        free_mask = bag_mask & ~item_mask
        if free_mask.bit_count() < sp.n_cells:
            storage.append(strip_entry_v3(e, keep_placement=False))
            continue

        valid_cands: List[PlacementCandV3] = []
        for p in cands:
            if (p.occ_mask & ~free_mask) == 0:
                valid_cands.append(p)
        if not valid_cands:
            storage.append(strip_entry_v3(e, keep_placement=False))
            continue

        if repair_scorer is not None:
            scores = repair_scorer(sp, valid_cands, bag_mask, item_mask, star_mask, spec_bag_mask, items, placed_bags)
            if temperature > 1e-4:
                s_arr = np.asarray(scores, dtype=np.float64) / temperature
                s_arr -= s_arr.max()
                probs = np.exp(s_arr)
                probs /= probs.sum()
                pick_idx = int(rng.choices(range(len(valid_cands)), weights=probs.tolist(), k=1)[0])
                chosen = valid_cands[pick_idx]
            else:
                chosen = valid_cands[int(np.argmax(scores))]
        else:
            adj = _adj4(item_mask) if item_mask else 0
            best_p = valid_cands[0]
            best_s = -1e9
            has_stars = sum(sp.star_counts) > 0
            want_perk = sp.has_cd if hasattr(sp, "has_cd") else (sp.cd > 1e-6 or sp.can_activate)
            for p in valid_cands:
                # 1. Generic outgoing star hits onto already-placed items
                s_out = 0
                if has_stars:
                    for am in p.aff_masks:
                        if am:
                            s_out += (am & item_mask).bit_count()
                # 2. Generic incoming star reception
                s_in = (p.occ_mask & star_mask).bit_count()
                # 3. Generic special-bag overlap
                s_perk = (p.occ_mask & spec_bag_mask).bit_count() if want_perk else 0
                # 4. Spatial compactness (reduces fragmentation in R16-18!)
                s_adj = (p.occ_mask & adj).bit_count() if adj else 0
                # 5. Penalize out-of-bounds wasted stars
                s_oob = sum(p.oob_star_counts)
                sc = (
                    1.35 * s_out
                    + 1.15 * s_in
                    + 0.70 * s_perk
                    + 0.45 * s_adj
                    - 0.30 * s_oob
                    + rng.gauss(0.0, noise)
                )
                if sc > best_s:
                    best_s = sc
                    best_p = p
            chosen = best_p

        placed_e = {**strip_entry_v3(e, keep_placement=False), "at": [chosen.r, chosen.c], "r": chosen.rot_deg}
        items.append(placed_e)
        item_mask |= chosen.occ_mask
        for am in chosen.aff_masks:
            star_mask |= am

    return {
        **base_state,
        "items": [strip_entry_v3(b, keep_placement=True) for b in placed_bags] + items,
        "storage": storage,
    }


# ─────────────────── Universal LNS Operators (Zero Hardcoding) ───────────────────

def op_window_destroy(
    board: dict,
    cat: UniversalCatalogV3,
    tbl: PlacementTableV3,
    rng: random.Random,
    *,
    repair_scorer: Optional[Callable] = None,
) -> Optional[dict]:
    """Lift all non-bag items intersecting a random 2x3..4x4 spatial window (+ storage) and repair."""
    bags, items, storage, bag_mask, _ = _split_placed(board, cat)
    if len(items) < 2:
        return None
    wh = rng.choice((2, 3, 3, 4))
    ww = rng.choice((2, 3, 3, 4))
    r0 = rng.randint(0, ROWS - wh)
    c0 = rng.randint(0, COLS - ww)
    win_mask = 0
    for r in range(r0, r0 + wh):
        for c in range(c0, c0 + ww):
            win_mask |= 1 << (r * COLS + c)

    kept, kept_mask, lifted = [], 0, []
    for e in items:
        sp = cat.spec_of(e["id"])
        om = cat.item_occ_mask(sp, e["at"][0], e["at"][1], e["r"])
        if om & win_mask:
            lifted.append(e)
        else:
            kept.append(e)
            kept_mask |= om
    if not lifted:
        return None
    lifted.extend(storage)
    res = pack_items_into_board(
        board, bags, bag_mask, kept, kept_mask, lifted, cat, tbl, rng,
        noise=rng.uniform(0.35, 1.3), repair_scorer=repair_scorer,
    )
    res["_origin"] = "window_dr"
    return res


def op_blame_or_cluster_destroy(
    board: dict,
    cat: UniversalCatalogV3,
    tbl: PlacementTableV3,
    rng: random.Random,
    *,
    item_blame: Optional[np.ndarray] = None,
    cluster_mode: bool = False,
    repair_scorer: Optional[Callable] = None,
) -> Optional[dict]:
    """Lift k items guided by combat/neural blame or star-neighborhood cluster and repair."""
    bags, items, storage, bag_mask, _ = _split_placed(board, cat)
    n = len(items)
    if n < 2:
        return None

    occ_masks = [cat.item_occ_mask(cat.spec_of(e["id"]), e["at"][0], e["at"][1], e["r"]) for e in items]
    if item_blame is not None and len(item_blame) == n:
        w = np.maximum(0.05, np.asarray(item_blame, dtype=np.float64))
        w = w / w.sum()
    else:
        w = np.full(n, 1.0 / n, dtype=np.float64)

    lift_idxs: Set[int] = set()
    if cluster_mode:
        anchor = int(rng.choices(range(n), weights=w.tolist(), k=1)[0])
        lift_idxs.add(anchor)
        sp_a = cat.spec_of(items[anchor]["id"])
        am_a, _ = cat.item_aff_masks(sp_a, items[anchor]["at"][0], items[anchor]["at"][1], items[anchor]["r"])
        nb_mask = _adj4(occ_masks[anchor])
        for m in am_a:
            nb_mask |= m
        for i in range(n):
            if i != anchor and (occ_masks[i] & nb_mask):
                lift_idxs.add(i)
        # Cap cluster size so repair remains focused
        if len(lift_idxs) > 10:
            others = [i for i in lift_idxs if i != anchor]
            rng.shuffle(others)
            lift_idxs = {anchor} | set(others[:9])
    else:
        k = min(n, rng.randint(3, min(10, max(3, n // 2))))
        # Weighted sampling without replacement
        pool = list(range(n))
        pw = w.tolist()
        for _ in range(k):
            pick = rng.choices(pool, weights=pw, k=1)[0]
            pi = pool.index(pick)
            lift_idxs.add(pick)
            pool.pop(pi)
            pw.pop(pi)

    kept, kept_mask, lifted = [], 0, []
    for i, e in enumerate(items):
        if i in lift_idxs:
            lifted.append(e)
        else:
            kept.append(e)
            kept_mask |= occ_masks[i]
    lifted.extend(storage)
    res = pack_items_into_board(
        board, bags, bag_mask, kept, kept_mask, lifted, cat, tbl, rng,
        noise=rng.uniform(0.3, 1.2), repair_scorer=repair_scorer,
    )
    res["_origin"] = "cluster_dr" if cluster_mode else "blame_dr"
    return res


def op_local_swap_rotate(
    board: dict,
    cat: UniversalCatalogV3,
    tbl: PlacementTableV3,
    rng: random.Random,
    *,
    repair_scorer: Optional[Callable] = None,
    item_blame: Optional[np.ndarray] = None,
) -> Optional[dict]:
    """High-precision micro-move: rotate/shift 1 item (or swap 2 items), locally re-packing displaced neighbors."""
    bags, items, storage, bag_mask, _ = _split_placed(board, cat)
    n = len(items)
    if n == 0:
        return None
    occ_masks = [cat.item_occ_mask(cat.spec_of(e["id"]), e["at"][0], e["at"][1], e["r"]) for e in items]

    if item_blame is not None and len(item_blame) == n and rng.random() < 0.65:
        w = np.maximum(0.05, np.asarray(item_blame, dtype=np.float64))
        w = w / w.sum()
        pick_i = int(rng.choices(range(n), weights=w.tolist(), k=1)[0])
    else:
        pick_i = rng.randrange(n)

    if rng.random() < 0.55 or n < 2:
        # Pick 1 item and move/rotate it to a new legal bag-covered position; re-pack colliding items
        idx = pick_i
        e = items[idx]
        sp = cat.spec_of(e["id"])
        valid = [
            p for p in tbl.get(sp.idx)
            if (p.occ_mask & ~bag_mask) == 0
            and not (p.r == e["at"][0] and p.c == e["at"][1] and p.rot_deg == e["r"])
        ]
        if not valid:
            return None
        # Prefer nearby shifts/rotations half the time, global jump half the time
        if rng.random() < 0.60:
            near = [p for p in valid if abs(p.r - e["at"][0]) + abs(p.c - e["at"][1]) <= 2]
            if near:
                valid = near
        p = rng.choice(valid)
        new_e = {**strip_entry_v3(e, keep_placement=False), "at": [p.r, p.c], "r": p.rot_deg}
        kept = [new_e]
        kept_mask = p.occ_mask
        lifted = list(storage)
        for i, other in enumerate(items):
            if i == idx:
                continue
            if occ_masks[i] & p.occ_mask:
                lifted.append(other)
            else:
                kept.append(other)
                kept_mask |= occ_masks[i]
        res = pack_items_into_board(
            board, bags, bag_mask, kept, kept_mask, lifted, cat, tbl, rng,
            noise=0.35, repair_scorer=repair_scorer,
        )
        res["_origin"] = "local_move"
        return res
    else:
        # Swap two items (prefer similar cell counts so swap succeeds cleanly)
        i = pick_i
        sp_i = cat.spec_of(items[i]["id"])
        peers = [j for j in range(n) if j != i and abs(cat.spec_of(items[j]["id"]).n_cells - sp_i.n_cells) <= 2]
        if not peers:
            peers = [j for j in range(n) if j != i]
        j = rng.choice(peers)
        # Lift i, j and re-insert i near j's position, j near i's position
        ei, ej = items[i], items[j]
        sp_j = cat.spec_of(ej["id"])
        cand_i = [p for p in tbl.get(sp_i.idx) if (p.occ_mask & ~bag_mask) == 0 and abs(p.r - ej["at"][0]) + abs(p.c - ej["at"][1]) <= 1]
        cand_j = [p for p in tbl.get(sp_j.idx) if (p.occ_mask & ~bag_mask) == 0 and abs(p.r - ei["at"][0]) + abs(p.c - ei["at"][1]) <= 1]
        if not cand_i or not cand_j:
            return None
        pi = rng.choice(cand_i)
        non_coll_j = [p for p in cand_j if (p.occ_mask & pi.occ_mask) == 0]
        if not non_coll_j:
            return None
        pj = rng.choice(non_coll_j)
        ni = {**strip_entry_v3(ei, keep_placement=False), "at": [pi.r, pi.c], "r": pi.rot_deg}
        nj = {**strip_entry_v3(ej, keep_placement=False), "at": [pj.r, pj.c], "r": pj.rot_deg}
        kept = [ni, nj]
        kept_mask = pi.occ_mask | pj.occ_mask
        lifted = list(storage)
        for k, other in enumerate(items):
            if k in (i, j):
                continue
            if occ_masks[k] & kept_mask:
                lifted.append(other)
            else:
                kept.append(other)
                kept_mask |= occ_masks[k]
        res = pack_items_into_board(
            board, bags, bag_mask, kept, kept_mask, lifted, cat, tbl, rng,
            noise=0.35, repair_scorer=repair_scorer,
        )
        res["_origin"] = "local_swap"
        return res


def op_bag_rearrange(
    board: dict,
    cat: UniversalCatalogV3,
    tbl: PlacementTableV3,
    rng: random.Random,
    *,
    bag_portfolio: Optional[Sequence[Tuple[List[dict], int]]] = None,
    repair_scorer: Optional[Callable] = None,
) -> Optional[dict]:
    """Universal bag-layer moves:
    (a) O(1) zero-collision swap of two bags with identical occupied cell mask (zero item disturbance!).
    (b) Sub-bag destroy & re-tile (2-4 bags + intersecting items).
    (c) Full jump to an alternate bag footprint from portfolio.
    """
    bags, items, storage, bag_mask, _ = _split_placed(board, cat)
    nb = len(bags)
    if nb < 2:
        return None

    roll = rng.random()
    # (a) Zero-collision identical-shape bag swap (huge value when swapping perk/speed bags under DPS!)
    if roll < 0.45:
        by_shape: Dict[Tuple, List[int]] = {}
        for i, b in enumerate(bags):
            sp = cat.spec_of(b["id"])
            # Group by sorted relative cell shape (rotatable)
            n_c = sp.n_cells
            dims = tuple(sorted(sp.bbox_hw[0]))
            by_shape.setdefault((n_c, dims), []).append(i)
        swappable = []
        for idxs in by_shape.values():
            if len(idxs) >= 2:
                for a_i in range(len(idxs)):
                    for b_i in range(a_i + 1, len(idxs)):
                        ia, ib = idxs[a_i], idxs[b_i]
                        if bags[ia]["id"] != bags[ib]["id"]:
                            swappable.append((ia, ib))
        if swappable:
            ia, ib = rng.choice(swappable)
            ba, bb = bags[ia], bags[ib]
            spa, spb = cat.spec_of(ba["id"]), cat.spec_of(bb["id"])
            ma = cat.item_occ_mask(spa, ba["at"][0], ba["at"][1], ba["r"])
            mb = cat.item_occ_mask(spb, bb["at"][0], bb["at"][1], bb["r"])
            # Find rotation of spa matching mb and rotation of spb matching ma
            pa_new = next((p for p in tbl.get(spa.idx) if p.occ_mask == mb), None)
            pb_new = next((p for p in tbl.get(spb.idx) if p.occ_mask == ma), None)
            if pa_new is not None and pb_new is not None:
                new_bags = list(bags)
                new_bags[ia] = {**strip_entry_v3(ba, keep_placement=False), "at": [pa_new.r, pa_new.c], "r": pa_new.rot_deg}
                new_bags[ib] = {**strip_entry_v3(bb, keep_placement=False), "at": [pb_new.r, pb_new.c], "r": pb_new.rot_deg}
                res = {**board, "items": new_bags + items, "storage": storage, "_origin": "bag_swap_zero"}
                return res

    # (b) Sub-bag re-tile (2-4 bags)
    if roll < 0.85 or not bag_portfolio:
        k = min(nb, rng.randint(2, min(4, nb)))
        lift_b = set(rng.sample(range(nb), k))
        fixed_bags = [bags[i] for i in range(nb) if i not in lift_b]
        lifted_bags = [bags[i] for i in lift_b]
        fixed_mask = 0
        for b in fixed_bags:
            sp = cat.spec_of(b["id"])
            fixed_mask |= cat.item_occ_mask(sp, b["at"][0], b["at"][1], b["r"])
        repacked = pack_bags_greedy(lifted_bags, cat, tbl, rng, mode=rng.randrange(4), fixed_mask=fixed_mask, allow_cpsat=False)
        if repacked is None:
            return None
        new_lifted_bags, new_bag_mask = repacked
        new_bags = fixed_bags + new_lifted_bags
        # Keep items still fully inside fixed_mask (untouched region!) and re-insert displaced items
        kept, kept_mask, lifted_items = [], 0, list(storage)
        for e in items:
            sp = cat.spec_of(e["id"])
            om = cat.item_occ_mask(sp, e["at"][0], e["at"][1], e["r"])
            if (om & ~fixed_mask) == 0:
                kept.append(e)
                kept_mask |= om
            else:
                lifted_items.append(e)
        res = pack_items_into_board(
            board, new_bags, new_bag_mask, kept, kept_mask, lifted_items, cat, tbl, rng,
            noise=rng.uniform(0.35, 1.0), repair_scorer=repair_scorer,
        )
        res["_origin"] = "bag_sub_repack"
        return res

    # (c) Full jump to another bag portfolio layout
    pbags, bmask = rng.choice(bag_portfolio)
    all_items = items + storage
    res = pack_items_into_board(
        board, pbags, bmask, [], 0, all_items, cat, tbl, rng,
        noise=rng.uniform(0.3, 1.1), repair_scorer=repair_scorer,
    )
    res["_origin"] = "bag_portfolio"
    return res


def op_gem_neighbors(
    board: dict,
    cat: UniversalCatalogV3,
    rng: random.Random,
    *,
    limit: int = 8,
) -> List[dict]:
    """Purely universal gem socket / loose-gem neighborhood moves (zero gem-name rules)."""
    bags, items, storage, bag_mask, item_mask = _split_placed(board, cat)
    # Identify socketed hosts, empty sockets, loose gems on board, and gems in storage
    hosts_with_sockets = [i for i, e in enumerate(items) if cat.spec_of(e["id"]).sockets > 0]
    loose_board_gems = [i for i, e in enumerate(items) if cat.spec_of(e["id"]).is_gem]
    sto_gems = [i for i, e in enumerate(storage) if cat.spec_of(e["id"]).is_gem]

    filled_slots: List[Tuple[int, int, str]] = []
    empty_slots: List[Tuple[int, int]] = []
    for i in hosts_with_sockets:
        n_sock = cat.spec_of(items[i]["id"]).sockets
        glist = [gem_key(g) for g in (items[i].get("gems") or [])][:n_sock]
        glist += [None] * (n_sock - len(glist))
        for si, gk in enumerate(glist):
            if gk is not None:
                filled_slots.append((i, si, gk))
            else:
                empty_slots.append((i, si))

    if not filled_slots and not loose_board_gems and not sto_gems:
        return []

    def _clone_items():
        return [
            {**strip_entry_v3(e, keep_placement=True), "gems": [gem_key(g) for g in (e.get("gems") or [])]}
            for e in items
        ], [strip_entry_v3(e, keep_placement=False) for e in storage]

    def _set_slot(it_list, idx, slot, val):
        n_sock = cat.spec_of(it_list[idx]["id"]).sockets
        glist = list(it_list[idx].get("gems") or [])[:n_sock]
        glist += [None] * (n_sock - len(glist))
        glist[slot] = val
        # Trim trailing Nones cleanly
        while glist and glist[-1] is None:
            glist.pop()
        it_list[idx]["gems"] = glist

    out: List[dict] = []
    free_cells = bag_mask & ~item_mask

    for _ in range(limit * 3):
        if len(out) >= limit:
            break
        move = rng.randrange(5)
        it_c, st_c = _clone_items()
        changed = False

        if move == 0 and len(filled_slots) >= 2:
            # Swap two socketed gems (across hosts OR within same host slot order!)
            (i1, s1, g1), (i2, s2, g2) = rng.sample(filled_slots, 2)
            if g1 != g2:
                _set_slot(it_c, i1, s1, g2)
                _set_slot(it_c, i2, s2, g1)
                changed = True

        elif move == 1 and filled_slots and empty_slots:
            # Move a socketed gem to an empty socket
            i1, s1, g1 = rng.choice(filled_slots)
            i2, s2 = rng.choice(empty_slots)
            if (i1, s1) != (i2, s2):
                _set_slot(it_c, i1, s1, None)
                _set_slot(it_c, i2, s2, g1)
                changed = True

        elif move == 2 and empty_slots and (loose_board_gems or sto_gems):
            # Attach a loose/storage gem into an empty socket
            i2, s2 = rng.choice(empty_slots)
            if sto_gems and (not loose_board_gems or rng.random() < 0.7):
                si = rng.choice(sto_gems)
                gk = st_c.pop(si)["id"]
                _set_slot(it_c, i2, s2, gk)
                changed = True
            elif loose_board_gems:
                li = rng.choice(loose_board_gems)
                gk = it_c[li]["id"]
                if li != i2:
                    _set_slot(it_c, i2, s2, gk)
                    it_c.pop(li)
                    changed = True

        elif move == 3 and filled_slots and free_cells:
            # Detach a socketed gem onto an empty 1x1 bag cell (loose gems have distinct effects!)
            i1, s1, g1 = rng.choice(filled_slots)
            bits = []
            m = free_cells
            while m:
                lsb = m & -m
                bits.append(lsb.bit_length() - 1)
                m ^= lsb
            bit = rng.choice(bits)
            _set_slot(it_c, i1, s1, None)
            it_c.append({"id": g1, "gems": [], "at": [bit // COLS, bit % COLS], "r": 0})
            changed = True

        elif move == 4 and filled_slots and (loose_board_gems or sto_gems):
            # Direct 1-step swap between a socketed gem and a loose board/storage gem!
            i1, s1, g1 = rng.choice(filled_slots)
            if sto_gems and (not loose_board_gems or rng.random() < 0.5):
                si = rng.choice(sto_gems)
                g2 = st_c[si]["id"]
                if g2 != g1:
                    _set_slot(it_c, i1, s1, g2)
                    st_c[si] = {"id": g1, "gems": []}
                    changed = True
            elif loose_board_gems:
                li = rng.choice(loose_board_gems)
                g2 = it_c[li]["id"]
                if g2 != g1:
                    _set_slot(it_c, i1, s1, g2)
                    it_c[li] = {**it_c[li], "id": g1, "gems": []}
                    changed = True

        if changed:
            cand = {**board, "items": bags + it_c, "storage": st_c, "_origin": "gem_move"}
            out.append(cand)
    return out


# ─────────────────── Main High-Throughput Search + CRN Racing Loop ───────────────────

@dataclass
class _Cand:
    board: dict
    sig: Tuple
    origin: str
    surr_score: float = 0.0
    outcomes: List[int] = field(default_factory=list)
    margins: List[float] = field(default_factory=list)
    ctimes: List[float] = field(default_factory=list)
    oos_rates: List[float] = field(default_factory=list)
    item_acts: Optional[np.ndarray] = None
    neural_blame: Optional[np.ndarray] = None

    @property
    def n_eval(self) -> int:
        return len(self.outcomes)

    @property
    def win_rate(self) -> float:
        return float(sum(self.outcomes)) / max(1, len(self.outcomes))

    @property
    def mean_margin(self) -> float:
        return float(np.mean(self.margins)) if self.margins else -1.0

    def prefix_key(self, n_shared: int) -> Tuple[int, float, float]:
        k = min(n_shared, len(self.outcomes))
        return (sum(self.outcomes[:k]), sum(self.margins[:k]), self.surr_score)


def _compute_combat_blame(
    cand: _Cand,
    cat: UniversalCatalogV3,
) -> Optional[np.ndarray]:
    """Purely data-driven item blame from neural head and/or real combat activation telemetry."""
    placed_nonbag = [
        e for e in (cand.board.get("items") or [])
        if not e.get("storage") and "at" in e and not cat.spec_of(e["id"]).is_bag
    ]
    n = len(placed_nonbag)
    if n == 0:
        return None
    blame = np.ones(n, dtype=np.float64)
    if cand.neural_blame is not None and len(cand.neural_blame) == n:
        nb = np.asarray(cand.neural_blame, dtype=np.float64)
        # Higher blame = higher chance of being lifted in Destroy
        blame = blame * (0.5 + np.clip(nb, 0.0, 3.0))
    if cand.item_acts is not None:
        # Placed bags come first in assemble_for_sim_v3, followed by non-bags
        n_bags = sum(1 for e in (cand.board.get("items") or []) if not e.get("storage") and "at" in e and cat.spec_of(e["id"]).is_bag)
        if len(cand.item_acts) >= n_bags + n:
            acts = np.asarray(cand.item_acts[n_bags : n_bags + n], dtype=np.float64)
            # Items with can_activate/cd>0 that triggered 0 times get higher destroy weight (purely from runtime physics!)
            for i, e in enumerate(placed_nonbag):
                sp = cat.spec_of(e["id"])
                if sp.cd > 1e-6 and acts[i] < 0.5:
                    blame[i] *= 2.0
    return blame


def pack_items_synergy_tree(
    base_state: dict,
    placed_bags: Sequence[dict],
    bag_mask: int,
    to_place: Sequence[dict],
    affinity_placer,
    cat: UniversalCatalogV3,
    tbl: PlacementTableV3,
    rng: random.Random,
    *,
    noise: float = 0.25,
) -> dict:
    """Zero-hardcoding Prim's Maximum Spanning Synergy-Tree construction!

    Places the highest learned-synergy hub first, then iteratively selects the unplaced item
    with strongest learned star/adj synergy to already-placed items (balanced with n_cells so
    large shapes pack cleanly), naturally assembling chains, clusters, and bag-straddles.
    """
    m = len(to_place)
    if m == 0:
        return {**base_state, "items": [strip_entry_v3(b, keep_placement=True) for b in placed_bags], "storage": []}

    specs = [cat.spec_of(e["id"]) for e in to_place]
    idxs = [sp.idx for sp in specs]
    syn = affinity_placer.inventory_synergy_matrix(idxs)  # (M, M)
    hub_deg = syn.sum(axis=1)                             # (M,)
    prios = np.array([affinity_placer.item_priority(i) for i in idxs], dtype=np.float32)
    cells = np.array([sp.n_cells for sp in specs], dtype=np.float32)

    # Order sequence via Prim's synergy expansion (pure graph theory on learned A_star!)
    remaining = set(range(m))
    # Start with top hub (weighted with cell size and jitter)
    start_scores = hub_deg * 0.7 + cells * 1.4 + prios * 0.5 + np.array([rng.uniform(-1.5, 1.5) for _ in range(m)], dtype=np.float32)
    cur_first = int(np.argmax(start_scores))
    seq = [cur_first]
    remaining.remove(cur_first)
    frontier_syn = syn[cur_first].copy()

    # Keep large items (>=4 cells) high enough priority so they never fail to fit at the end
    while remaining:
        best_u = -1
        best_val = -1e9
        for u in remaining:
            size_urgency = cells[u] * 1.35 if cells[u] >= 4 else cells[u] * 0.65
            val = float(frontier_syn[u]) * 1.4 + size_urgency + float(prios[u]) * 0.25 + rng.uniform(-0.8, 0.8)
            if val > best_val:
                best_val = val
                best_u = u
        seq.append(best_u)
        remaining.remove(best_u)
        frontier_syn += syn[best_u]

    items: List[dict] = []
    item_mask = 0
    storage: List[dict] = []
    spec_bag_mask = _special_bag_mask(placed_bags, cat)
    star_mask = _compute_existing_star_mask(placed_bags, [], cat)

    for u in seq:
        e = to_place[u]
        sp = specs[u]
        free_mask = bag_mask & ~item_mask
        if free_mask.bit_count() < sp.n_cells:
            storage.append(strip_entry_v3(e, keep_placement=False))
            continue
        valid_cands = [p for p in tbl.get(sp.idx) if (p.occ_mask & ~free_mask) == 0]
        if not valid_cands:
            storage.append(strip_entry_v3(e, keep_placement=False))
            continue
        sc = affinity_placer.score_placements(
            sp, valid_cands, bag_mask, item_mask, star_mask, spec_bag_mask,
            items, placed_bags, noise=noise, rng=rng,
        )
        # First item prefers central/compact placement so synergy tree can grow outward on all sides!
        if not items:
            for ci, p in enumerate(valid_cands):
                sc[ci] -= 0.15 * (abs(p.center_r - 3.0) + abs(p.center_c - 4.0))
        chosen = valid_cands[int(np.argmax(sc))]
        items.append({**strip_entry_v3(e, keep_placement=False), "at": [chosen.r, chosen.c], "r": chosen.rot_deg})
        item_mask |= chosen.occ_mask
        for am in chosen.aff_masks:
            star_mask |= am

    board = {
        **base_state,
        "items": [strip_entry_v3(b, keep_placement=True) for b in placed_bags] + items,
        "storage": storage,
    }
    return board


def _affinity_polish(
    board: dict,
    affinity_placer,
    cat: UniversalCatalogV3,
    tbl: PlacementTableV3,
    rng: random.Random,
    *,
    n_steps: int = 16,
    repair_scorer: Optional[Callable] = None,
) -> dict:
    """Fast 1-2ms zero-hardcoding energy hill-climb using CombatAffinityPlacer + exact bag swaps."""
    cur = affinity_placer.optimize_bags_greedy(board, tbl, max_passes=3)
    cur_e = affinity_placer.score_board_fast(cur)
    for step in range(n_steps):
        r = rng.random()
        if r < 0.35:
            cand = op_local_swap_rotate(cur, cat, tbl, rng)
        elif r < 0.65:
            cand = op_window_destroy(cur, cat, tbl, rng, repair_scorer=repair_scorer)
        elif r < 0.88:
            cand = op_blame_or_cluster_destroy(cur, cat, tbl, rng, cluster_mode=True, repair_scorer=repair_scorer)
        else:
            cand = op_bag_rearrange(cur, cat, tbl, rng, repair_scorer=repair_scorer)
        if cand is None or not is_valid_layout_v3(cand, cat):
            continue
        ce = affinity_placer.score_board_fast(cand)
        if ce > cur_e + 1e-4:
            cur = cand
            cur_e = ce
    cur = affinity_placer.optimize_bags_greedy(cur, tbl, max_passes=2)
    return cur


def _make_neural_destroy_task(
    board: dict,
    cat: UniversalCatalogV3,
    rng: random.Random,
    *,
    item_blame: Optional[np.ndarray] = None,
    bag_portfolio: Optional[Sequence[Tuple[List[dict], int]]] = None,
    affinity_placer=None,
) -> Optional[dict]:
    """Create a partial destroy state for Lockstep GPU-Batched SpatialPolicy Repair (zero hardcoding!).

    Covers four universal macro-destroy mechanisms:
    - Learned Synergy-Component Destroy + DFS Chain Re-Insertion (re-unites scattered chains/circuits/hubs!)
    - Large spatial hole (3x4..5x6 -> 25%-45% of board lifted for global basin jumps!)
    - Blame / 2-hop star-cluster destroy (8-16 interacting items lifted)
    - Bag-footprint transplant (alternate bag layout from portfolio, keeping non-colliding items)
    """
    bags, items, storage, bag_mask, _ = _split_placed(board, cat)
    n = len(items)
    if n < 3:
        return None
    occ_masks = [cat.item_occ_mask(cat.spec_of(e["id"]), e["at"][0], e["at"][1], e["r"]) for e in items]
    mode = rng.random()

    if mode < 0.15 and affinity_placer is not None and n >= 6:
        # Learned Synergy-Component Destroy: lift an entire a_star-coupled component (even if scattered!)
        # + a contiguous 3x4 spatial pocket, then re-insert the component FIRST in DFS synergy-chain order!
        idxs_it = [cat.spec_of(e["id"]).idx for e in items]
        syn = affinity_placer.inventory_synergy_matrix(idxs_it)  # (n, n)
        hub_w = np.maximum(0.05, syn.sum(axis=1))
        if item_blame is not None and len(item_blame) == n:
            hub_w = hub_w * np.maximum(0.3, np.asarray(item_blame, dtype=np.float64))
        hub_w = hub_w / hub_w.sum()
        seed_u = int(rng.choices(range(n), weights=hub_w.tolist(), k=1)[0])

        # Grow top-k learned synergy component via greedy DFS on directed a_star + symmetric syn
        a_st = affinity_placer.a_star
        comp_k = min(n, rng.randint(5, min(11, max(5, n // 3))))
        comp_seq = [seed_u]
        comp_set = {seed_u}
        cur_u = seed_u
        for _ in range(comp_k - 1):
            ui = idxs_it[cur_u]
            best_v, best_s = -1, -1e9
            for v in range(n):
                if v in comp_set:
                    continue
                vi = idxs_it[v]
                d_s = max(0.0, float(a_st[:, ui, vi].max())) * 2.0 + float(syn[cur_u, v])
                # Also reward strong connection to ANY already-picked component member
                any_s = max(float(syn[m_i, v]) for m_i in comp_seq)
                sc = d_s + 0.7 * any_s + rng.uniform(-0.2, 0.2)
                if sc > best_s:
                    best_s, best_v = sc, v
            if best_v < 0 or best_s < 0.15:
                break
            comp_seq.append(best_v)
            comp_set.add(best_v)
            cur_u = best_v

        # Also clear a contiguous 3x4 pocket around seed_u so the reunited component has room to assemble!
        sr0, sc0 = items[seed_u]["at"][0], items[seed_u]["at"][1]
        wh, ww = 3, 4
        r0 = max(0, min(ROWS - wh, sr0 - 1))
        c0 = max(0, min(COLS - ww, sc0 - 1))
        pocket = 0
        for rr in range(r0, r0 + wh):
            for cc in range(c0, c0 + ww):
                pocket |= 1 << (rr * COLS + cc)
        pocket_extra = [i for i in range(n) if i not in comp_set and (occ_masks[i] & pocket)]
        # Cap total lifted items at 16 so repair stays fast & crisp
        if len(comp_seq) + len(pocket_extra) > 16:
            rng.shuffle(pocket_extra)
            pocket_extra = pocket_extra[: max(0, 16 - len(comp_seq))]
        lift_set = comp_set | set(pocket_extra)
        kept, kept_mask = [], 0
        for i, e in enumerate(items):
            if i not in lift_set:
                kept.append(e)
                kept_mask |= occ_masks[i]
        # Place the reunited synergy component FIRST in exact DFS chain order, then pocket_extra + storage!
        pocket_extra.sort(key=lambda i: -cat.spec_of(items[i]["id"]).n_cells)
        lifted_ordered = [items[i] for i in comp_seq] + [items[i] for i in pocket_extra] + list(storage)
        return {
            "base_state": board,
            "placed_bags": bags,
            "bag_mask": bag_mask,
            "kept_items": kept,
            "kept_item_mask": kept_mask,
            "lifted_items": lifted_ordered,
            "ordered_lifted": True,
            "temp": rng.uniform(0.15, 0.50),
            "origin": "pol_syncomp_dr",
        }

    if mode < 0.55:
        # Large spatial hole destroy (escapes local optima on dense 63-cell R16-18 boards!)
        wh = rng.choice((3, 4, 4, 5))
        ww = rng.choice((3, 4, 5, 5))
        r0 = rng.randint(0, ROWS - wh)
        c0 = rng.randint(0, COLS - ww)
        win_mask = 0
        for r in range(r0, r0 + wh):
            for c in range(c0, c0 + ww):
                win_mask |= 1 << (r * COLS + c)
        kept, kept_mask, lifted = [], 0, list(storage)
        for i, e in enumerate(items):
            if occ_masks[i] & win_mask:
                lifted.append(e)
            else:
                kept.append(e)
                kept_mask |= occ_masks[i]
        if len(lifted) < 2:
            return None
        return {
            "base_state": board,
            "placed_bags": bags,
            "bag_mask": bag_mask,
            "kept_items": kept,
            "kept_item_mask": kept_mask,
            "lifted_items": lifted,
            "temp": rng.uniform(0.15, 0.55),
            "origin": "pol_hole_dr",
        }

    elif mode < 0.85:
        # Blame-guided 2-hop neighborhood cluster destroy (8-16 items!)
        if item_blame is not None and len(item_blame) == n:
            w = np.maximum(0.05, np.asarray(item_blame, dtype=np.float64))
            w = w / w.sum()
        else:
            w = np.full(n, 1.0 / n, dtype=np.float64)
        anchor = int(rng.choices(range(n), weights=w.tolist(), k=1)[0])
        lift_idxs: Set[int] = {anchor}
        frontier = [anchor]
        target_k = min(n, rng.randint(max(4, n // 4), min(16, max(6, int(n * 0.42)))))
        for _hop in range(2):
            next_f = []
            for u in frontier:
                sp_u = cat.spec_of(items[u]["id"])
                am_u, _ = cat.item_aff_masks(sp_u, items[u]["at"][0], items[u]["at"][1], items[u]["r"])
                nb_mask = _adj4(occ_masks[u])
                for m in am_u:
                    nb_mask |= m
                for j in range(n):
                    if j not in lift_idxs and (occ_masks[j] & nb_mask):
                        lift_idxs.add(j)
                        next_f.append(j)
                        if len(lift_idxs) >= target_k:
                            break
                if len(lift_idxs) >= target_k:
                    break
            frontier = next_f
            if len(lift_idxs) >= target_k or not frontier:
                break
        kept, kept_mask, lifted = [], 0, list(storage)
        for i, e in enumerate(items):
            if i in lift_idxs:
                lifted.append(e)
            else:
                kept.append(e)
                kept_mask |= occ_masks[i]
        return {
            "base_state": board,
            "placed_bags": bags,
            "bag_mask": bag_mask,
            "kept_items": kept,
            "kept_item_mask": kept_mask,
            "lifted_items": lifted,
            "temp": rng.uniform(0.15, 0.55),
            "origin": "pol_cluster_dr",
        }

    else:
        # Alternate bag-footprint transplant + partial neural repair
        if not bag_portfolio or len(bag_portfolio) < 2:
            return None
        new_bags, new_bmask = rng.choice(bag_portfolio)
        # Keep items that still fit cleanly inside new_bmask and lift ~35% of remaining + any out-of-bag items
        kept, kept_mask, lifted = [], 0, list(storage)
        for i, e in enumerate(items):
            if (occ_masks[i] & ~new_bmask) != 0 or rng.random() < 0.35:
                lifted.append(e)
            else:
                kept.append(e)
                kept_mask |= occ_masks[i]
        if len(lifted) < 2:
            return None
        return {
            "base_state": board,
            "placed_bags": new_bags,
            "bag_mask": new_bmask,
            "kept_items": kept,
            "kept_item_mask": kept_mask,
            "lifted_items": lifted,
            "temp": rng.uniform(0.15, 0.50),
            "origin": "pol_bag_dr",
        }


def enumerate_zero_collision_bag_swaps(
    board: dict,
    cat: UniversalCatalogV3,
    tbl: PlacementTableV3,
    rng: random.Random,
    *,
    limit: int = 44,
) -> List[dict]:
    """Purely geometric zero-collision bag-layer neighbors (zero item disturbance, zero bag names!):
    (1) In-place rotation of any bag whose occ_mask stays identical while aff_masks change.
    (2) 1-for-1 exact-mask swap of two bags of different types (or different star orientations).
    (3) 2-for-1 composite bitmask swap: any adjacent bag pair (i, j) whose union mask equals
        a larger bag k's shape (e.g., 1x2 + 1x2 <-> 2x2 or 1x1 + 1x1 <-> 1x2)!
    """
    bags, items, storage, _, _ = _split_placed(board, cat)
    nb = len(bags)
    if nb == 0:
        return []

    specs = [cat.spec_of(b["id"]) for b in bags]
    masks = [cat.item_occ_mask(specs[i], bags[i]["at"][0], bags[i]["at"][1], bags[i]["r"]) for i in range(nb)]
    affs = [cat.item_aff_masks(specs[i], bags[i]["at"][0], bags[i]["at"][1], bags[i]["r"])[0] for i in range(nb)]

    # Pre-index legal placements by occ_mask for each distinct bag item_idx present on this board
    by_mask: Dict[int, Dict[int, List[PlacementCandV3]]] = {}
    for sp_idx in {sp.idx for sp in specs}:
        d: Dict[int, List[PlacementCandV3]] = {}
        for p in tbl.get(sp_idx):
            d.setdefault(p.occ_mask, []).append(p)
        by_mask[sp_idx] = d

    cands: List[dict] = []
    seen = set()

    def _emit(new_bags: List[dict], origin: str):
        bsig = tuple(sorted((e["id"], e["at"][0], e["at"][1], e["r"]) for e in new_bags))
        if bsig not in seen:
            seen.add(bsig)
            cands.append({**board, "items": new_bags + items, "storage": storage, "_origin": origin})

    # (1) In-place star-rotation of star-casting bags
    for i in range(nb):
        if sum(specs[i].star_counts) == 0:
            continue
        for p in by_mask[specs[i].idx].get(masks[i], ()):
            if p.aff_masks != affs[i]:
                nbags = list(bags)
                nbags[i] = {**strip_entry_v3(bags[i], keep_placement=False), "at": [p.r, p.c], "r": p.rot_deg}
                _emit(nbags, "v5_bag_rot")

    # (2) 1-for-1 exact-mask bag swaps (prioritize different bag types!)
    pairs_1v1 = []
    for i in range(nb):
        for j in range(i + 1, nb):
            if specs[i].idx == specs[j].idx and sum(specs[i].star_counts) == 0:
                continue
            if specs[i].n_cells != specs[j].n_cells:
                continue
            pi_list = by_mask[specs[i].idx].get(masks[j])
            pj_list = by_mask[specs[j].idx].get(masks[i])
            if pi_list and pj_list:
                pairs_1v1.append((i, j, pi_list, pj_list))
    rng.shuffle(pairs_1v1)
    for i, j, pi_list, pj_list in pairs_1v1:
        if len(cands) >= limit:
            break
        pi = rng.choice(pi_list)
        pj = rng.choice(pj_list)
        nbags = list(bags)
        nbags[i] = {**strip_entry_v3(bags[i], keep_placement=False), "at": [pi.r, pi.c], "r": pi.rot_deg}
        nbags[j] = {**strip_entry_v3(bags[j], keep_placement=False), "at": [pj.r, pj.c], "r": pj.rot_deg}
        _emit(nbags, "v5_bag_1v1")

    # (3) 2-for-1 composite bitmask bag swaps (e.g. 1x2 + 1x2 <-> 2x2, 1x1 + 1x1 <-> 1x2!)
    if len(cands) < limit:
        # Index single bags by cell count >= 2
        by_nc: Dict[int, List[int]] = {}
        for k in range(nb):
            if specs[k].n_cells >= 2:
                by_nc.setdefault(specs[k].n_cells, []).append(k)
        # Find adjacent pairs (i, j) whose combined cell count matches some single bag k
        comp_moves = []
        for i in range(nb):
            adj_i = _adj4(masks[i])
            for j in range(i + 1, nb):
                if (masks[j] & adj_i) == 0:
                    continue
                tot_c = specs[i].n_cells + specs[j].n_cells
                ks = by_nc.get(tot_c)
                if not ks:
                    continue
                union_ij = masks[i] | masks[j]
                for k in ks:
                    if k == i or k == j:
                        continue
                    pk_list = by_mask[specs[k].idx].get(union_ij)
                    if not pk_list:
                        continue
                    # Can (i, j) tile masks[k]?
                    mk = masks[k]
                    pi_sub = [p for p in tbl.get(specs[i].idx) if (p.occ_mask & ~mk) == 0]
                    if not pi_sub:
                        continue
                    found_pair = None
                    for pi in pi_sub:
                        rem = mk & ~pi.occ_mask
                        pj_sub = by_mask[specs[j].idx].get(rem)
                        if pj_sub:
                            found_pair = (pi, pj_sub[0], pk_list[0])
                            break
                    if found_pair is not None:
                        comp_moves.append((i, j, k, found_pair))
        rng.shuffle(comp_moves)
        for i, j, k, (pi, pj, pk) in comp_moves:
            if len(cands) >= limit:
                break
            nbags = list(bags)
            nbags[i] = {**strip_entry_v3(bags[i], keep_placement=False), "at": [pi.r, pi.c], "r": pi.rot_deg}
            nbags[j] = {**strip_entry_v3(bags[j], keep_placement=False), "at": [pj.r, pj.c], "r": pj.rot_deg}
            nbags[k] = {**strip_entry_v3(bags[k], keep_placement=False), "at": [pk.r, pk.c], "r": pk.rot_deg}
            _emit(nbags, "v5_bag_2v1")

    return cands[:limit]


def v5_bag_polish(
    board: dict,
    surrogate_fn: Callable,
    cat: UniversalCatalogV3,
    tbl: PlacementTableV3,
    rng: random.Random,
    *,
    max_passes: int = 2,
    limit: int = 44,
) -> Tuple[dict, float]:
    """Direct V5 coordinate ascent over 1-for-1, 2-for-1 composite, and star-rotation zero-collision bag swaps!"""
    cur = board
    sc0, _ = surrogate_fn([cur])
    cur_sc = float(sc0[0])
    for _ in range(max_passes):
        swaps = enumerate_zero_collision_bag_swaps(cur, cat, tbl, rng, limit=limit)
        if not swaps:
            break
        scores, _ = surrogate_fn(swaps)
        best_i = int(np.argmax(scores))
        if float(scores[best_i]) > cur_sc + 1e-3:
            cur = swaps[best_i]
            cur_sc = float(scores[best_i])
        else:
            break
    return cur, cur_sc


def op_v5_item_sweep_proposals(
    board: dict,
    cat: UniversalCatalogV3,
    tbl: PlacementTableV3,
    rng: random.Random,
    *,
    repair_scorer: Optional[Callable] = None,
    item_blame: Optional[np.ndarray] = None,
    n_proposals: int = 24,
) -> List[dict]:
    """Pick 1 high-impact / high-blame item and sweep diverse placements across 7x9 for V5 to pick the global optimum!"""
    bags, items, storage, bag_mask, _ = _split_placed(board, cat)
    n = len(items)
    if n < 2:
        return []
    occ_masks = [cat.item_occ_mask(cat.spec_of(e["id"]), e["at"][0], e["at"][1], e["r"]) for e in items]

    # Weight selection toward high-cell / high-star / high-blame items (purely structural, zero item names!)
    weights = []
    for i, e in enumerate(items):
        sp = cat.spec_of(e["id"])
        bl = float(item_blame[i]) if (item_blame is not None and i < len(item_blame)) else 1.0
        w = (sp.n_cells * 1.2 + sum(sp.star_counts) * 0.35 + (1.5 if sp.dps > 0 or sp.block > 0 else 0.3)) * max(0.3, bl)
        weights.append(max(0.1, w))
    idx = int(rng.choices(range(n), weights=weights, k=1)[0])
    e = items[idx]
    sp = cat.spec_of(e["id"])
    valid = [
        p for p in tbl.get(sp.idx)
        if (p.occ_mask & ~bag_mask) == 0
        and not (p.r == e["at"][0] and p.c == e["at"][1] and p.rot_deg == e["r"])
    ]
    if not valid:
        return []
    if len(valid) > n_proposals:
        valid = rng.sample(valid, n_proposals)
    out: List[dict] = []
    for p in valid:
        new_e = {**strip_entry_v3(e, keep_placement=False), "at": [p.r, p.c], "r": p.rot_deg}
        kept = [new_e]
        kept_mask = p.occ_mask
        lifted = list(storage)
        for i, other in enumerate(items):
            if i == idx:
                continue
            if occ_masks[i] & p.occ_mask:
                lifted.append(other)
            else:
                kept.append(other)
                kept_mask |= occ_masks[i]
        res = pack_items_into_board(
            board, bags, bag_mask, kept, kept_mask, lifted, cat, tbl, rng,
            noise=0.25, repair_scorer=repair_scorer,
        )
        res["_origin"] = "v5_item_sweep"
        out.append(res)
    return out


def enumerate_all_gem_moves(board: dict, cat: UniversalCatalogV3, rng: random.Random, *, limit: int = 44) -> List[dict]:
    """Deterministic enumeration of all distinct 1-step gem swaps/moves for direct V5 scoring."""
    bags, items, storage, bag_mask, item_mask = _split_placed(board, cat)
    hosts = [i for i, e in enumerate(items) if cat.spec_of(e["id"]).sockets > 0]
    loose_b = [i for i, e in enumerate(items) if cat.spec_of(e["id"]).is_gem]
    sto_g = [i for i, e in enumerate(storage) if cat.spec_of(e["id"]).is_gem]

    filled: List[Tuple[int, int, str]] = []
    empty: List[Tuple[int, int]] = []
    for i in hosts:
        ns = cat.spec_of(items[i]["id"]).sockets
        gl = [gem_key(g) for g in (items[i].get("gems") or [])][:ns]
        gl += [None] * (ns - len(gl))
        for si, gk in enumerate(gl):
            if gk is not None:
                filled.append((i, si, gk))
            else:
                empty.append((i, si))
    if not filled and not loose_b and not sto_g:
        return []

    def _clone():
        return (
            [{**strip_entry_v3(e, keep_placement=True), "gems": [gem_key(g) for g in (e.get("gems") or [])]} for e in items],
            [strip_entry_v3(e, keep_placement=False) for e in storage],
        )

    def _set_slot(it_list, idx, slot, val):
        ns = cat.spec_of(it_list[idx]["id"]).sockets
        gl = list(it_list[idx].get("gems") or [])[:ns]
        gl += [None] * (ns - len(gl))
        gl[slot] = val
        while gl and gl[-1] is None:
            gl.pop()
        it_list[idx]["gems"] = gl

    out: List[dict] = []
    seen = set()

    def _emit(it_c, st_c):
        b = {**board, "items": bags + it_c, "storage": st_c, "_origin": "v5_gem_sweep"}
        sig = layout_signature_v3(b)
        if sig not in seen:
            seen.add(sig)
            out.append(b)

    # All filled <-> filled swaps (different gem types)
    for a in range(len(filled)):
        i1, s1, g1 = filled[a]
        for b_i in range(a + 1, len(filled)):
            i2, s2, g2 = filled[b_i]
            if g1 != g2:
                it_c, st_c = _clone()
                _set_slot(it_c, i1, s1, g2)
                _set_slot(it_c, i2, s2, g1)
                _emit(it_c, st_c)

    # All filled -> empty moves
    for i1, s1, g1 in filled:
        for i2, s2 in empty:
            if (i1, s1) != (i2, s2):
                it_c, st_c = _clone()
                _set_slot(it_c, i1, s1, None)
                _set_slot(it_c, i2, s2, g1)
                _emit(it_c, st_c)

    # All loose/storage <-> filled swaps & -> empty attaches
    for li in loose_b:
        g2 = items[li]["id"]
        for i1, s1, g1 in filled:
            if g1 != g2:
                it_c, st_c = _clone()
                _set_slot(it_c, i1, s1, g2)
                it_c[li] = {**it_c[li], "id": g1, "gems": []}
                _emit(it_c, st_c)
        for i2, s2 in empty:
            if li != i2:
                it_c, st_c = _clone()
                _set_slot(it_c, i2, s2, g2)
                it_c.pop(li)
                _emit(it_c, st_c)

    for si_idx in sto_g:
        g2 = storage[si_idx]["id"]
        for i1, s1, g1 in filled:
            if g1 != g2:
                it_c, st_c = _clone()
                _set_slot(it_c, i1, s1, g2)
                st_c[si_idx] = {"id": g1, "gems": []}
                _emit(it_c, st_c)
        for i2, s2 in empty:
            it_c, st_c = _clone()
            _set_slot(it_c, i2, s2, g2)
            st_c.pop(si_idx)
            _emit(it_c, st_c)

    if len(out) > limit:
        rng.shuffle(out)
        out = out[:limit]
    return out


def solve_board_fast_direct(
    state: dict,
    *,
    surrogate_fn: Callable[[Sequence[dict]], Tuple[np.ndarray, Optional[List[np.ndarray]]]],
    spatial_policy,
    affinity_placer=None,
    n_boards: int = 16,
    do_bag_polish: bool = True,
    do_gem_polish: bool = True,
    seed: int = 42,
) -> dict:
    """Zero-simulator ultra-fast placement tier (~150-250ms R16-18, ~50ms R1-12) for real-time Buy-AI PPO rollouts.

    Pipeline (100% zero-hardcoding):
    1. Lockstep GPU-batched SpatialPolicyV5 construction of `n_boards` diverse boards (~130-185ms on R16-18).
    2. Optional fast Affinity greedy gem socketing on each candidate (~2ms total).
    3. One batched V5 surrogate GPU pass (~12ms) to select Top-1 board.
    4. Optional 1-pass zero-collision V5 bag polish (1v1 + 2v1) + exhaustive V5 gem polish on Top-1 (~25ms).
    """
    from backpack_v3.splits import strip_positions_to_inventory
    t0 = time.perf_counter()
    rng = random.Random(seed)
    cat = get_catalog_v3()
    tbl = get_placement_table_v3()
    cold = strip_positions_to_inventory(state)
    bags, items = _extract_inventory(cold, cat)

    temps = (0.0, 0.15, 0.22, 0.30, 0.38, 0.48, 0.60, 0.72)
    cands = spatial_policy.construct_boards_batched(
        cold,
        rng,
        n_boards=n_boards,
        bag_portfolio=None,
        temperatures=temps,
        affinity_placer=affinity_placer,
    )
    if not cands:
        bag_pots = None
        if affinity_placer is not None and bags and items:
            it_idxs = [cat.spec_of(e["id"]).idx for e in items]
            bag_pots = {cat.spec_of(b["id"]).idx: affinity_placer.bag_potential_for_inventory(cat.spec_of(b["id"]).idx, it_idxs) for b in bags}
        bag_port = generate_bag_portfolio(bags, cat, tbl, rng, n_target=4, bag_potentials=bag_pots, max_time_s=0.05)
        prio_fn = affinity_placer.item_priority if affinity_placer is not None else None
        rep_cb = affinity_placer.make_repair_callback(noise=0.2, rng=rng) if affinity_placer is not None else None
        for pb, bm in bag_port[:2]:
            b = pack_items_into_board(cold, pb, bm, [], 0, items, cat, tbl, rng, item_priority_fn=prio_fn, repair_scorer=rep_cb)
            if b is not None and is_valid_layout_v3(b, cat):
                cands.append(b)
    if not cands:
        raise RuntimeError("solve_board_fast_direct failed to produce any legal layout")

    has_gems = any(cat.spec_of(e["id"]).is_gem for e in items) or any(e.get("gems") for e in items)
    if affinity_placer is not None and has_gems:
        cands = [affinity_placer.optimize_gems_greedy(b, rng=rng, noise=0.0) for b in cands]

    # Deduplicate before V5 scoring
    uniq: List[dict] = []
    seen = set()
    for b in cands:
        sig = layout_signature_v3(b)
        if sig not in seen:
            seen.add(sig)
            uniq.append(b)

    scores, _ = surrogate_fn(uniq)
    order = np.argsort(-scores)
    best_i = int(order[0])
    best_b = uniq[best_i]
    best_sc = float(scores[best_i])
    best_origin = str(best_b.get("_origin", "fast_direct"))

    # Optional 1-wave zero-sim batched neural LNS repair on Top-3 (~45ms in C11+bf16) for big jump!
    if len(items) >= 8 and n_boards >= 12:
        repair_tasks = []
        top_parents = [uniq[int(i)] for i in order[: min(3, len(order))]]
        for pi_idx in range(12):
            parent = top_parents[pi_idx % len(top_parents)]
            p_bags = [e for e in parent["items"] if cat.spec_of(e["id"]).is_bag]
            p_items = [e for e in parent["items"] if not cat.spec_of(e["id"]).is_bag]
            if len(p_items) < 4:
                continue
            bm = 0
            for bg in p_bags:
                bm |= cat.item_occ_mask(cat.spec_of(bg["id"]), bg["at"][0], bg["at"][1], bg["r"])
            # Spatial 4x4 window hole lift
            wh, ww = rng.choice(((3, 4), (4, 4), (4, 5)))
            r0 = rng.randint(0, ROWS - wh)
            c0 = rng.randint(0, COLS - ww)
            wmask = 0
            for rr in range(r0, r0 + wh):
                for cc in range(c0, c0 + ww):
                    wmask |= 1 << (rr * COLS + cc)
            kept, lifted = [], []
            kmask = 0
            for it in p_items:
                im = cat.item_occ_mask(cat.spec_of(it["id"]), it["at"][0], it["at"][1], it["r"])
                if im & wmask:
                    lifted.append(strip_entry_v3(it, keep_placement=False))
                else:
                    kept.append(it)
                    kmask |= im
            lifted.extend(strip_entry_v3(e, keep_placement=False) for e in (parent.get("storage") or []))
            if not lifted:
                continue
            repair_tasks.append({
                "base_state": cold,
                "placed_bags": p_bags,
                "bag_mask": bm,
                "kept_items": kept,
                "kept_item_mask": kmask,
                "lifted_items": lifted,
                "temp": 0.12 + 0.10 * (pi_idx % 4),
                "origin": "fast_direct+lns",
            })
        if repair_tasks:
            repaired = spatial_policy.repair_boards_batched(
                repair_tasks, rng, rnd=float(state.get("round") or 16), affinity_placer=affinity_placer
            )
            if affinity_placer is not None and has_gems:
                repaired = [affinity_placer.optimize_gems_greedy(b, rng=rng, noise=0.0) for b in repaired]
            new_r = []
            for rb in repaired:
                rsig = layout_signature_v3(rb)
                if rsig not in seen:
                    seen.add(rsig)
                    new_r.append(rb)
            if new_r:
                r_scores, _ = surrogate_fn(new_r)
                ri = int(np.argmax(r_scores))
                if float(r_scores[ri]) > best_sc + 1e-5:
                    best_b, best_sc, best_origin = new_r[ri], float(r_scores[ri]), "fast_direct+lns"
                uniq.extend(new_r)

    if do_bag_polish:
        bp_b, bp_sc = v5_bag_polish(best_b, surrogate_fn, cat, tbl, rng, max_passes=1, limit=24)
        if bp_sc > best_sc + 1e-5:
            best_b, best_sc, best_origin = bp_b, bp_sc, "fast_direct+bag"

    if do_gem_polish and has_gems:
        gem_props = enumerate_all_gem_moves(best_b, cat, rng, limit=16)
        if gem_props:
            g_scores, _ = surrogate_fn(gem_props)
            gi = int(np.argmax(g_scores))
            if float(g_scores[gi]) > best_sc + 1e-5:
                best_b, best_sc, best_origin = gem_props[gi], float(g_scores[gi]), "fast_direct+gem"

    return {
        "board": best_b,
        "win_rate": 0.0,
        "mean_margin": 0.0,
        "eval_count": 0,
        "surr_score": best_sc,
        "origin": best_origin,
        "lns_rounds": 0,
        "unique_seen": len(uniq),
        "total_sims": 0,
        "elapsed_s": time.perf_counter() - t0,
    }


def solve_board_v3(
    state: dict,
    search_opponents: Sequence[dict],
    *,
    seed: int = 42,
    budget_s: float = 3.0,
    n_threads: int = 16,
    stage_fights: Tuple[int, int, int] = (32, 64, 160),
    lns_proposals_per_round: int = 72,
    lns_eval_k: int = 24,
    surrogate_fn: Optional[Callable[[Sequence[dict]], Tuple[np.ndarray, Optional[List[np.ndarray]]]]] = None,
    repair_scorer: Optional[Callable] = None,
    affinity_placer=None,
    spatial_policy=None,
    opp_cache: Optional[PackedOpponentCache] = None,
    record_per_item: bool = False,
    return_trace: bool = False,
) -> dict:
    """Solve one Backpack Battles inventory with zero-hardcoding universal LNS + v0.7.6 CRN Racing."""
    if budget_s <= 0.45 and spatial_policy is not None and surrogate_fn is not None:
        return solve_board_fast_direct(
            state,
            surrogate_fn=surrogate_fn,
            spatial_policy=spatial_policy,
            affinity_placer=affinity_placer,
            n_boards=12 if budget_s <= 0.25 else 16,
            seed=seed,
        )
    t_start = time.perf_counter()
    deadline = t_start + budget_s
    rng = random.Random(seed)
    cat = get_catalog_v3()
    tbl = get_placement_table_v3()
    sim = get_v3_simulator()
    if opp_cache is None:
        opp_cache = PackedOpponentCache(sim, cat.bag_keys)

    if repair_scorer is None and affinity_placer is not None:
        repair_scorer = affinity_placer.make_repair_callback(noise=0.35, rng=rng)
    prio_fn = affinity_placer.item_priority if affinity_placer is not None else None

    s1, s2, s3 = stage_fights
    low_cpu = n_threads <= 4
    if not low_cpu and budget_s >= 6.0 and s3 < 224:
        s3 = 224
    sched = build_crn_schedule(search_opponents, s3, seed=seed ^ 0x5A17)

    bags, items = _extract_inventory(state, cat)
    has_gems = any(cat.spec_of(e["id"]).is_gem or any(gem_key(g) for g in (e.get("gems") or [])) for e in items)

    # Phase 1: Diverse Combat-Clustered Bag Portfolio + Synergy-Tree Initial Population
    bag_potentials = None
    if affinity_placer is not None:
        item_idxs = [cat.spec_of(e["id"]).idx for e in items]
        bag_potentials = {
            cat.spec_of(b["id"]).idx: affinity_placer.bag_potential_for_inventory(cat.spec_of(b["id"]).idx, item_idxs)
            for b in bags
        }
    n_bag_layouts = (4 if low_cpu else (6 if budget_s <= 4.0 else 10))
    bag_portfolio = generate_bag_portfolio(bags, cat, tbl, rng, n_target=n_bag_layouts, bag_potentials=bag_potentials)
    if not bag_portfolio:
        raise RuntimeError(f"Failed to pack bags for {state.get('name')}")

    seen_sigs: Set[Tuple] = set()
    init_boards: List[dict] = []
    n_init_target = (14 if budget_s <= 6.5 else 24) if low_cpu else (26 if budget_s <= 4.0 else 56)
    init_cap_s = min(1.5, budget_s * 0.28) if low_cpu else (min(0.45, budget_s * 0.19) if budget_s <= 4.0 else min(1.05, budget_s * 0.15))
    t_init_deadline = time.perf_counter() + init_cap_s
    rnd_f = float(state.get("round") or 16)

    # Phase 1A: Batched GPU SpatialPolicyNetV3 + Prim Synergy-Tree construction!
    if spatial_policy is not None:
        n_pol_target = (3 if budget_s <= 6.5 else (5 if budget_s <= 13.0 else 7)) if low_cpu else (10 if budget_s <= 4.0 else 18)
        pol_boards = spatial_policy.construct_boards_batched(
            state, rng, n_boards=n_pol_target, bag_portfolio=bag_portfolio,
            temperatures=(0.0, 0.20, 0.35, 0.55, 0.75, 0.95),
            affinity_placer=affinity_placer,
        )
        for i, b in enumerate(pol_boards):
            if affinity_placer is not None:
                b = affinity_placer.optimize_bags_greedy(b, tbl, max_passes=2)
                if i < 3 and time.perf_counter() < t_init_deadline - 0.05:
                    b = _affinity_polish(b, affinity_placer, cat, tbl, rng, n_steps=10, repair_scorer=repair_scorer)
            sig = layout_signature_v3(b)
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                init_boards.append(b)
            if affinity_placer is not None and has_gems and i < 4:
                bg = affinity_placer.optimize_gems_greedy(b, rng=rng, noise=0.08 if i > 0 else 0.0)
                if is_valid_layout_v3(bg, cat):
                    gsig = layout_signature_v3(bg)
                    if gsig not in seen_sigs:
                        seen_sigs.add(gsig)
                        bg["_origin"] = "pol_gem"
                        init_boards.append(bg)

    # Phase 1B: Diverse Synergy-Tree / Affinity-Guided initial boards (broad exploration outside policy!)
    for i in range(n_init_target * 2):
        if len(init_boards) >= n_init_target or (len(init_boards) >= 8 and time.perf_counter() > t_init_deadline):
            break
        pbags, bmask = bag_portfolio[i % len(bag_portfolio)]
        if affinity_placer is not None:
            seed_noise = rng.uniform(0.05, 0.75)
            seed_scorer = affinity_placer.make_repair_callback(noise=seed_noise, rng=rng)
            if i % 3 != 2:
                b = pack_items_synergy_tree(state, pbags, bmask, items, affinity_placer, cat, tbl, rng, noise=seed_noise)
            else:
                b = pack_items_into_board(
                    state, pbags, bmask, [], 0, items, cat, tbl, rng,
                    noise=rng.uniform(0.15, 1.0), repair_scorer=seed_scorer, item_priority_fn=prio_fn,
                )
            if i < 6 and time.perf_counter() < t_init_deadline - 0.04:
                b = _affinity_polish(b, affinity_placer, cat, tbl, rng, n_steps=6, repair_scorer=seed_scorer)
            else:
                b = affinity_placer.optimize_bags_greedy(b, tbl, max_passes=2)
            if has_gems and i % 2 == 0:
                bg = affinity_placer.optimize_gems_greedy(b, rng=rng, noise=0.12 if i > 0 else 0.0)
                if is_valid_layout_v3(bg, cat):
                    b = bg
        else:
            b = pack_items_into_board(
                state, pbags, bmask, [], 0, items, cat, tbl, rng,
                noise=rng.uniform(0.15, 1.35),
                repair_scorer=repair_scorer,
                item_priority_fn=prio_fn,
            )
        b["_origin"] = "init"
        sig = layout_signature_v3(b)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            init_boards.append(b)

    def _score_and_select(boards: List[dict], k_keep: int) -> List[_Cand]:
        if not boards:
            return []
        if surrogate_fn is not None:
            scores, blames = surrogate_fn(boards)
            scores = np.asarray(scores, dtype=np.float64)
            order = np.argsort(-scores).tolist()
            # High-recall selection: top (k_keep - 2) + 2 random exploration slots to prevent proxy lock-in
            n_top = max(1, k_keep - 2)
            picked = order[:n_top]
            rem = order[n_top:]
            if rem and len(picked) < k_keep:
                picked.extend(rng.sample(rem, min(k_keep - len(picked), len(rem))))
            return [
                _Cand(
                    board=boards[i],
                    sig=layout_signature_v3(boards[i]),
                    origin=str(boards[i].get("_origin", "lns")),
                    surr_score=float(scores[i]),
                    neural_blame=blames[i] if (blames is not None and i < len(blames)) else None,
                )
                for i in picked
            ]
        # No surrogate: select diverse sample across origins
        picked_b = boards if len(boards) <= k_keep else rng.sample(boards, k_keep)
        return [
            _Cand(board=b, sig=layout_signature_v3(b), origin=str(b.get("_origin", "lns")))
            for b in picked_b
        ]

    total_sims = 0

    def _advance(cands: Sequence[_Cand], target_n: int, *, rec_items: bool = False) -> None:
        nonlocal total_sims
        # Group by current n_eval so we run ONE big C++ batch per slice!
        by_start: Dict[int, List[_Cand]] = {}
        for c in cands:
            if c.n_eval < target_n:
                by_start.setdefault(c.n_eval, []).append(c)
        for cur_n, group in by_start.items():
            sub_sched = sched[cur_n:target_n]
            if not sub_sched:
                continue
            evals = evaluate_candidates_batch(
                state,
                [c.board for c in group],
                sub_sched,
                bag_keys=cat.bag_keys,
                opp_cache=opp_cache,
                n_threads=n_threads,
                record_per_item=(rec_items and cur_n == 0),
                training=True,
            )
            total_sims += len(group) * len(sub_sched)
            for c, ev in zip(group, evals):
                c.outcomes.extend(ev["outcomes"])
                c.margins.extend(ev["margins"])
                c.ctimes.append(ev["combat_time"])
                c.oos_rates.append(ev["oos_rate"])
                if "item_acts" in ev and c.item_acts is None:
                    c.item_acts = ev["item_acts"]

    init_eval_k = (8 if budget_s <= 6.5 else (10 if budget_s <= 13.0 else 12)) if low_cpu else (24 if budget_s <= 4.0 else 32)
    tracked: List[_Cand] = _score_and_select(init_boards, min(init_eval_k, len(init_boards)))
    _advance(tracked, s1, rec_items=record_per_item)

    def _bag_sig(b: dict) -> Tuple:
        return tuple(sorted((e["id"], e["at"][0], e["at"][1], e["r"]) for e in b["items"] if cat.spec_of(e["id"]).is_bag))

    # Phase 2: Two-Stage Hierarchical Inner Beam-LNS (Affinity 130->44 Pre-Screen + Every-Gen Batched Neural Repair -> V5)
    # + Periodic Outer v0.7.6 Combat Grounding!
    if low_cpu:
        inner_steps = (2 if budget_s <= 6.5 else 3) if surrogate_fn is not None else 1
        inner_v5_budget = (16 if budget_s <= 6.5 else 20) if surrogate_fn is not None else min(16, lns_proposals_per_round)
        raw_bitmask_target = 64 if (surrogate_fn is not None and affinity_placer is not None) else inner_v5_budget
        ground_k = 5 if budget_s <= 6.5 else (6 if budget_s <= 13.0 else 8)
    else:
        inner_steps = (5 if budget_s <= 4.0 else 6) if surrogate_fn is not None else 1
        inner_v5_budget = 44 if surrogate_fn is not None else lns_proposals_per_round
        raw_bitmask_target = 130 if (surrogate_fn is not None and affinity_placer is not None) else inner_v5_budget
        ground_k = min(lns_eval_k, 16 if budget_s <= 4.0 else 22)
    beam_size = 10

    def _select_diverse_beam(pool: Sequence[_Cand], k: int, *, by_combat: bool = False) -> List[_Cand]:
        if by_combat:
            ranked = sorted(pool, key=lambda c: c.prefix_key(min(c.n_eval, s2 if c.n_eval >= s2 else s1)), reverse=True)
        else:
            ranked = sorted(pool, key=lambda c: c.surr_score, reverse=True)
        out_b: List[_Cand] = []
        used_sigs: Set[Tuple] = set()
        bsig_cnt: Dict[Tuple, int] = {}
        for c in ranked:
            if len(out_b) >= k:
                break
            if c.sig in used_sigs:
                continue
            bs = _bag_sig(c.board)
            if bsig_cnt.get(bs, 0) < 3:
                out_b.append(c)
                used_sigs.add(c.sig)
                bsig_cnt[bs] = bsig_cnt.get(bs, 0) + 1
        for c in ranked:
            if len(out_b) >= k:
                break
            if c.sig not in used_sigs:
                out_b.append(c)
                used_sigs.add(c.sig)
        return out_b

    # Initialize Beam with 50% top real-combat + 50% top V5 (never drop a strong V5 board due to s1=32 noise!)
    if surrogate_fn is not None:
        c_half = _select_diverse_beam(tracked, beam_size // 2, by_combat=True)
        c_sigs = {c.sig for c in c_half}
        v_half = [c for c in _select_diverse_beam(tracked, beam_size, by_combat=False) if c.sig not in c_sigs]
        beam: List[_Cand] = c_half + v_half[: beam_size - len(c_half)]
    else:
        beam = _select_diverse_beam(tracked, beam_size, by_combat=True)
    reserve_final = min(3.5, max(1.4, budget_s * 0.25)) if low_cpu else min(0.75, budget_s * 0.16)
    lns_round = 0

    while tracked and time.perf_counter() < deadline - reserve_final:
        wave_uneval: List[_Cand] = []

        for _in_step in range(inner_steps):
            if time.perf_counter() >= deadline - reserve_final:
                break
            lns_round += 1
            parents = beam[: min(6, len(beam))]
            if not parents:
                break
            parent_blames = [_compute_combat_blame(p, cat) for p in parents]

            proposals: List[dict] = []

            # (A) Lockstep GPU-Batched SpatialPolicy Macro Destroy-and-Repair (6 boards every 3rd gen -> 30+ gens at 8s!)
            neural_props: List[dict] = []
            if spatial_policy is not None and (_in_step % 3 == 0):
                n_neural_rep = 6 if budget_s <= 4.0 else 6
                neural_tasks = []
                for ni in range(n_neural_rep):
                    pi = ni % len(parents)
                    t_item = _make_neural_destroy_task(
                        parents[pi].board, cat, rng,
                        item_blame=parent_blames[pi],
                        bag_portfolio=bag_portfolio,
                        affinity_placer=affinity_placer,
                    )
                    if t_item is not None:
                        neural_tasks.append(t_item)
                if neural_tasks:
                    repaired_list = spatial_policy.repair_boards_batched(
                        neural_tasks, rng, rnd=rnd_f, affinity_placer=affinity_placer,
                    )
                    for rb in repaired_list:
                        if affinity_placer is not None:
                            rb = affinity_placer.optimize_bags_greedy(rb, tbl, max_passes=1)
                        sig = layout_signature_v3(rb)
                        if sig not in seen_sigs:
                            seen_sigs.add(sig)
                            neural_props.append(rb)

            # (B) High-Throughput Bitmask Local / Window / Cluster / Bag / Gem Proposals + Affinity Pre-Screening!
            raw_props: List[dict] = []
            max_gen_t = time.perf_counter() + min(0.065, max(0.015, (deadline - reserve_final - time.perf_counter()) * 0.25))
            attempts = 0
            while len(raw_props) < raw_bitmask_target and attempts < raw_bitmask_target * 2 + 24:
                if attempts % 16 == 0 and time.perf_counter() >= max_gen_t:
                    break
                attempts += 1
                pi = attempts % len(parents)
                p_cand = parents[pi]
                p_blame = parent_blames[pi]
                op_r = rng.random()
                cand_b: Optional[dict] = None
                if op_r < 0.30:
                    cand_b = op_local_swap_rotate(p_cand.board, cat, tbl, rng, repair_scorer=repair_scorer, item_blame=p_blame)
                elif op_r < 0.52:
                    cand_b = op_window_destroy(p_cand.board, cat, tbl, rng, repair_scorer=repair_scorer)
                elif op_r < 0.70:
                    cand_b = op_blame_or_cluster_destroy(p_cand.board, cat, tbl, rng, item_blame=p_blame, cluster_mode=True, repair_scorer=repair_scorer)
                elif op_r < 0.82:
                    cand_b = op_blame_or_cluster_destroy(p_cand.board, cat, tbl, rng, item_blame=p_blame, cluster_mode=False, repair_scorer=repair_scorer)
                elif op_r < 0.93 or not has_gems:
                    cand_b = op_bag_rearrange(p_cand.board, cat, tbl, rng, bag_portfolio=bag_portfolio, repair_scorer=repair_scorer)
                else:
                    for gb in op_gem_neighbors(p_cand.board, cat, rng, limit=3):
                        gsig = layout_signature_v3(gb)
                        if gsig not in seen_sigs:
                            seen_sigs.add(gsig)
                            raw_props.append(gb)
                    continue

                if cand_b is not None:
                    if affinity_placer is not None and (attempts % 5 == 0):
                        cand_b = affinity_placer.optimize_bags_greedy(cand_b, tbl, max_passes=1)
                    sig = layout_signature_v3(cand_b)
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        raw_props.append(cand_b)

            # Fast 0.08ms/board Affinity Pre-Screening (with storage penalty!): Top-(v5_slots - 6) + 6 diversity!
            v5_slots = max(12, inner_v5_budget - len(neural_props))
            if affinity_placer is not None and len(raw_props) > v5_slots:
                aff_sc = np.array([affinity_placer.score_board_fast(b) - 8.0 * len(b.get("storage") or []) for b in raw_props], dtype=np.float64)
                ord_a = np.argsort(-aff_sc).tolist()
                n_top_a = max(6, v5_slots - 6)
                picked_a = [raw_props[i] for i in ord_a[:n_top_a]]
                rem_a = [raw_props[i] for i in ord_a[n_top_a:]]
                if rem_a and len(picked_a) < v5_slots:
                    picked_a.extend(rng.sample(rem_a, min(v5_slots - len(picked_a), len(rem_a))))
                proposals = neural_props + picked_a
            else:
                proposals = neural_props + raw_props[:v5_slots]

            if not proposals:
                break

            if surrogate_fn is not None:
                scores, blames = surrogate_fn(proposals)
                scores = np.asarray(scores, dtype=np.float64)
                step_cands = [
                    _Cand(
                        board=proposals[i],
                        sig=layout_signature_v3(proposals[i]),
                        origin=str(proposals[i].get("_origin", "lns")),
                        surr_score=float(scores[i]),
                        neural_blame=blames[i] if (blames is not None and i < len(blames)) else None,
                    )
                    for i in range(len(proposals))
                ]
                wave_uneval.extend(step_cands)
                # Immediately evolve Beam upward along V5 gradient (keeping bag-footprint diversity!)
                beam = _select_diverse_beam(list(beam) + step_cands, beam_size, by_combat=False)
            else:
                step_cands = [
                    _Cand(board=b, sig=layout_signature_v3(b), origin=str(b.get("_origin", "lns")))
                    for b in proposals
                ]
                wave_uneval.extend(step_cands)

        # Outer v0.7.6 Real-Combat Grounding Wave (eliminates Proxy Hacking!)
        if not wave_uneval:
            break
        if surrogate_fn is not None:
            # Ground Top-(ground_k - 2) highest-V5 diverse climbers + 2 exploration climbers
            v5_div = _select_diverse_beam(wave_uneval, max(1, ground_k - 2), by_combat=False)
            v5_sigs = {c.sig for c in v5_div}
            rem_u = [c for c in wave_uneval if c.sig not in v5_sigs]
            to_ground = list(v5_div) + (rng.sample(rem_u, min(2, len(rem_u))) if rem_u else [])
        else:
            to_ground = wave_uneval if len(wave_uneval) <= ground_k else rng.sample(wave_uneval, ground_k)

        _advance(to_ground, s1, rec_items=record_per_item)
        tracked.extend(to_ground)

        if s2 > s1 and time.perf_counter() < deadline - reserve_final:
            top_s1 = sorted(tracked, key=lambda c: c.prefix_key(s1), reverse=True)[:6]
            _advance(top_s1, s2, rec_items=False)

        # Anti-Proxy-Hacking Beam Re-Seeding: 50% top REAL combat winners + 50% top V5 climbers!
        combat_half = _select_diverse_beam(tracked, beam_size // 2, by_combat=True)
        combat_sigs = {c.sig for c in combat_half}
        v5_half = [c for c in beam if c.sig not in combat_sigs][: beam_size - len(combat_half)]
        beam = combat_half + v5_half

    # Phase 3: Finalist V5 Bag Polish (1v1 + 2v1 zero-collision!) + CRN Confirmation Racing on Finalists up to s3
    n_fin_target = (4 if budget_s <= 6.5 else 6) if low_cpu else 10
    n_fin_combat = max(1, (n_fin_target * 7) // 10)
    pool_s2 = [c for c in tracked if c.n_eval >= s2]
    if len(pool_s2) < n_fin_target:
        top_extra = [c for c in sorted(tracked, key=lambda c: c.prefix_key(s1), reverse=True) if c not in pool_s2]
        pool_s2.extend(top_extra[: n_fin_target - len(pool_s2)])
    finalists = sorted(pool_s2, key=lambda c: c.prefix_key(min(c.n_eval, s2)), reverse=True)[:n_fin_combat]
    fin_sigs = {c.sig for c in finalists}
    if surrogate_fn is not None and len(finalists) < n_fin_target:
        v5_top = [c for c in sorted(tracked, key=lambda c: c.surr_score, reverse=True) if c.sig not in fin_sigs][: n_fin_target - len(finalists)]
        finalists.extend(v5_top)
        fin_sigs.update(c.sig for c in v5_top)
    if len(finalists) < n_fin_target:
        rem_f = [c for c in sorted(pool_s2, key=lambda c: c.prefix_key(min(c.n_eval, s2)), reverse=True) if c.sig not in fin_sigs]
        finalists.extend(rem_f[: n_fin_target - len(finalists)])

    # Direct V5 zero-collision bag-layer polish on top-2 finalists before final s3 race!
    if surrogate_fn is not None and time.perf_counter() < deadline - (0.6 if low_cpu else 0.14):
        bag_polished: List[_Cand] = []
        for f_c in finalists[:2]:
            bp_b, bp_sc = v5_bag_polish(f_c.board, surrogate_fn, cat, tbl, rng, max_passes=1, limit=24 if low_cpu else 32)
            bp_sig = layout_signature_v3(bp_b)
            if bp_sig not in fin_sigs and bp_sig not in seen_sigs:
                seen_sigs.add(bp_sig)
                fin_sigs.add(bp_sig)
                bag_polished.append(_Cand(board=bp_b, sig=bp_sig, origin="v5_bag_polish", surr_score=bp_sc))
        if bag_polished:
            tracked.extend(bag_polished)
            finalists.extend(bag_polished)

    _advance(finalists, s3, rec_items=False)
    best = max(finalists, key=lambda c: c.prefix_key(s3))

    # Phase 4: Exhaustive Universal Finalist Gem Polish on Top Finalists (V5-scored + s3 CRN raced!)
    if has_gems and time.perf_counter() < deadline - (1.2 if low_cpu else 0.05):
        gem_props: List[dict] = []
        for f_c in finalists[: (2 if low_cpu else 3)]:
            for gb in enumerate_all_gem_moves(f_c.board, cat, rng, limit=12 if low_cpu else 20):
                gsig = layout_signature_v3(gb)
                if gsig not in seen_sigs:
                    seen_sigs.add(gsig)
                    gem_props.append(gb)
        if gem_props:
            gem_cands = _score_and_select(gem_props, min(8 if low_cpu else 20, len(gem_props)))
            _advance(gem_cands, s1, rec_items=False)
            top_g = sorted(gem_cands, key=lambda c: c.prefix_key(s1), reverse=True)[: (2 if low_cpu else 4)]
            _advance(top_g, s3, rec_items=False)
            tracked.extend(gem_cands)
            best_g = max(top_g, key=lambda c: c.prefix_key(s3))
            if best_g.prefix_key(s3) > best.prefix_key(s3):
                best = best_g

    clean_board = {
        **best.board,
        "items": [strip_entry_v3(e, keep_placement=True) for e in best.board["items"]],
        "storage": [strip_entry_v3(e, keep_placement=False) for e in (best.board.get("storage") or [])],
    }
    clean_board.pop("_origin", None)

    elapsed = time.perf_counter() - t_start
    result = {
        "board": clean_board,
        "win_rate": best.win_rate,
        "mean_margin": best.mean_margin,
        "eval_count": best.n_eval,
        "surr_score": best.surr_score,
        "origin": best.origin,
        "lns_rounds": lns_round,
        "unique_seen": len(seen_sigs),
        "total_sims": total_sims,
        "elapsed_s": elapsed,
    }
    if return_trace:
        trace = []
        for c in tracked:
            cb = {
                **c.board,
                "items": [strip_entry_v3(e, keep_placement=True) for e in c.board["items"]],
                "storage": [strip_entry_v3(e, keep_placement=False) for e in (c.board.get("storage") or [])],
            }
            cb.pop("_origin", None)
            trace.append({
                "board": cb,
                "origin": c.origin,
                "surr_score": c.surr_score,
                "win_rate": c.win_rate,
                "hp_margin": c.mean_margin,
                "combat_time": float(np.mean(c.ctimes)) if c.ctimes else 0.0,
                "oos_rate": float(np.mean(c.oos_rates)) if c.oos_rates else 0.0,
                "n_eval": c.n_eval,
                "outcomes": c.outcomes,
                "item_acts": c.item_acts.tolist() if c.item_acts is not None else None,
            })
        result["trace"] = trace
    return result
