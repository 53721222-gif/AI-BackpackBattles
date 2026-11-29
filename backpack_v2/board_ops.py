"""Fast 63-bit bitmask geometry, exact legality checks, bag packing, and layout deduplication."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
import math
import random
import time

from simulator.godot_order import sort_custom
from backpack_v2 import COLS, ROTATIONS, ROWS
from backpack_v2.semantics import ItemSpec, STAR_COLORS, SemanticCatalog, get_catalog

FULL_BOARD_MASK = (1 << (ROWS * COLS)) - 1


@dataclass(frozen=True)
class PlacementCand:
    """Precomputed valid placement candidate for an item at (r, c, rot_idx)."""

    r: int
    c: int
    rot_idx: int
    rot_deg: int
    occ_mask: int
    aff_masks: Tuple[int, int, int, int]
    center_r: float
    center_c: float
    n_cells: int


class PlacementTable:
    """Precomputes all in-bounds (r, c, rot) bitmask candidates for all 519 items."""

    def __init__(self, cat: SemanticCatalog):
        self.cat = cat
        self.cands: List[List[PlacementCand]] = []
        # Deduplicated by (occ_mask, aff_masks) ONLY if geometrically indistinguishable?
        # Keep unique (r, c, rot_idx) for exact schema-2 reconstruction, or per-spec unique rotation transforms.
        for sp in cat.specs:
            item_cands: List[PlacementCand] = []
            seen_geom = set()
            for ri in range(4):
                h, w = sp.bbox_hw[ri]
                occ = sp.occ_cells[ri]
                aff = sp.aff_cells[ri]
                # If two rotations produce identical (occ, aff) relative offsets, deduplicate symmetric rotations!
                geom_sig = (occ, aff)
                if geom_sig in seen_geom:
                    continue
                seen_geom.add(geom_sig)
                rot_deg = ROTATIONS[ri]
                cr_off = sum(rr for rr, _ in occ) / len(occ)
                cc_off = sum(cc for _, cc in occ) / len(occ)
                for r0 in range(ROWS - h + 1):
                    for c0 in range(COLS - w + 1):
                        om = 0
                        for dr, dc in occ:
                            om |= 1 << ((r0 + dr) * COLS + (c0 + dc))
                        am = [0, 0, 0, 0]
                        for ci in STAR_COLORS:
                            m = 0
                            for dr, dc in aff[ci]:
                                rr, cc = r0 + dr, c0 + dc
                                if 0 <= rr < ROWS and 0 <= cc < COLS:
                                    m |= 1 << (rr * COLS + cc)
                            am[ci] = m
                        item_cands.append(
                            PlacementCand(
                                r=r0,
                                c=c0,
                                rot_idx=ri,
                                rot_deg=rot_deg,
                                occ_mask=om,
                                aff_masks=(am[0], am[1], am[2], am[3]),
                                center_r=r0 + cr_off,
                                center_c=c0 + cc_off,
                                n_cells=len(occ),
                            )
                        )
            self.cands.append(item_cands)

    def get(self, item_idx: int) -> List[PlacementCand]:
        return self.cands[item_idx]


_TABLE: Optional[PlacementTable] = None


def get_placement_table() -> PlacementTable:
    global _TABLE
    if _TABLE is None:
        _TABLE = PlacementTable(get_catalog())
    return _TABLE


def item_occ_mask(spec: ItemSpec, r: int, c: int, rot_deg: int) -> int:
    ri = (int(rot_deg) // 90) % 4
    m = 0
    for dr, dc in spec.occ_cells[ri]:
        rr, cc = r + dr, c + dc
        if not (0 <= rr < ROWS and 0 <= cc < COLS):
            return -1
        m |= 1 << (rr * COLS + cc)
    return m


def item_aff_masks(spec: ItemSpec, r: int, c: int, rot_deg: int) -> Tuple[int, int, int, int]:
    ri = (int(rot_deg) // 90) % 4
    out = []
    for ci in STAR_COLORS:
        m = 0
        for dr, dc in spec.aff_cells[ri][ci]:
            rr, cc = r + dr, c + dc
            if 0 <= rr < ROWS and 0 <= cc < COLS:
                m |= 1 << (rr * COLS + cc)
        out.append(m)
    return (out[0], out[1], out[2], out[3])


def is_valid_layout_fast(
    layout_items: Sequence[dict],
    storage_items: Sequence[dict] = (),
    cat: Optional[SemanticCatalog] = None,
) -> bool:
    """Fast exact check equivalent to backpack_ai.board.validate_layout."""
    if cat is None:
        cat = get_catalog()
    bag_mask = 0
    item_mask = 0
    for e in layout_items:
        if e.get("storage") or "at" not in e:
            continue
        key = e.get("id") or e.get("key") or ""
        if key not in cat.key_to_idx:
            return False
        sp = cat.spec_of(key)
        r0, c0 = int(e["at"][0]), int(e["at"][1])
        rot = int(e.get("r", 0) or 0) % 360
        if rot not in ROTATIONS:
            return False
        om = item_occ_mask(sp, r0, c0, rot)
        if om < 0:
            return False
        if sp.is_bag:
            if bag_mask & om:
                return False
            bag_mask |= om
        else:
            if item_mask & om:
                return False
            item_mask |= om
    if item_mask & ~bag_mask:
        return False
    for e in storage_items:
        key = e.get("id") or e.get("key") or ""
        if key not in cat.key_to_idx:
            return False
        if cat.spec_of(key).mandatory_static:
            return False
    return True


def strip_for_entry(entry: dict, *, keep_placement: bool = True) -> dict:
    """Preserve instance metadata (gems, crafted, effects, pd) faithfully."""
    out = {"id": entry.get("id") or entry.get("key")}
    if "gems" in entry:
        out["gems"] = list(entry["gems"])
    for k in ("crafted", "effects", "pd", "instance_id", "fusion_locked"):
        if k in entry:
            out[k] = entry[k]
    if keep_placement and "at" in entry:
        out["at"] = [int(entry["at"][0]), int(entry["at"][1])]
        out["r"] = int(entry.get("r", 0) or 0) % 360
    return out


def assemble_for_sim(board: dict, cat: Optional[SemanticCatalog] = None) -> dict:
    """Sort bags before non-bags matching backpack_ai/budget.py::battle_inputs."""
    if cat is None:
        cat = get_catalog()
    entries = list(board.get("items") or [])
    sort_custom(entries, key=lambda it: -int(cat.spec_of(it.get("id") or it.get("key")).is_bag))
    return {**board, "items": entries}


def topology_key(layout: dict, cat: Optional[SemanticCatalog] = None) -> Tuple:
    """Canonical board signature invariant up to identical-item ordering/swaps."""
    import json
    if cat is None:
        cat = get_catalog()
    placed = []
    for e in layout.get("items") or []:
        if e.get("storage") or "at" not in e:
            continue
        gems = tuple(
            g if isinstance(g, str) else (g.get("id") or g.get("key") or "" if isinstance(g, dict) else "")
            for g in (e.get("gems") or [])
        )
        eff = e.get("effects")
        eff_sig = json.dumps(eff, sort_keys=True) if eff else ""
        placed.append((
            e.get("id") or e.get("key"),
            int(e["at"][0]),
            int(e["at"][1]),
            int(e.get("r", 0) or 0) % 360,
            bool(e.get("crafted", False)),
            eff_sig,
            gems,
        ))
    placed.sort()
    sto = sorted((e.get("id") or e.get("key") or "") for e in (layout.get("storage") or []))
    return (tuple(placed), tuple(sto))


def extract_inventory_parts(state: dict, cat: Optional[SemanticCatalog] = None) -> Tuple[List[dict], List[dict]]:
    """Split state['items'] + state['storage'] into (bags, non_bags) preserving all instance fields."""
    if cat is None:
        cat = get_catalog()
    bags: List[dict] = []
    items: List[dict] = []
    for e in list(state.get("items") or []) + list(state.get("storage") or []):
        key = e.get("id") or e.get("key") or ""
        sp = cat.spec_of(key)
        clean = strip_for_entry(e, keep_placement=False)
        if sp.is_bag:
            bags.append(clean)
        else:
            items.append(clean)
    return bags, items


def pack_bags_contiguous(
    bags: Sequence[dict],
    rng: random.Random,
    *,
    prior_layout: Optional[Sequence[dict]] = None,
    compact_center: bool = True,
    allow_cpsat: bool = True,
    perk_first: Optional[bool] = None,
) -> Optional[Tuple[List[dict], int]]:
    """Pack all bags cleanly on 7x9, preferring contiguous central connected footprints."""
    cat = get_catalog()
    tbl = get_placement_table()
    if perk_first is None:
        perk_first = rng.random() < 0.55

    def _bag_order_key(pair: Tuple[int, dict]) -> tuple:
        sp = cat.spec_of(pair[1]["id"])
        is_perk = 1 if (sp.bag_speed_bonus > 0 or sp.is_engineer_box or sp.bag_block_bonus > 0) else 0
        if perk_first:
            return (-is_perk, -(1 if sp.bag_speed_bonus > 0 else 0), -len(sp.occ_cells[0]), rng.random())
        return (-len(sp.occ_cells[0]), -is_perk, rng.random())

    indexed = list(enumerate(bags))
    indexed.sort(key=_bag_order_key)

    placed_out: List[Optional[dict]] = [None] * len(bags)
    placed_specs: List[Optional[ItemSpec]] = [None] * len(bags)

    # Backtracking search with tight heuristics (fast for 1..20 bags)
    order_pos = [idx for idx, _ in indexed]
    n_b = len(order_pos)

    def score_cand(cand: PlacementCand, sp_cand: ItemSpec, cur_mask: int) -> float:
        if cur_mask == 0:
            # Prefer central-upper interior so large weapons/circuits/straddles have room
            return -((cand.center_r - 2.5) ** 2 + (cand.center_c - 4.0) ** 2) * 0.55 + rng.uniform(-0.35, 0.35)
        adj_hits = 0
        m = cand.occ_mask
        while m:
            lsb = m & -m
            pos = lsb.bit_length() - 1
            r, c = divmod(pos, COLS)
            if r > 0 and ((cur_mask >> ((r - 1) * COLS + c)) & 1):
                adj_hits += 1
            if r + 1 < ROWS and ((cur_mask >> ((r + 1) * COLS + c)) & 1):
                adj_hits += 1
            if c > 0 and ((cur_mask >> (r * COLS + (c - 1))) & 1):
                adj_hits += 1
            if c + 1 < COLS and ((cur_mask >> (r * COLS + (c + 1))) & 1):
                adj_hits += 1
            m ^= lsb
        strip_bonus = 0.0
        if sp_cand.bag_speed_bonus > 0:
            c_cells = sp_cand.occ_cells[cand.rot_idx]
            h_span = max(rr for rr, _ in c_cells) - min(rr for rr, _ in c_cells) + 1
            w_span = max(cc for _, cc in c_cells) - min(cc for _, cc in c_cells) + 1
            for pb, psp in zip(placed_out, placed_specs):
                if pb is not None and psp is not None and psp.bag_speed_bonus > 0:
                    pr, pc = int(pb["at"][0]), int(pb["at"][1])
                    prot = int(pb.get("r", 0) or 0)
                    # Strong reward for broadside parallel alignment (e.g. stacked 1x2s / row of 2x1s) enabling 3-4x straddles!
                    if (prot % 180) == (cand.rot_deg % 180):
                        if h_span > w_span and cand.r == pr and abs(cand.c - pc) == 1:
                            strip_bonus += 5.5
                        elif w_span > h_span and cand.c == pc and abs(cand.r - pr) == 1:
                            strip_bonus += 5.5
                        elif (cand.r == pr and abs(cand.c - pc) <= 2) or (cand.c == pc and abs(cand.r - pr) <= 2):
                            strip_bonus += 2.2
        dist = (cand.center_r - 3.0) ** 2 + (cand.center_c - 4.0) ** 2
        return adj_hits * 3.0 + strip_bonus - (0.38 if compact_center else 0.1) * dist + rng.uniform(-0.4, 0.4)

    # For very dense boards (>=17 bags), skip slow sequential backtracking and jump straight to focused CP-SAT
    if len(bags) >= 17 and allow_cpsat:
        return pack_bags_cpsat(bags, rng=rng, perk_first=perk_first)

    nodes_left = [220]

    def backtrack(step: int, cur_mask: int) -> Optional[int]:
        if step == n_b:
            return cur_mask
        if nodes_left[0] <= 0:
            return None
        nodes_left[0] -= 1
        orig_idx = order_pos[step]
        entry = bags[orig_idx]
        sp = cat.spec_of(entry["id"])
        valid = [c for c in tbl.get(sp.idx) if (c.occ_mask & cur_mask) == 0]
        if not valid:
            return None
        valid.sort(key=lambda c: score_cand(c, sp, cur_mask), reverse=True)
        # Try top candidates with bounded branching factor so fallback to CP-SAT triggers in <5ms
        branch = 12 if step < 2 else (4 if step < 6 else 2)
        for cand in valid[:branch]:
            placed_out[orig_idx] = {**entry, "at": [cand.r, cand.c], "r": cand.rot_deg}
            placed_specs[orig_idx] = sp
            res = backtrack(step + 1, cur_mask | cand.occ_mask)
            if res is not None:
                return res
            if nodes_left[0] <= 0:
                break
        placed_out[orig_idx] = None
        placed_specs[orig_idx] = None
        return None

    final_mask = backtrack(0, 0)
    if final_mask is not None:
        return [p for p in placed_out if p is not None], final_mask

    # Fallback: randomized OR-Tools CP-SAT exact packing with focused perk clustering
    return pack_bags_cpsat(bags, rng=rng, perk_first=perk_first) if allow_cpsat else None


def pack_bags_cpsat(
    bags: Sequence[dict],
    rng: Optional[random.Random] = None,
    *,
    perk_first: bool = True,
    focus_rc: Optional[Tuple[float, float]] = None,
    pref_rot180: Optional[int] = None,
) -> Optional[Tuple[List[dict], int]]:
    """Exact CP-SAT solver for tricky multi-bag layouts with clustered central speed/perk bands."""
    from ortools.sat.python import cp_model

    cat = get_catalog()
    tbl = get_placement_table()
    model = cp_model.CpModel()
    cell_vars: Dict[int, List] = {bit: [] for bit in range(ROWS * COLS)}
    vars_per_bag = []

    if focus_rc is None:
        focus_rc = (
            rng.choice(((2.5, 3.8), (3.0, 3.5), (3.0, 4.5), (3.5, 4.0)))
            if rng is not None
            else (3.0, 4.0)
        )
    if pref_rot180 is None:
        pref_rot180 = (rng.choice((0, 90)) if rng is not None else 90)
    ar, ac = focus_rc

    for b_idx, entry in enumerate(bags):
        sp = cat.spec_of(entry["id"])
        cands = tbl.get(sp.idx)
        b_vars = []
        is_perk = (sp.bag_speed_bonus > 0 or sp.is_engineer_box or sp.bag_block_bonus > 0)
        for c_idx, cand in enumerate(cands):
            v = model.NewBoolVar(f"b{b_idx}_{c_idx}")
            b_vars.append((v, cand, sp.bag_speed_bonus > 0, is_perk))
            m = cand.occ_mask
            while m:
                lsb = m & -m
                cell_vars[lsb.bit_length() - 1].append(v)
                m ^= lsb
        model.AddExactlyOne([v for v, _, _, _ in b_vars])
        vars_per_bag.append((entry, b_vars))

    for bit, vs in cell_vars.items():
        if len(vs) > 1:
            model.AddAtMostOne(vs)

    # Tightly cluster speed/perk bags in interior at (ar, ac) with parallel alignment; keep other bags compact
    obj_terms = []
    for _, b_vars in vars_per_bag:
        for v, cand, is_fanny, is_perk in b_vars:
            if perk_first and is_fanny:
                dist = int(round(((cand.center_r - ar) ** 2 + (cand.center_c - ac) ** 2) * 18.0))
                if cand.r == 0 or cand.r >= ROWS - 1:
                    dist += 18
                if (cand.rot_deg % 180) == pref_rot180:
                    dist -= 10
                if rng is not None:
                    dist += rng.randint(-2, 2)
            elif perk_first and is_perk:
                dist = int(round(((cand.center_r - ar) ** 2 + (cand.center_c - ac) ** 2) * 10.0))
                if rng is not None:
                    dist += rng.randint(-2, 2)
            else:
                dist = int(round(((cand.center_r - 3.0) ** 2 + (cand.center_c - 4.0) ** 2) * 2.0))
                if rng is not None:
                    dist += rng.randint(-3, 3)
            obj_terms.append(v * dist)
    model.Minimize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 0.14
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    out = []
    mask = 0
    for entry, b_vars in vars_per_bag:
        for v, cand, _, _ in b_vars:
            if solver.Value(v):
                out.append({**entry, "at": [cand.r, cand.c], "r": cand.rot_deg})
                mask |= cand.occ_mask
                break
    return out, mask


def _adj4_mask(mask: int) -> int:
    # 7 rows x 9 cols bitmask 4-neighbors
    left = (mask & ~0x0040201008040201) >> 1
    right = (mask & ~0x1008040201008040) << 1
    up = mask >> COLS
    down = (mask << COLS) & 0x7FFFFFFFFFFFFFFF
    return (left | right | up | down) & ~mask


def prepack_bag_pool(
    bags: Sequence[dict],
    rng: random.Random,
    *,
    n_tilings: int = 10,
    time_cap_s: float = 1.1,
) -> List[Tuple[List[dict], int]]:
    """Build a diverse pool of 4-connected bag tilings covering both perk-band centers and size-compact layouts."""
    t0 = time.perf_counter()
    pool: List[Tuple[List[dict], int]] = []
    seen_masks: Set[int] = set()
    # Also track speed-bag layout diversity (not only outer footprint mask!)
    seen_sigs: Set[Tuple] = set()
    cat = get_catalog()
    for i in range(max(n_tilings * 3, 18)):
        if len(pool) >= n_tilings:
            break
        if i > 0 and (time.perf_counter() - t0) > time_cap_s:
            break
        sub_rng = random.Random(rng.randrange(1 << 30))
        pf_mode = (i % 4 != 3)
        res = pack_bags_contiguous(
            bags,
            sub_rng,
            allow_cpsat=(i < 5 or (time.perf_counter() - t0) < time_cap_s * 0.78),
            perk_first=pf_mode,
        )
        if res is None:
            continue
        pb, bm = res
        sig = (bm, tuple(sorted((b["id"], tuple(b["at"]), int(b.get("r", 0) or 0)) for b in pb if cat.spec_of(b["id"]).bag_speed_bonus > 0 or cat.spec_of(b["id"]).is_engineer_box)))
        if sig not in seen_sigs or not pool:
            seen_sigs.add(sig)
            seen_masks.add(bm)
            pool.append((pb, bm))
    return pool


def item_placement_priority(sp: ItemSpec, *, has_bag_of_stones: bool = False) -> Tuple[int, float, int]:
    """Principled construction ordering: mandatory -> chain/circuit/hub/carry anchors -> followers -> fillers."""
    if sp.mandatory_static:
        tier = 0
    elif sp.is_deck or sp.is_bag_of_stones or (has_bag_of_stones and sp.is_stone_tag):
        tier = 1
    elif sp.recipient_weight >= 1.45 or sp.star_out_total >= 4 or sp.is_amp_source or sp.is_speed_source or sp.is_charge_source:
        tier = 2
    elif sp.is_potion and sum(len(s) for s in sp.aff_cells[0]) == 0:
        tier = 2  # Place target Potions (e.g. Strong Heroic) before trigger Potions below them
    elif sp.is_charge_relay or sp.reacts_to_charge or sp.requires_star_target or sp.dps > 0 or sp.is_potion:
        tier = 3
    else:
        tier = 4
    prio_score = (
        sp.recipient_weight
        + 0.45 * float(sum(1 for sc in STAR_COLORS if sp.has_star_color[sc]))
        + 0.20 * float(len(sp.occ_cells[0]))
        + (0.8 if sp.dps > 0 and sp.stamina_cost > 0 else 0.0)
    )
    return (tier, -prio_score, -len(sp.occ_cells[0]))


def pack_card_chain_onto_board(
    bag_mask: int,
    kept_mask: int,
    decks: Sequence[dict],
    cards: Sequence[dict],
    rng: random.Random,
    *,
    noise: float = 0.2,
) -> Tuple[List[dict], List[dict], int]:
    """Place Deck of Cards + Cards as a contiguous unbroken directed chain (Deck -> C0 -> C1 -> ...)."""
    cat = get_catalog()
    tbl = get_placement_table()
    if not decks:
        return [], list(cards), 0

    free_mask = bag_mask & ~kept_mask
    deck_entry = strip_for_entry(decks[0], keep_placement=False)
    deck_sp = cat.spec_of(deck_entry["id"])
    # Legal Deck positions where its 1-cell primary star lands inside open free_mask
    deck_cands = [
        cd for cd in tbl.get(deck_sp.idx)
        if (cd.occ_mask & bag_mask) == cd.occ_mask
        and (cd.occ_mask & kept_mask) == 0
        and (cd.aff_masks[0] & free_mask) != 0
    ]
    if not deck_cands:
        return [], list(decks) + list(cards), 0

    # Order cards to explore high-synergy card orders cleanly with controlled randomness
    rem_cards = [strip_for_entry(c, keep_placement=False) for c in cards]
    order_mode = rng.randrange(3)
    if order_mode == 0:
        rem_cards.sort(key=lambda e: (-cat.spec_of(e["id"]).recipient_weight, rng.random() * max(0.05, noise)))
    elif order_mode == 1:
        rem_cards.sort(key=lambda e: (-cat.spec_of(e["id"]).expected_act_rate, -cat.spec_of(e["id"]).recipient_weight, rng.random() * max(0.05, noise)))
    else:
        rng.shuffle(rem_cards)

    best_chain: List[dict] = []
    best_mask = 0
    # Score Deck starting candidates by 3-hop reachable corridor size beyond Deck's star cell
    scored_decks = []
    for cd in deck_cands:
        nf = free_mask & ~cd.occ_mask
        reach = cd.aff_masks[0] & nf
        r1 = reach | (_adj4_mask(reach) & nf)
        r2 = r1 | (_adj4_mask(r1) & nf)
        corridor = r2.bit_count()
        dist = (cd.center_r - 3.0) ** 2 + (cd.center_c - 4.0) ** 2
        scored_decks.append((float(corridor) * 0.5 - 0.05 * dist + rng.uniform(-0.8, 0.8), cd))
    scored_decks.sort(key=lambda x: x[0], reverse=True)
    start_pool = [cd for _, cd in scored_decks[:14]]
    if len(scored_decks) > 14:
        rest = [cd for _, cd in scored_decks[14:]]
        rng.shuffle(rest)
        start_pool.extend(rest[:6])

    for attempt_idx, d_cd in enumerate(start_pool):
        cur_occ = d_cd.occ_mask
        cur_star = d_cd.aff_masks[0]
        cur_placed = [{**deck_entry, "at": [d_cd.r, d_cd.c], "r": d_cd.rot_deg}]
        used_mask = kept_mask | cur_occ
        avail = list(rem_cards)
        if attempt_idx % 3 == 2:
            rng.shuffle(avail)

        while avail:
            # Find any card in avail that can extend the chain cleanly without boxing itself in
            nxt_best = None
            nxt_idx = -1
            for ci_card, c_entry in enumerate(avail):
                csp = cat.spec_of(c_entry["id"])
                local_cands = []
                for cd in tbl.get(csp.idx):
                    if (cd.occ_mask & bag_mask) != cd.occ_mask or (cd.occ_mask & used_mask) != 0:
                        continue
                    if (cd.occ_mask & cur_star) == 0:
                        continue
                    next_free = bag_mask & ~(used_mask | cd.occ_mask)
                    s1 = cd.aff_masks[0] & next_free
                    can_continue = 1.0 if s1 != 0 else 0.0
                    s2 = (_adj4_mask(s1) & next_free).bit_count() if s1 else 0
                    s3 = (_adj4_mask(s1 | (_adj4_mask(s1) & next_free)) & next_free).bit_count() if s1 else 0
                    sc_val = (
                        can_continue * (4.0 if len(avail) > 1 else 0.4)
                        + 0.25 * float(s2)
                        + 0.12 * float(s3)
                        + (0.15 if len(avail) > 1 else 0.0) * csp.recipient_weight
                        + rng.uniform(-noise * 0.4, noise * 0.4)
                    )
                    local_cands.append((sc_val, cd))
                if local_cands:
                    local_cands.sort(key=lambda x: x[0], reverse=True)
                    sc_top, cd_top = local_cands[0]
                    if nxt_best is None or sc_top > nxt_best[0]:
                        nxt_best = (sc_top, cd_top)
                        nxt_idx = ci_card

            if nxt_best is None:
                break
            chosen_cd = nxt_best[1]
            chosen_entry = avail.pop(nxt_idx)
            cur_placed.append({**chosen_entry, "at": [chosen_cd.r, chosen_cd.c], "r": chosen_cd.rot_deg})
            used_mask |= chosen_cd.occ_mask
            cur_star = chosen_cd.aff_masks[0]

        if len(cur_placed) > len(best_chain):
            best_chain = cur_placed
            best_mask = used_mask & ~kept_mask
            if len(best_chain) == 1 + len(rem_cards):
                break

    if not best_chain:
        return [], list(decks) + list(cards), 0
    # Identify leftover cards (preserve duplicates accurately via multiset count)
    placed_counts: Dict[str, int] = {}
    for pe in best_chain:
        placed_counts[pe["id"]] = placed_counts.get(pe["id"], 0) + 1
    leftover: List[dict] = []
    for e in list(decks) + list(cards):
        k = e["id"]
        if placed_counts.get(k, 0) > 0:
            placed_counts[k] -= 1
        else:
            leftover.append(strip_for_entry(e, keep_placement=False))
    return best_chain, leftover, best_mask


def pack_potion_chain_onto_board(
    bag_mask: int,
    kept_mask: int,
    potions: Sequence[dict],
    rng: random.Random,
    *,
    noise: float = 0.2,
) -> Tuple[List[dict], List[dict], int]:
    """Co-place Potions into connected vertical/branching trigger cascades (bottom -> upper)."""
    cat = get_catalog()
    tbl = get_placement_table()
    if len(potions) < 2:
        return [], list(potions), 0

    free_mask = bag_mask & ~kept_mask
    pots = [strip_for_entry(p, keep_placement=False) for p in potions]
    pots.sort(key=lambda e: (-cat.spec_of(e["id"]).recipient_weight, rng.random() * max(0.05, noise)))

    best_placed: List[dict] = []
    best_mask = 0
    best_links = -1

    # Try up to 10 anchor starts (favoring horizontal 1x2 or upper-row anchors with open bag space below)
    top_cand_starts: List[Tuple[float, int, PlacementCand]] = []
    for ai in range(min(3, len(pots))):
        asp = cat.spec_of(pots[ai]["id"])
        for cd in tbl.get(asp.idx):
            if (cd.occ_mask & bag_mask) != cd.occ_mask or (cd.occ_mask & kept_mask) != 0:
                continue
            nf = free_mask & ~cd.occ_mask
            below1 = (cd.occ_mask << COLS) & nf
            below2 = (below1 << COLS) & nf
            if below1 == 0:
                continue
            sc = float(below1.bit_count()) * 1.6 + float(below2.bit_count()) * 0.8 - 0.1 * cd.center_r + rng.uniform(-0.5, 0.5)
            top_cand_starts.append((sc, ai, cd))
    top_cand_starts.sort(key=lambda x: x[0], reverse=True)

    for _, a_idx, a_cd in top_cand_starts[:10]:
        avail = [p for i, p in enumerate(pots) if i != a_idx]
        cur_placed = [{**pots[a_idx], "at": [a_cd.r, a_cd.c], "r": a_cd.rot_deg}]
        cur_pot_occ = a_cd.occ_mask
        used_mask = kept_mask | a_cd.occ_mask
        links = 0

        while avail:
            nxt_best = None
            nxt_idx = -1
            nf_base = bag_mask & ~used_mask
            for pi, pe in enumerate(avail):
                psp = cat.spec_of(pe["id"])
                best_cd_p = None
                for cd in tbl.get(psp.idx):
                    if (cd.occ_mask & bag_mask) != cd.occ_mask or (cd.occ_mask & used_mask) != 0:
                        continue
                    hits = (cd.aff_masks[0] & cur_pot_occ).bit_count()
                    if hits == 0:
                        continue
                    nf = nf_base & ~cd.occ_mask
                    below = (cd.occ_mask << COLS) & nf
                    sc = float(hits) * 4.5 + 0.9 * float(below.bit_count()) + rng.uniform(-noise * 0.4, noise * 0.4)
                    if best_cd_p is None or sc > best_cd_p[0]:
                        best_cd_p = (sc, cd)
                if best_cd_p is not None:
                    if nxt_best is None or best_cd_p[0] > nxt_best[0]:
                        nxt_best = best_cd_p
                        nxt_idx = pi
            if nxt_best is None:
                break
            chosen_cd = nxt_best[1]
            chosen_e = avail.pop(nxt_idx)
            cur_placed.append({**chosen_e, "at": [chosen_cd.r, chosen_cd.c], "r": chosen_cd.rot_deg})
            cur_pot_occ |= chosen_cd.occ_mask
            used_mask |= chosen_cd.occ_mask
            links += 1

        if (links, len(cur_placed)) > (best_links, len(best_placed)):
            best_links = links
            best_placed = cur_placed
            best_mask = used_mask & ~kept_mask
            if links == len(pots) - 1:
                break

    if best_links < 1:
        return [], list(potions), 0

    placed_cnt: Dict[str, int] = {}
    for pe in best_placed:
        placed_cnt[pe["id"]] = placed_cnt.get(pe["id"], 0) + 1
    leftover: List[dict] = []
    for e in potions:
        k = e["id"]
        if placed_cnt.get(k, 0) > 0:
            placed_cnt[k] -= 1
        else:
            leftover.append(strip_for_entry(e, keep_placement=False))
    return best_placed, leftover, best_mask


def pack_charge_cluster_onto_board(
    bag_mask: int,
    kept_mask: int,
    charge_entries: Sequence[dict],
    anchor_bag_masks: Sequence[Tuple[int, ItemSpec]],
    rng: random.Random,
    *,
    noise: float = 0.2,
) -> Tuple[List[dict], List[dict], int]:
    """Co-locate Charge Splitters + Coil/Resistor consumers + Battery/Sources into a dense collider block."""
    cat = get_catalog()
    tbl = get_placement_table()
    if not charge_entries:
        return [], [], 0

    relays = [strip_for_entry(e, keep_placement=False) for e in charge_entries if cat.spec_of(e["id"]).is_charge_relay]
    consumers = [
        strip_for_entry(e, keep_placement=False)
        for e in charge_entries
        if cat.spec_of(e["id"]).reacts_to_charge
        and not cat.spec_of(e["id"]).is_charge_relay
        and not cat.spec_of(e["id"]).is_charge_source
        and not cat.spec_of(e["id"]).has_cooldown
    ]
    sources = [strip_for_entry(e, keep_placement=False) for e in charge_entries if cat.spec_of(e["id"]).is_charge_source]
    extra_react = [
        strip_for_entry(e, keep_placement=False)
        for e in charge_entries
        if e not in relays and e not in consumers and e not in sources
    ]
    if not (relays or consumers):
        return [], list(charge_entries), 0

    free_mask = bag_mask & ~kept_mask
    eb_mask = 0
    for bm, bsp in anchor_bag_masks:
        if bsp.is_engineer_box:
            eb_mask |= bm

    # Pick densest 3x6 anchor patch inside free_mask, strongly preferring Engineer Box & non-Fanny corners
    fanny_mask = 0
    for bm, bsp in anchor_bag_masks:
        if bsp.bag_speed_bonus > 0:
            fanny_mask |= bm
    best_patch = 0
    best_pscore = -1e9
    for r0 in range(ROWS - 1):
        for c0 in range(COLS - 3):
            pm = 0
            for rr in range(r0, min(ROWS, r0 + 3)):
                for cc in range(c0, min(COLS, c0 + 6)):
                    pm |= 1 << (rr * COLS + cc)
            in_free = (pm & free_mask).bit_count()
            if in_free < min(len(charge_entries), 4):
                continue
            sc = (
                1.0 * float(in_free)
                + 2.8 * float((pm & eb_mask & free_mask).bit_count())
                - 0.6 * float((pm & fanny_mask & free_mask).bit_count())  # preserve Fanny Packs for weapon carries!
                + rng.uniform(-0.6, 0.6)
            )
            if sc > best_pscore:
                best_pscore = sc
                best_patch = pm
    if best_patch == 0:
        best_patch = free_mask

    used_mask = kept_mask
    placed: List[dict] = []
    leftover: List[dict] = []

    relay_masks: List[int] = []
    relay_stars: List[int] = []
    consumer_masks: List[int] = []
    eb_emit_budget = max(2, (eb_mask & free_mask).bit_count() // 2 + 1) if eb_mask else 0

    # Reserve at least 1-2 open Engineer Box slots for Batteries alongside Splitters when possible
    max_relays_in_eb = max(1, (eb_mask & free_mask).bit_count() - min(len(sources), 2)) if eb_mask else 0
    relays_in_eb = 0

    # 1. Place Charge Splitters (relays) tight together inside anchor patch so their 12-star cones stack!
    for entry in relays:
        sp = cat.spec_of(entry["id"])
        best_sc = -1e9
        best_cd: Optional[PlacementCand] = None
        for cd in tbl.get(sp.idx):
            if (cd.occ_mask & bag_mask) != cd.occ_mask or (cd.occ_mask & used_mask) != 0:
                continue
            in_eb = (cd.occ_mask & eb_mask) != 0
            # Keep star field overlapping anchor_patch & open cells where Coils will sit
            stars_free = (cd.aff_masks[3] & best_patch & ~used_mask & ~cd.occ_mask).bit_count()
            hits_placed_relays = sum(1 for rm in relay_masks if (cd.aff_masks[3] & rm) != 0)
            adj_relay = sum(1 for rm in relay_masks if (_adj4_mask(cd.occ_mask) & rm) != 0)
            sc = (
                1.4 * float(stars_free)
                + 2.8 * float(hits_placed_relays)
                + 2.2 * float(adj_relay)
                + (3.5 if (best_patch & cd.occ_mask) else 0.0)
                + (4.5 if (in_eb and relays_in_eb < max_relays_in_eb) else (0.5 if in_eb else 0.0))
                - (1.2 if (cd.occ_mask & fanny_mask) else 0.0)
                + rng.uniform(-noise, noise)
            )
            if sc > best_sc:
                best_sc = sc
                best_cd = cd
        if best_cd is None:
            leftover.append(entry)
        else:
            placed.append({**entry, "at": [best_cd.r, best_cd.c], "r": best_cd.rot_deg})
            used_mask |= best_cd.occ_mask
            relay_masks.append(best_cd.occ_mask)
            relay_stars.append(best_cd.aff_masks[3])
            if (best_cd.occ_mask & eb_mask) != 0:
                relays_in_eb += 1

    # 2. Place Coil / Resistor consumers inside maximal overlap of Charge Splitter stars + inline rows!
    for entry in consumers + extra_react:
        sp = cat.spec_of(entry["id"])
        best_sc = -1e9
        best_cd = None
        for cd in tbl.get(sp.idx):
            if (cd.occ_mask & bag_mask) != cd.occ_mask or (cd.occ_mask & used_mask) != 0:
                continue
            relay_hits = sum(1 for rs in relay_stars if (rs & cd.occ_mask) != 0)
            adj_cons = sum(1 for cm in consumer_masks if (_adj4_mask(cd.occ_mask) & cm) != 0)
            same_row_cons = 0
            for cm in consumer_masks:
                pos = (cm & -cm).bit_length() - 1
                cr = pos // COLS
                if cr == cd.r:
                    same_row_cons += 1
            in_eb = (cd.occ_mask & eb_mask) != 0
            sc = (
                4.2 * float(relay_hits)
                + 1.6 * float(adj_cons)
                + 1.2 * float(same_row_cons)
                + (2.5 if (best_patch & cd.occ_mask) else 0.0)
                - (2.5 if (in_eb and len(sources) > 0 and (eb_mask & ~used_mask).bit_count() <= 2) else 0.0)
                - (1.0 if (cd.occ_mask & fanny_mask) else 0.0)
                + rng.uniform(-noise, noise)
            )
            if sc > best_sc:
                best_sc = sc
                best_cd = cd
        if best_cd is None:
            leftover.append(entry)
        else:
            placed.append({**entry, "at": [best_cd.r, best_cd.c], "r": best_cd.rot_deg})
            used_mask |= best_cd.occ_mask
            consumer_masks.append(best_cd.occ_mask)

    # 3. Place Battery / Charge Sources aiming beams straight through placed Splitters + Consumers (+ Engineer Box!)
    all_target_relays = list(relay_masks)
    all_target_cons = list(consumer_masks)
    source_masks: List[int] = []
    for entry in sources:
        sp = cat.spec_of(entry["id"])
        best_sc = -1e9
        best_cd = None
        for cd in tbl.get(sp.idx):
            if (cd.occ_mask & bag_mask) != cd.occ_mask or (cd.occ_mask & used_mask) != 0:
                continue
            r_hits = sum(1 for rm in all_target_relays if (cd.aff_masks[3] & rm) != 0)
            c_hits = sum(1 for cm in all_target_cons if (cd.aff_masks[3] & cm) != 0)
            s_hits = sum(1 for sm in source_masks if (cd.aff_masks[3] & sm) != 0)
            in_eb = (cd.occ_mask & eb_mask) != 0
            stars_free = (cd.aff_masks[3] & free_mask & ~used_mask).bit_count()
            sc = (
                5.5 * float(r_hits)
                + 4.5 * float(c_hits)
                + (4.5 if in_eb else 0.0)
                + 0.4 * float(stars_free)
                - (2.5 if (r_hits == 0 and c_hits == 0) else 0.0)
                - 1.2 * float(s_hits)
                - (1.0 if (cd.occ_mask & fanny_mask) else 0.0)
                + rng.uniform(-noise, noise)
            )
            if sc > best_sc:
                best_sc = sc
                best_cd = cd
        if best_cd is None:
            leftover.append(entry)
        else:
            placed.append({**entry, "at": [best_cd.r, best_cd.c], "r": best_cd.rot_deg})
            used_mask |= best_cd.occ_mask
            source_masks.append(best_cd.occ_mask)

    return placed, leftover, (used_mask & ~kept_mask)


def pack_remaining_items(
    placed_bags: Sequence[dict],
    bag_mask: int,
    placed_items: Sequence[dict],
    item_mask: int,
    to_place: Sequence[dict],
    rng: random.Random,
    *,
    anchor_bag_masks: Optional[Sequence[Tuple[int, ItemSpec]]] = None,
    noise: float = 0.25,
    build_card_chain: bool = True,
    build_charge_cluster: bool = True,
    build_potion_chain: bool = False,
) -> Tuple[List[dict], List[dict], int]:
    """Mechanism-aware greedy packer preserving Card chains, Charge circuits, and priority stars."""
    cat = get_catalog()
    tbl = get_placement_table()

    if anchor_bag_masks is None:
        anchor_bag_masks = []
        for b in placed_bags:
            bsp = cat.spec_of(b["id"])
            bm = item_occ_mask(bsp, int(b["at"][0]), int(b["at"][1]), int(b.get("r", 0) or 0))
            anchor_bag_masks.append((bm, bsp))

    # Maintain placed items metadata: (entry, spec, occ_mask, aff_masks, crafted)
    cur_placed: List[Tuple[dict, ItemSpec, int, Tuple[int, int, int, int], bool]] = []
    cur_item_mask = item_mask
    has_deck_already = False
    has_charge_circuit_already = False
    for e in placed_items:
        sp = cat.spec_of(e["id"])
        r0, c0 = int(e["at"][0]), int(e["at"][1])
        rot = int(e.get("r", 0) or 0)
        om = item_occ_mask(sp, r0, c0, rot)
        am = item_aff_masks(sp, r0, c0, rot)
        cr = bool(e.get("crafted", False) or bool(e.get("effects")))
        cur_placed.append((e, sp, om, am, cr))
        if sp.is_deck:
            has_deck_already = True
        if sp.is_charge_relay or (sp.reacts_to_charge and not sp.has_cooldown):
            has_charge_circuit_already = True

    pending_raw = list(to_place)
    # Co-place unbroken Deck -> Card -> Card chain when Deck + Cards are both pending
    if build_card_chain and not has_deck_already:
        p_decks = [e for e in pending_raw if cat.spec_of(e["id"]).is_deck]
        p_cards = [e for e in pending_raw if cat.spec_of(e["id"]).is_card]
        if p_decks and p_cards:
            chain_placed, leftover_cards, chain_mask = pack_card_chain_onto_board(
                bag_mask, cur_item_mask, p_decks, p_cards, rng, noise=min(0.4, max(0.1, noise))
            )
            if len(chain_placed) >= 2:
                for ce in chain_placed:
                    sp = cat.spec_of(ce["id"])
                    r0, c0 = int(ce["at"][0]), int(ce["at"][1])
                    rot = int(ce.get("r", 0) or 0)
                    om = item_occ_mask(sp, r0, c0, rot)
                    am = item_aff_masks(sp, r0, c0, rot)
                    cr = bool(ce.get("crafted", False) or bool(ce.get("effects")))
                    cur_placed.append((ce, sp, om, am, cr))
                    cur_item_mask |= om
                others = [e for e in pending_raw if not (cat.spec_of(e["id"]).is_deck or cat.spec_of(e["id"]).is_card)]
                pending_raw = others + leftover_cards

    # Pre-place large >=3-cell carry weapons FIRST when Charge circuit is also pending so 1x1 Charge atoms never Swiss-cheese Fanny Pack runways!
    is_chg = lambda sp: bool(
        sp.is_charge_source or sp.is_charge_relay or (sp.reacts_to_charge and not sp.has_cooldown)
    )
    p_chg = [e for e in pending_raw if is_chg(cat.spec_of(e["id"]))] if build_charge_cluster and not has_charge_circuit_already else []
    has_rc = any(
        cat.spec_of(e["id"]).is_charge_relay or (cat.spec_of(e["id"]).reacts_to_charge and not cat.spec_of(e["id"]).has_cooldown)
        for e in p_chg
    )
    if has_rc and len(p_chg) >= 2:
        big_carries = [
            e for e in pending_raw
            if not is_chg(cat.spec_of(e["id"]))
            and len(cat.spec_of(e["id"]).occ_cells[0]) >= 3
            and (cat.spec_of(e["id"]).dps > 0 or cat.spec_of(e["id"]).recipient_weight >= 1.7)
        ]
        if big_carries:
            big_carries.sort(key=lambda e: (-len(cat.spec_of(e["id"]).occ_cells[0]), -cat.spec_of(e["id"]).recipient_weight))
            new_big_placed, _, new_big_mask = pack_remaining_items(
                placed_bags, bag_mask, [e[0] for e in cur_placed], cur_item_mask, big_carries,
                rng, anchor_bag_masks=anchor_bag_masks, noise=noise,
                build_card_chain=False, build_charge_cluster=False,
            )
            # Only lock those placed big carries that actually fitted onto the board
            if len(new_big_placed) > len(cur_placed):
                placed_big_ids = {id(x) for x in [e[0] for e in cur_placed]}
                actually_added = new_big_placed[len(cur_placed):]
                for ce in actually_added:
                    sp = cat.spec_of(ce["id"])
                    r0, c0 = int(ce["at"][0]), int(ce["at"][1])
                    rot = int(ce.get("r", 0) or 0)
                    om = item_occ_mask(sp, r0, c0, rot)
                    am = item_aff_masks(sp, r0, c0, rot)
                    cr = bool(ce.get("crafted", False) or bool(ce.get("effects")))
                    cur_placed.append((ce, sp, om, am, cr))
                    cur_item_mask |= om
                # Remove added big_carries from pending_raw by multiset count
                rm_cnt: Dict[str, int] = {}
                for ce in actually_added:
                    rm_cnt[ce["id"]] = rm_cnt.get(ce["id"], 0) + 1
                new_pending = []
                for e in pending_raw:
                    if rm_cnt.get(e["id"], 0) > 0:
                        rm_cnt[e["id"]] -= 1
                    else:
                        new_pending.append(e)
                pending_raw = new_pending
                p_chg = [e for e in pending_raw if is_chg(cat.spec_of(e["id"]))]

    # Co-place Charge collider (Splitters -> Coil/Resistor consumers -> Battery/Sources aiming beams!)
    if build_charge_cluster and not has_charge_circuit_already:
        if has_rc and len(p_chg) >= 2:
            chg_placed, leftover_chg, _ = pack_charge_cluster_onto_board(
                bag_mask, cur_item_mask, p_chg, anchor_bag_masks, rng, noise=min(0.35, max(0.08, noise))
            )
            if chg_placed:
                for ce in chg_placed:
                    sp = cat.spec_of(ce["id"])
                    r0, c0 = int(ce["at"][0]), int(ce["at"][1])
                    rot = int(ce.get("r", 0) or 0)
                    om = item_occ_mask(sp, r0, c0, rot)
                    am = item_aff_masks(sp, r0, c0, rot)
                    cr = bool(ce.get("crafted", False) or bool(ce.get("effects")))
                    cur_placed.append((ce, sp, om, am, cr))
                    cur_item_mask |= om
                others = [e for e in pending_raw if not is_chg(cat.spec_of(e["id"]))]
                pending_raw = others + leftover_chg

    # Co-place vertical Potion cascades when >=3 potions are present without pre-existing potion placements
    if build_potion_chain:
        p_pots = [e for e in pending_raw if cat.spec_of(e["id"]).is_potion]
        has_placed_pot = any(p_sp.is_potion for _, p_sp, _, _, _ in cur_placed)
        if len(p_pots) >= 3 and not has_placed_pot:
            pot_placed, leftover_pots, _ = pack_potion_chain_onto_board(
                bag_mask, cur_item_mask, p_pots, rng, noise=min(0.35, max(0.08, noise))
            )
            if len(pot_placed) >= 2:
                for ce in pot_placed:
                    sp = cat.spec_of(ce["id"])
                    r0, c0 = int(ce["at"][0]), int(ce["at"][1])
                    rot = int(ce.get("r", 0) or 0)
                    om = item_occ_mask(sp, r0, c0, rot)
                    am = item_aff_masks(sp, r0, c0, rot)
                    cr = bool(ce.get("crafted", False) or bool(ce.get("effects")))
                    cur_placed.append((ce, sp, om, am, cr))
                    cur_item_mask |= om
                others = [e for e in pending_raw if not cat.spec_of(e["id"]).is_potion]
                pending_raw = others + leftover_pots

    has_bag_of_stones = any(cat.spec_of(e[0]["id"]).is_bag_of_stones for e in cur_placed) or any(
        cat.spec_of(e["id"]).is_bag_of_stones for e in pending_raw
    )
    has_pending_emitters = any(
        cat.spec_of(e["id"]).is_charge_source or cat.spec_of(e["id"]).is_charge_relay for e in pending_raw
    )
    # Track waiting high-value items & potions so small fillers/potions don't miss vertical triggers
    waiting_high_cnt = sum(1 for e in pending_raw if cat.spec_of(e["id"]).recipient_weight >= 1.35)
    waiting_stones = sum(1 for e in pending_raw if cat.spec_of(e["id"]).is_stone_tag)
    waiting_potions = sum(1 for e in pending_raw if cat.spec_of(e["id"]).is_potion)

    pending = sorted(
        pending_raw,
        key=lambda e: (
            *item_placement_priority(cat.spec_of(e["id"]), has_bag_of_stones=has_bag_of_stones),
            rng.random() * 0.4,
        ),
    )

    wall_or_blocked = (~bag_mask) & 0x7FFFFFFFFFFFFFFF
    storage: List[dict] = []

    # Track live active Card chain tail & powered charge emitters mask incrementally
    powered_lightning_mask = 0
    for _, p_sp, _, p_am, _ in cur_placed:
        if p_sp.is_charge_source:
            powered_lightning_mask |= p_am[3]
    # Propagate 1 step through placed Charge Splitters
    for _, p_sp, p_om, p_am, _ in cur_placed:
        if p_sp.is_charge_relay and (p_om & powered_lightning_mask) != 0:
            powered_lightning_mask |= p_am[3]

    deck_present = any(p_sp.is_deck for _, p_sp, _, _, _ in cur_placed)
    # Generic empty-star protection & first-star saturation across ALL affects_empty / only_first_star items
    empty_protected_masks: List[Tuple[int, float]] = []
    for _, p_sp, _, p_am, _ in cur_placed:
        n_es = sum(len(p_sp.aff_cells[0][ci]) for ci in STAR_COLORS if p_sp.affects_empty[ci])
        if n_es > 0:
            ew = min(2.4, 7.0 / max(3.0, float(n_es)))
            for ci in STAR_COLORS:
                if p_sp.affects_empty[ci] and p_am[ci]:
                    empty_protected_masks.append((p_am[ci] & bag_mask, ew))

    first_star_filled: Set[Tuple[int, int]] = set()
    for p_idx, (_, p_sp, _, p_am, _) in enumerate(cur_placed):
        if p_sp.only_first_star:
            for ci in STAR_COLORS:
                pm = p_am[ci]
                if not pm:
                    continue
                for q_idx, (_, q_sp, q_om, _, q_cr) in enumerate(cur_placed):
                    if p_idx != q_idx and (pm & q_om) != 0 and cat.star_compatible(p_sp.idx, q_sp.idx, ci, q_cr):
                        first_star_filled.add((p_idx, ci))
                        break

    for entry in pending:
        sp = cat.spec_of(entry["id"])
        if sp.recipient_weight >= 1.35 and waiting_high_cnt > 0:
            waiting_high_cnt -= 1
        if sp.is_stone_tag and waiting_stones > 0:
            waiting_stones -= 1
        if sp.is_potion and waiting_potions > 0:
            waiting_potions -= 1

        crafted = bool(entry.get("crafted", False) or bool(entry.get("effects")))
        valid: List[Tuple[float, PlacementCand]] = []
        edge_mask = cur_item_mask | wall_or_blocked
        free_bag = bag_mask & ~cur_item_mask

        # Pre-check current star tail of any active placed Card/Deck chain if this item is a Card
        card_tail_masks = 0
        if sp.is_card and deck_present:
            occ_set_masks = cur_item_mask
            for _, p_sp, _, p_am, _ in cur_placed:
                if (p_sp.is_deck or p_sp.is_card) and (p_am[0] & occ_set_masks) == 0:
                    card_tail_masks |= p_am[0]

        n_empty_stars_sp = sum(len(sp.aff_cells[0][ci]) for ci in STAR_COLORS if sp.affects_empty[ci])
        sp_empty_w = min(2.4, 7.0 / max(3.0, float(n_empty_stars_sp))) if n_empty_stars_sp > 0 else 0.0

        for cand in tbl.get(sp.idx):
            if (cand.occ_mask & cur_item_mask) != 0:
                continue
            if (cand.occ_mask & bag_mask) != cand.occ_mask:
                continue

            sc = 0.0
            # 1. Bag overlaps (Fanny straddles + Engineer Box charge emitters!)
            for bmask, bsp in anchor_bag_masks:
                if (bmask & cand.occ_mask) != 0 and cat.bag_compatible(bsp.idx, sp.idx):
                    sc += 1.6 + bsp.bag_speed_bonus * 12.0 * (1.0 + sp.feat[2])
                    if bsp.is_engineer_box and (sp.is_charge_source or sp.is_charge_relay):
                        sc += 5.5
                elif bsp.is_engineer_box and (bmask & cand.occ_mask) != 0 and has_pending_emitters:
                    if not (sp.is_charge_source or sp.is_charge_relay):
                        sc -= 1.8

            # 2. Outgoing star hits (weighted by recipient value, trigger flow, combat-start, duration!)
            compat_out_hits = 0
            for ci in STAR_COLORS:
                cm = cand.aff_masks[ci]
                if not cm:
                    continue
                if sp.affects_empty[ci]:
                    sc += sp_empty_w * float((cm & free_bag).bit_count())
                hits_this_color = 0
                for _, p_sp, p_om, p_am, p_cr in cur_placed:
                    ov = (cm & p_om).bit_count()
                    if ov and cat.star_compatible(sp.idx, p_sp.idx, ci, p_cr):
                        if sp.is_card:
                            # Detached cards don't earn fake star points!
                            continue
                        if ci != 3 and p_sp.is_charge_relay:
                            w_hit = 0.25  # don't waste Cubes/Djinn/Gloves/Potions on Charge Splitter
                        else:
                            w_hit = 1.1 + 1.25 * p_sp.recipient_weight
                            if p_sp.dps > 0 and (sp.requires_star_target or sp.is_amp_source or sp.is_potion or sp.only_first_star or any(sp.affects_empty)):
                                w_hit += 2.2
                            if sp.is_potion and p_sp.is_potion and ci == 0:
                                w_hit += 5.5
                            if ci == 3:
                                if p_sp.is_charge_relay or p_sp.reacts_to_charge:
                                    w_hit += 2.2
                                if sp.is_charge_relay and (cand.occ_mask & powered_lightning_mask) == 0:
                                    w_hit *= 0.25  # unpowered relay can't emit yet!
                            if sp.is_bag_of_stones and p_sp.is_stone_tag:
                                w_hit += 3.0
                            if (sp.is_amp_source or sp.is_speed_source) and p_sp.recipient_weight >= 1.5:
                                w_hit += 1.5
                            # Universal trigger-flow & bidirectional feedback cycle bonus (e.g. Goobert/Twine/Dragon/Trigger hubs)
                            if sp.expected_act_rate > 0 and p_sp.expected_act_rate > 0:
                                w_hit += 0.65 * math.log1p(min(sp.expected_act_rate, p_sp.expected_act_rate))
                            mutual_back = any(
                                (p_am[pci] & cand.occ_mask) != 0 and cat.star_compatible(p_sp.idx, sp.idx, pci, crafted)
                                for pci in STAR_COLORS
                            )
                            if mutual_back:
                                w_hit += 2.2 + 0.55 * math.log1p(sp.expected_act_rate) * math.log1p(p_sp.expected_act_rate)
                            # Combat-start-only hubs repel shop-econ fillers and welcome active battle carries
                            if sp.has_combat_start_only:
                                if p_sp.is_shop_econ_only:
                                    w_hit -= 2.8
                                elif p_sp.expected_act_rate > 0 or p_sp.dps > 0:
                                    w_hit += 1.2
                            if sp.grants_duration_or_invuln and (p_sp.dps > 0 or p_sp.grants_duration_or_invuln or p_sp.recipient_weight >= 1.2):
                                w_hit += 1.4
                        if sp.only_first_star and hits_this_color >= 1:
                            w_hit *= 0.15
                        hits_this_color += 1
                        compat_out_hits += 1
                        sc += w_hit + 0.25 * ov

            if empty_protected_masks:
                for em_mask, em_w in empty_protected_masks:
                    blocked_empty = (cand.occ_mask & em_mask).bit_count()
                    if blocked_empty:
                        sc -= (1.1 + em_w) * float(blocked_empty)

            # 3. Incoming star hits + scarce star reservation penalty!
            for p_idx, (_, p_sp, p_om, p_am, _) in enumerate(cur_placed):
                p_is_unpowered_relay = p_sp.is_charge_relay and ((p_om & powered_lightning_mask) == 0)
                for ci in STAR_COLORS:
                    pm = p_am[ci]
                    if not pm:
                        continue
                    ov = (pm & cand.occ_mask).bit_count()
                    if ov == 0:
                        continue
                    if cat.star_compatible(p_sp.idx, sp.idx, ci, crafted):
                        if p_sp.is_card:
                            if card_tail_masks & cand.occ_mask:
                                sc += 5.0
                            else:
                                sc -= 1.5
                        else:
                            w_in = 1.0 + 1.15 * sp.recipient_weight
                            if ci == 3:
                                if sp.is_charge_relay or sp.reacts_to_charge:
                                    w_in += 2.8 if not p_is_unpowered_relay else 0.8
                                elif sp.recipient_weight < 0.85 and has_pending_emitters:
                                    w_in -= 1.2
                            if p_sp.is_bag_of_stones and sp.is_stone_tag:
                                w_in += 3.5
                            if p_is_unpowered_relay and not (sp.is_charge_relay or sp.reacts_to_charge):
                                w_in *= 0.25
                            if p_sp.only_first_star and (p_idx, ci) in first_star_filled:
                                w_in *= 0.15
                            if p_sp.has_combat_start_only:
                                if sp.is_shop_econ_only:
                                    w_in -= 3.2
                                elif sp.expected_act_rate > 0 or sp.dps > 0:
                                    w_in += 1.2
                            if p_sp.expected_act_rate > 0 and sp.expected_act_rate > 0:
                                w_in += 0.55 * math.log1p(min(sp.expected_act_rate, p_sp.expected_act_rate))
                            if p_sp.grants_duration_or_invuln and (sp.dps > 0 or sp.recipient_weight >= 1.2):
                                w_in += 1.4
                            # Penalize low-value item consuming a scarce star when higher-priority carries await!
                            if (
                                sp.recipient_weight < 0.85
                                and p_sp.star_out_total <= 5
                                and (waiting_high_cnt > 0 or (p_sp.is_bag_of_stones and waiting_stones > 0))
                            ):
                                w_in -= 2.2
                            sc += w_in + 0.25 * ov
                    else:
                        # Incompatible occupant wastes open star of placed hub (proportional to hub scarcity!)
                        scarcity = min(3.5, 4.0 / max(1.0, float(p_sp.star_out_total)))
                        if p_sp.is_bag_of_stones or p_sp.requires_star_target or p_sp.is_charge_source or p_sp.is_charge_relay:
                            scarcity += 1.5
                        sc -= scarcity * float(ov)

            # 4. Dependent items / Relays / Card chain survival cues
            if sp.is_charge_relay:
                if (cand.occ_mask & powered_lightning_mask) != 0:
                    sc += 4.5
                else:
                    sc -= 2.0  # try to still leave room pointing at Battery sources if Battery placed later
            if sp.reacts_to_charge and not sp.has_cooldown:
                if (cand.occ_mask & powered_lightning_mask) != 0:
                    sc += 4.0
                else:
                    sc -= 1.5
            if sp.is_card:
                if (card_tail_masks & cand.occ_mask) != 0:
                    sc += 6.0
                elif not deck_present:
                    sc -= 3.0
                else:
                    sc -= 2.5
            if sp.requires_star_target and compat_out_hits == 0:
                in_bag_future = sum((am & free_bag).bit_count() for am in cand.aff_masks)
                if in_bag_future == 0:
                    sc -= 5.0  # would be permanently dead!

            # 5. Keep high-star-capacity items central so their stars point in-bounds
            n_stars = sum(len(sp.aff_cells[cand.rot_idx][ci]) for ci in STAR_COLORS)
            if n_stars > 0:
                in_bounds_stars = sum((am & bag_mask).bit_count() for am in cand.aff_masks)
                sc += 0.35 * float(in_bounds_stars)
                if sp.is_potion and in_bounds_stars == 0:
                    sc -= 4.5  # Prevent top-edge star-casting potions pointing off the board!
            if sp.is_potion and waiting_potions > 0:
                # Reward leaving open bag space immediately below a placed potion so follower potions can trigger it
                below_cells = (cand.occ_mask << COLS) & free_bag
                sc += 1.2 * float(below_cells.bit_count())

            # 6. Anti-fragmentation compactness
            adj = _adj4_mask(cand.occ_mask)
            sc += 0.14 * float((adj & edge_mask).bit_count())
            if cur_item_mask:
                dist = (cand.center_r - 3.0) ** 2 + (cand.center_c - 4.0) ** 2
                sc -= 0.03 * dist
            sc += rng.uniform(-noise, noise)
            valid.append((sc, cand))

        if not valid:
            storage.append(strip_for_entry(entry, keep_placement=False))
            continue

        valid.sort(key=lambda x: x[0], reverse=True)
        _, best = valid[0]
        # If placing a non-mandatory disconnected Card when NO Deck exists, storage may be better when cramped (keep valid if placed)
        placed_entry = {**entry, "at": [best.r, best.c], "r": best.rot_deg}
        new_p_idx = len(cur_placed)
        cur_placed.append((placed_entry, sp, best.occ_mask, best.aff_masks, crafted))
        cur_item_mask |= best.occ_mask
        if sp_empty_w > 0.0:
            for ci in STAR_COLORS:
                if sp.affects_empty[ci] and best.aff_masks[ci]:
                    empty_protected_masks.append((best.aff_masks[ci] & bag_mask, sp_empty_w))
        if sp.only_first_star:
            for ci in STAR_COLORS:
                pm = best.aff_masks[ci]
                if not pm:
                    continue
                for q_idx, (_, q_sp, q_om, _, q_cr) in enumerate(cur_placed[:-1]):
                    if (pm & q_om) != 0 and cat.star_compatible(sp.idx, q_sp.idx, ci, q_cr):
                        first_star_filled.add((new_p_idx, ci))
                        break
        for p_idx, (_, p_sp, _, p_am, _) in enumerate(cur_placed[:-1]):
            if p_sp.only_first_star:
                for ci in STAR_COLORS:
                    if (p_am[ci] & best.occ_mask) != 0 and cat.star_compatible(p_sp.idx, sp.idx, ci, crafted):
                        first_star_filled.add((p_idx, ci))
        if sp.is_charge_source:
            powered_lightning_mask |= best.aff_masks[3]
        elif sp.is_charge_relay and (best.occ_mask & powered_lightning_mask) != 0:
            powered_lightning_mask |= best.aff_masks[3]

    return [x[0] for x in cur_placed], storage, cur_item_mask


def build_layout_full_greedy(
    state: dict,
    rng: random.Random,
    *,
    noise: float = 0.5,
    bag_pool: Optional[Sequence[Tuple[List[dict], int]]] = None,
) -> Optional[dict]:
    """Construct a complete valid schema-2 layout from an inventory state."""
    bags, items = extract_inventory_parts(state)
    if bag_pool:
        pb, bag_mask = bag_pool[rng.randrange(len(bag_pool))]
        placed_bags = [dict(b) for b in pb]
    else:
        bag_res = pack_bags_contiguous(bags, rng)
        if bag_res is None:
            return None
        placed_bags, bag_mask = bag_res
    placed_items, storage, _ = pack_remaining_items(
        placed_bags, bag_mask, (), 0, items, rng, noise=noise
    )
    cat = get_catalog()
    if any(cat.spec_of(s["id"]).mandatory_static for s in storage):
        return None
    all_items = placed_bags + placed_items
    if not is_valid_layout_fast(all_items, storage, cat):
        return None
    return {
        **state,
        "items": all_items,
        "storage": storage,
    }
