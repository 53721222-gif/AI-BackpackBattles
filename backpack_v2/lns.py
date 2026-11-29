"""Counterfactual ΔV_i Hole-Punch Dual-Layer LNS + Topology-Deduplicated CRN Racing."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from backpack_ai.budget import schedule
from backpack_v2 import COLS, ROWS
from backpack_v2.board_ops import (
    FULL_BOARD_MASK,
    PlacementCand,
    assemble_for_sim,
    build_layout_full_greedy,
    extract_inventory_parts,
    get_placement_table,
    is_valid_layout_fast,
    item_aff_masks,
    item_occ_mask,
    pack_bags_contiguous,
    pack_bags_cpsat,
    pack_card_chain_onto_board,
    pack_potion_chain_onto_board,
    pack_remaining_items,
    prepack_bag_pool,
    strip_for_entry,
    topology_key,
)
from backpack_v2.gems import battle_key, check_gem_inventory, gem_neighbors
from backpack_v2.late_ops import anchor_repairs, card_order_neighbors
from backpack_v2.perturb import perturb_relocate_k, perturb_swap_two, perturb_toggle_storage
from backpack_v2.policy import CandidatePolicyNet, construct_layout_policy
from backpack_v2.semantics import CompiledBoard, ItemSpec, STAR_COLORS, SemanticCatalog, get_catalog
from backpack_v2.surrogate import PlacementValueNet, collate_compiled_boards
from native_sim.sim import get_simulator

_COL0_MASK = sum(1 << (r * COLS) for r in range(ROWS))
_COL8_MASK = sum(1 << (r * COLS + COLS - 1) for r in range(ROWS))


def _adj4(mask: int) -> int:
    """4-neighbor dilation of a 7x9 cell bitmask."""
    n = mask >> COLS
    s = (mask << COLS) & FULL_BOARD_MASK
    w = (mask & ~_COL0_MASK) >> 1
    e = (mask & ~_COL8_MASK) << 1
    return (n | s | w | e) & FULL_BOARD_MASK


def _is_4_connected(mask: int) -> bool:
    """True iff all set bits in a 7x9 bitmask form a single 4-connected component."""
    if mask == 0:
        return True
    seen = mask & -mask
    frontier = seen
    while frontier:
        nxt = _adj4(frontier) & mask & ~seen
        seen |= nxt
        frontier = nxt
    return seen == mask


def _split_board(
    board: dict,
    cat: SemanticCatalog,
) -> Tuple[List[dict], List[dict], List[dict], int, int]:
    """Split board into (placed_bags, placed_items, storage, bag_mask, item_mask)."""
    bags: List[dict] = []
    items: List[dict] = []
    bag_mask = 0
    item_mask = 0
    for e in board.get("items") or []:
        if e.get("storage") or "at" not in e:
            continue
        sp = cat.spec_of(e.get("id") or e.get("key") or "")
        clean = strip_for_entry(e, keep_placement=True)
        om = item_occ_mask(sp, int(clean["at"][0]), int(clean["at"][1]), int(clean.get("r", 0) or 0))
        if sp.is_bag:
            bags.append(clean)
            bag_mask |= om
        else:
            items.append(clean)
            item_mask |= om
    storage = [strip_for_entry(e, keep_placement=False) for e in (board.get("storage") or [])]
    return bags, items, storage, bag_mask, item_mask


def score_boards_heuristic(compiled: Sequence[CompiledBoard], cat: SemanticCatalog) -> np.ndarray:
    """Mechanism-exact semantic prior using live star values, charge DAGs, Card chains, and dead-item penalties."""
    out = np.zeros(len(compiled), dtype=np.float32)
    for bi, cb in enumerate(compiled):
        g = cb.global_feat
        weighted_stars = float(g[38]) * 40.0
        card_chain = float(g[39]) * 8.0
        dead_cards = float(g[40]) * 6.0
        dead_relays = float(g[41]) * 4.0
        dead_recvs = float(g[42]) * 4.0
        pw_chg = float(g[43]) * 12.0
        eb_emit = float(g[44]) * 4.0
        dead_deps = float(g[45]) * 4.0
        bos_cov = float(g[46])
        pot_links = float(g[47]) * 4.0
        eff_fanny = float(g[23])
        sto_mask = cb.in_storage
        sto_pen = float(cat.item_feats[cb.item_indices[sto_mask], 12].sum()) if sto_mask.any() else 0.0
        sps_ratio = float(g[19])
        stam_pen = max(0.0, sps_ratio - 1.35) * 1.4
        empty_alive = float(g[56]) * 10.0 if len(g) > 56 else 0.0
        empty_dest = float(g[57]) * 10.0 if len(g) > 57 else 0.0
        trig_flow = float(g[58]) * 12.0 if len(g) > 58 else 0.0
        cs_qual = float(g[59]) * 6.0 if len(g) > 59 else 0.0
        red_first = float(g[60]) * 6.0 if len(g) > 60 else 0.0
        dur_match = float(g[61]) * 6.0 if len(g) > 61 else 0.0

        val = (
            0.055 * weighted_stars
            + 0.35 * card_chain
            + 0.22 * pw_chg
            + 0.35 * eb_emit
            + 0.18 * pot_links
            + 0.40 * eff_fanny
            + 0.25 * empty_alive
            + 0.28 * trig_flow
            + 0.22 * cs_qual
            + 0.20 * dur_match
            - 0.50 * empty_dest
            - 0.45 * red_first
            - 0.65 * dead_cards
            - 0.90 * dead_relays
            - 0.70 * dead_recvs
            - 0.75 * dead_deps
            - 0.60 * max(0.0, 1.0 - bos_cov)
            - 0.35 * sto_pen
            - stam_pen
        )
        out[bi] = float(val)
    return out


@torch.no_grad()
def _blend_surr_heur(
    boards: Sequence[dict],
    surr_scores: np.ndarray,
    cat: SemanticCatalog,
    has_surrogate: bool,
) -> np.ndarray:
    """Blend neural surrogate scores with exact mechanism heuristics to prevent outlier exploitation."""
    if not has_surrogate or len(boards) <= 1:
        return surr_scores
    heur = score_boards_heuristic([cat.compile_board(b) for b in boards], cat)
    s_std = max(float(np.std(surr_scores)), 1e-3)
    h_std = max(float(np.std(heur)), 1e-3)
    return 0.84 * ((surr_scores - float(np.mean(surr_scores))) / s_std) + 0.16 * (
        (heur - float(np.mean(heur))) / h_std
    )


def score_boards_batch(
    state: dict,
    boards: Sequence[dict],
    cat: SemanticCatalog,
    surrogate: Optional[PlacementValueNet],
    device: Optional[torch.device],
    *,
    batch_size: int = 64,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Batch-compile and score unique boards via PlacementValueNet (or semantic fallback)."""
    if not boards:
        return np.zeros(0, dtype=np.float32), None
    compiled = [cat.compile_board(state, b) for b in boards]
    if surrogate is None or device is None:
        return score_boards_heuristic(compiled, cat), None

    surrogate.eval()
    scores_all: List[np.ndarray] = []
    acts_list: List[np.ndarray] = []
    for start in range(0, len(compiled), batch_size):
        chunk = compiled[start : start + batch_size]
        t_batch = collate_compiled_boards(chunk, cat, device=device)
        sc, _aux, n_act, _ = surrogate(t_batch)
        scores_all.append(sc.detach().float().cpu().numpy())
        acts_list.append(n_act.detach().float().cpu().numpy())

    scores = np.concatenate(scores_all, axis=0)
    # Only return per-node predicted acts padded to max N across chunks if single chunk
    n_act_out = acts_list[0] if len(acts_list) == 1 else None
    return scores, n_act_out


def compute_item_blame(
    board: dict,
    cat: SemanticCatalog,
    *,
    sim_acts: Optional[np.ndarray] = None,
    pred_acts: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute per-placed-nonbag-item counterfactual blame ΔV_i (higher = stronger candidate to punch/repair)."""
    ca = assemble_for_sim(board, cat)
    bags, items, storage, bag_mask, _ = _split_board(ca, cat)
    m = len(items)
    if m == 0:
        return np.zeros(0, dtype=np.float32)

    cb = cat.compile_board(ca, ca)
    n_bags = len(bags)
    bag_fanny = []
    for b in bags:
        bsp = cat.spec_of(b["id"])
        if bsp.bag_speed_bonus > 0:
            bm = item_occ_mask(bsp, int(b["at"][0]), int(b["at"][1]), int(b.get("r", 0) or 0))
            bag_fanny.append((bm, bsp.bag_speed_bonus))

    occ_list: List[int] = []
    aff_list: List[Tuple[int, int, int, int]] = []
    spec_list: List[ItemSpec] = []
    crafted_list: List[bool] = []
    for e in items:
        sp = cat.spec_of(e["id"])
        r0, c0 = int(e["at"][0]), int(e["at"][1])
        rot = int(e.get("r", 0) or 0)
        spec_list.append(sp)
        occ_list.append(item_occ_mask(sp, r0, c0, rot))
        aff_list.append(item_aff_masks(sp, r0, c0, rot))
        crafted_list.append(bool(e.get("crafted", False) or bool(e.get("effects"))))

    blame = np.zeros(m, dtype=np.float32)
    has_storage_value = any(not cat.spec_of(s["id"]).mandatory_static for s in storage)
    has_high_carry_uncovered = any(
        spec_list[j].recipient_weight >= 1.5 and (cb.node_struct is not None and n_bags + j < len(cb.node_struct) and cb.node_struct[n_bags + j, 8] < 0.25)
        for j in range(m)
    )

    for i in range(m):
        sp = spec_list[i]
        om = occ_list[i]
        am = aff_list[i]
        ns_idx = n_bags + i

        # 0. Exact structural failure cues (broken Card chain, unpowered Charge Splitter/Coil/Resistor, 0-target Gloves/Bag of Stones)
        if cb.node_struct is not None and ns_idx < len(cb.node_struct):
            st_row = cb.node_struct[ns_idx]
            if st_row[6] > 0.5:  # dead_item!
                blame[i] += 3.6
            if sp.is_charge_relay and st_row[2] < 0.5:  # unpowered Charge Splitter
                blame[i] += 4.2
            if sp.reacts_to_charge and not sp.has_cooldown and st_row[2] < 0.5:
                blame[i] += 3.2
            if sp.recipient_weight >= 1.5 and st_row[8] < 0.2:
                blame[i] += 1.6
            if len(st_row) > 11 and st_row[11] > 0.0:  # destroyed empty-star cells
                blame[i] += 1.6 * float(st_row[11])

        # 1. Open star potential left unmatched inside bag
        out_hits = 0
        in_hits = 0
        in_high_src = False
        blocking_empty_star = False
        in_combat_start_econ_clash = False
        for color_i in range(4):
            a_mask = am[color_i]
            if a_mask:
                in_bag_stars = (a_mask & bag_mask).bit_count()
                out_stars = len(sp.aff_cells[0][color_i])
                matched_i = 0
                for j in range(m):
                    if i == j:
                        continue
                    if (a_mask & occ_list[j]) != 0 and cat.star_compatible(sp.idx, spec_list[j].idx, color_i, crafted_list[j]):
                        matched_i += 1
                out_hits += matched_i
                if sp.affects_empty[color_i]:
                    blocked_i = 0
                    for j in range(m):
                        if i != j and (a_mask & occ_list[j]) != 0 and not cat.star_compatible(sp.idx, spec_list[j].idx, color_i, crafted_list[j]):
                            blocked_i += 1
                    if blocked_i > 0:
                        blame[i] += 1.4 * float(blocked_i)
                elif out_stars > matched_i:
                    blame[i] += 0.55 * float(out_stars - matched_i) + 0.15 * float(in_bag_stars)
            for j in range(m):
                if i == j:
                    continue
                pm_j = aff_list[j][color_i]
                if not pm_j or (pm_j & om) == 0:
                    continue
                if cat.star_compatible(spec_list[j].idx, sp.idx, color_i, crafted_list[i]):
                    in_hits += 1
                    if spec_list[j].star_out_total <= 5 or spec_list[j].is_amp_source or spec_list[j].is_charge_source:
                        in_high_src = True
                    if spec_list[j].has_combat_start_only and sp.is_shop_econ_only:
                        in_combat_start_econ_clash = True
                elif spec_list[j].affects_empty[color_i]:
                    blocking_empty_star = True

        # Low-value item squatting inside high-value / scarce hub stars while carries sit starved!
        if sp.recipient_weight < 0.85 and in_high_src and has_high_carry_uncovered:
            blame[i] += 2.2
        if blocking_empty_star:
            blame[i] += 2.6
        if in_combat_start_econ_clash:
            blame[i] += 2.4

        # 2. Item with cooldown/triggers sitting off Fanny Pack or receiving 0 stars
        fanny_hits = sum(1 for bm, _ in bag_fanny if (bm & om) != 0)
        if sp.has_cooldown and sp.cd > 0:
            if fanny_hits == 0 and len(bag_fanny) > 0:
                blame[i] += 0.8
            if in_hits == 0 and out_hits == 0:
                blame[i] += 0.5
        elif fanny_hits > 0 and sp.cd <= 0 and sp.dps <= 0 and sp.recipient_weight < 0.9:
            blame[i] += 1.4

        # 3. Direct native_sim zero-activation feedback
        if sim_acts is not None and ns_idx < len(sim_acts):
            act = float(sim_acts[ns_idx])
            n_stars_out = sum(len(s) for s in sp.aff_cells[0])
            if (sp.has_cooldown or n_stars_out > 0) and act < 0.15:
                blame[i] += 2.2
            elif act < 1.0 and pred_acts is not None and ns_idx < len(pred_acts):
                deficit = max(0.0, float(math.expm1(max(0.0, pred_acts[ns_idx]))) - act)
                blame[i] += min(1.5, 0.25 * deficit)

        if has_storage_value and out_hits == 0 and in_hits == 0 and len(sp.occ_cells[0]) <= 2:
            blame[i] += 0.5

    return np.maximum(blame, 0.05)


def _repack_partial(
    board: dict,
    bags: Sequence[dict],
    bag_mask: int,
    kept: Sequence[dict],
    kept_mask: int,
    evicted: Sequence[dict],
    rng: random.Random,
    cat: SemanticCatalog,
    *,
    noise: float = 0.25,
    build_card_chain: bool = True,
    build_potion_chain: bool = True,
) -> Optional[dict]:
    """Shared helper to re-pack evicted items onto kept board and validate."""
    new_items, new_storage, _ = pack_remaining_items(
        bags, bag_mask, kept, kept_mask, evicted, rng, noise=noise,
        build_card_chain=build_card_chain, build_potion_chain=build_potion_chain,
    )
    if any(cat.spec_of(s["id"]).mandatory_static for s in new_storage):
        return None
    all_items = list(bags) + new_items
    if not is_valid_layout_fast(all_items, new_storage, cat):
        return None
    return {**board, "items": all_items, "storage": new_storage}



def hole_punch_window_lns(
    board: dict,
    rng: random.Random,
    cat: SemanticCatalog,
    *,
    blame: Optional[np.ndarray] = None,
    noise: float = 0.35,
) -> Optional[dict]:
    """Layer-1 Hole-Punch LNS: clear a blame-centered 3x3 or 4x4 window + storage & re-pack."""
    bags, items, storage, bag_mask, _ = _split_board(board, cat)
    if not items:
        return None

    # Bias anchor item toward high counterfactual blame ΔV_i
    if blame is not None and len(blame) == len(items) and float(blame.sum()) > 0:
        anchor_idx = rng.choices(range(len(items)), weights=blame.tolist(), k=1)[0]
    else:
        anchor_idx = rng.randrange(len(items))

    ar, ac = int(items[anchor_idx]["at"][0]), int(items[anchor_idx]["at"][1])
    wh = rng.choice((3, 4))
    ww = rng.choice((3, 4))
    r0 = max(0, min(ROWS - wh, ar - rng.randrange(wh)))
    c0 = max(0, min(COLS - ww, ac - rng.randrange(ww)))
    win_mask = 0
    for rr in range(r0, r0 + wh):
        for cc in range(c0, c0 + ww):
            win_mask |= 1 << (rr * COLS + cc)

    kept: List[dict] = []
    evicted: List[dict] = list(storage)
    kept_mask = 0
    for idx_i, e in enumerate(items):
        sp = cat.spec_of(e["id"])
        om = item_occ_mask(sp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))
        if idx_i == anchor_idx or (om & win_mask) != 0:
            evicted.append(strip_for_entry(e, keep_placement=False))
        else:
            kept.append(e)
            kept_mask |= om

    # Fallback: if window captured almost nothing, drop 2 highest-blame / random items
    if len(evicted) - len(storage) <= 1 and len(items) >= 3:
        extra = min(2, len(kept))
        for _ in range(extra):
            pick = rng.randrange(len(kept))
            re_e = kept.pop(pick)
            evicted.append(strip_for_entry(re_e, keep_placement=False))
        kept_mask = 0
        for e in kept:
            sp = cat.spec_of(e["id"])
            kept_mask |= item_occ_mask(sp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))

    new_items, new_storage, _ = pack_remaining_items(bags, bag_mask, kept, kept_mask, evicted, rng, noise=noise)
    if any(cat.spec_of(s["id"]).mandatory_static for s in new_storage):
        return None
    all_items = bags + new_items
    if not is_valid_layout_fast(all_items, new_storage, cat):
        return None
    return {**board, "items": all_items, "storage": new_storage}



def dual_layer_bag_lns(
    board: dict,
    rng: random.Random,
    cat: SemanticCatalog,
    *,
    noise: float = 0.3,
) -> Optional[dict]:
    """Layer-2 Dual-Layer Bag+Item LNS: relocate/rotate 1-2 bags + re-pack all affected items."""
    bags, items, storage, _, _ = _split_board(board, cat)
    if len(bags) < 2:
        return None
    tbl = get_placement_table()

    # Bias toward moving perk bags (Fanny Pack / Potion Belt) or peripheral bags
    bag_weights = []
    for b in bags:
        sp = cat.spec_of(b["id"])
        w = 1.0 + (2.5 if sp.bag_speed_bonus > 0 or sp.bag_block_bonus > 0 else 0.0)
        if len(sp.occ_cells[0]) <= 3:
            w += 0.8
        bag_weights.append(w)

    n_move = 1 if (len(bags) <= 2 or rng.random() < 0.65) else 2
    move_indices: Set[int] = set()
    for _ in range(n_move * 4):
        if len(move_indices) >= n_move:
            break
        pick = rng.choices(range(len(bags)), weights=bag_weights, k=1)[0]
        move_indices.add(pick)

    fixed_bags = [b for i, b in enumerate(bags) if i not in move_indices]
    moving_bags = [strip_for_entry(bags[i], keep_placement=False) for i in move_indices]

    fixed_bag_mask = 0
    for b in fixed_bags:
        bsp = cat.spec_of(b["id"])
        fixed_bag_mask |= item_occ_mask(bsp, int(b["at"][0]), int(b["at"][1]), int(b.get("r", 0) or 0))

    # Must stay 4-connected if keeping remaining bags; if disconnected, fall back to fast full bag repack
    if fixed_bags and not _is_4_connected(fixed_bag_mask):
        res = pack_bags_contiguous(bags, rng, allow_cpsat=(len(bags) <= 12))
        if res is None:
            return None
        new_bags, new_bag_mask = res
        all_evicted = [strip_for_entry(e, keep_placement=False) for e in items] + list(storage)
        new_items, new_storage, _ = pack_remaining_items(new_bags, new_bag_mask, [], 0, all_evicted, rng, noise=noise)
        if any(cat.spec_of(s["id"]).mandatory_static for s in new_storage):
            return None
        all_items = new_bags + new_items
        if not is_valid_layout_fast(all_items, new_storage, cat):
            return None
        return {**board, "items": all_items, "storage": new_storage}

    # Place moving_bags sequentially onto cells touching fixed_bag_mask (bridge Fanny Packs!)
    cur_bags = list(fixed_bags)
    cur_bag_mask = fixed_bag_mask
    fanny_masks = [
        item_occ_mask(cat.spec_of(b["id"]), int(b["at"][0]), int(b["at"][1]), int(b.get("r", 0) or 0))
        for b in cur_bags
        if cat.spec_of(b["id"]).bag_speed_bonus > 0
    ]

    ok_bags = True
    for mb in moving_bags:
        bsp = cat.spec_of(mb["id"])
        adj_mask = _adj4(cur_bag_mask) if cur_bag_mask else FULL_BOARD_MASK
        cands: List[Tuple[float, PlacementCand]] = []
        for cd in tbl.get(bsp.idx):
            if (cd.occ_mask & cur_bag_mask) != 0:
                continue
            if cur_bag_mask and (cd.occ_mask & adj_mask) == 0:
                continue
            touch = (_adj4(cd.occ_mask) & cur_bag_mask).bit_count() if cur_bag_mask else 1
            sc = 0.4 * float(touch) - 0.08 * ((cd.center_r - 3.0) ** 2 + (cd.center_c - 4.0) ** 2)
            # Strong reward for creating a 2-cell or adjacent Fanny Pack bridge!
            if bsp.bag_speed_bonus > 0:
                for fm in fanny_masks:
                    if (_adj4(_adj4(cd.occ_mask)) & fm) != 0:
                        sc += 1.6
            sc += rng.uniform(0.0, 1.2)
            cands.append((sc, cd))
        if not cands:
            ok_bags = False
            break
        cands.sort(key=lambda x: -x[0])
        chosen = cands[rng.randrange(min(4, len(cands)))][1]
        cur_bags.append({
            **mb,
            "at": [chosen.r, chosen.c],
            "r": chosen.rot_deg,
        })
        cur_bag_mask |= chosen.occ_mask
        if bsp.bag_speed_bonus > 0:
            fanny_masks.append(chosen.occ_mask)

    if not ok_bags or not _is_4_connected(cur_bag_mask):
        res = pack_bags_contiguous(bags, rng, allow_cpsat=(len(bags) <= 12))
        if res is None:
            return None
        cur_bags, cur_bag_mask = res
        fixed_bag_mask = 0

    # Keep only items that fit 100% cleanly on fixed_bag_mask & cur_bag_mask & did NOT sit on moving bags
    kept: List[dict] = []
    evicted: List[dict] = list(storage)
    kept_mask = 0
    keep_region = fixed_bag_mask & cur_bag_mask
    for e in items:
        sp = cat.spec_of(e["id"])
        om = item_occ_mask(sp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))
        if keep_region and (om & keep_region) == om:
            kept.append(e)
            kept_mask |= om
        else:
            evicted.append(strip_for_entry(e, keep_placement=False))

    new_items, new_storage, _ = pack_remaining_items(cur_bags, cur_bag_mask, kept, kept_mask, evicted, rng, noise=noise)
    if any(cat.spec_of(s["id"]).mandatory_static for s in new_storage):
        # Retry from full item repack if fixed kept items blocked mandatory static item
        all_evicted = [strip_for_entry(e, keep_placement=False) for e in items] + list(storage)
        new_items, new_storage, _ = pack_remaining_items(cur_bags, cur_bag_mask, [], 0, all_evicted, rng, noise=noise)
        if any(cat.spec_of(s["id"]).mandatory_static for s in new_storage):
            return None

    all_items = cur_bags + new_items
    if not is_valid_layout_fast(all_items, new_storage, cat):
        return None
    return {**board, "items": all_items, "storage": new_storage}


def bag_seam_and_anchor_lns(
    board: dict,
    rng: random.Random,
    cat: SemanticCatalog,
    *,
    blame: Optional[np.ndarray] = None,
    noise: float = 0.25,
) -> Optional[dict]:
    """Joint Bag-Seam + Anchor Co-Optimization: relocate 1-3 perk/seam bags together with top blamed/carry anchors."""
    bags, items, storage, _, _ = _split_board(board, cat)
    if len(bags) < 2 or not items:
        return None
    tbl = get_placement_table()

    # Score bags by perk/seam mobility (speed/block bags + small bags adjacent to high-blame items)
    bag_weights: List[float] = []
    bag_masks_cur: List[int] = []
    for b in bags:
        bsp = cat.spec_of(b["id"])
        bm = item_occ_mask(bsp, int(b["at"][0]), int(b["at"][1]), int(b.get("r", 0) or 0))
        bag_masks_cur.append(bm)
        w = 1.0 + (3.2 if (bsp.bag_speed_bonus > 0 or bsp.bag_block_bonus > 0 or bsp.is_engineer_box) else 0.0)
        if len(bsp.occ_cells[0]) <= 3:
            w += 0.9
        if blame is not None and len(blame) == len(items):
            for idx_i, e in enumerate(items):
                iom = item_occ_mask(cat.spec_of(e["id"]), int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))
                if (bm & iom) != 0:
                    w += 0.35 * float(blame[idx_i])
        bag_weights.append(w)

    n_move = min(len(bags), rng.choice((1, 2, 3)) if len(bags) >= 3 else 1)
    move_indices: Set[int] = set()
    for _ in range(n_move * 5):
        if len(move_indices) >= n_move:
            break
        move_indices.add(rng.choices(range(len(bags)), weights=bag_weights, k=1)[0])

    fixed_bags = [b for i, b in enumerate(bags) if i not in move_indices]
    moving_bags = [strip_for_entry(bags[i], keep_placement=False) for i in move_indices]
    moving_bags.sort(key=lambda b: -len(cat.spec_of(b["id"]).occ_cells[0]))

    fixed_bag_mask = 0
    for b in fixed_bags:
        bsp = cat.spec_of(b["id"])
        fixed_bag_mask |= item_occ_mask(bsp, int(b["at"][0]), int(b["at"][1]), int(b.get("r", 0) or 0))

    if fixed_bags and not _is_4_connected(fixed_bag_mask):
        res = pack_bags_contiguous(bags, rng, allow_cpsat=(len(bags) <= 10))
        if res is None:
            return None
        cur_bags, cur_bag_mask = res
        fixed_bag_mask = 0
    else:
        cur_bags = list(fixed_bags)
        cur_bag_mask = fixed_bag_mask
        speed_masks = [
            item_occ_mask(cat.spec_of(b["id"]), int(b["at"][0]), int(b["at"][1]), int(b.get("r", 0) or 0))
            for b in cur_bags
            if cat.spec_of(b["id"]).bag_speed_bonus > 0
        ]
        ok_bags = True
        for mb in moving_bags:
            bsp = cat.spec_of(mb["id"])
            adj_mask = _adj4(cur_bag_mask) if cur_bag_mask else FULL_BOARD_MASK
            cands: List[Tuple[float, PlacementCand]] = []
            for cd in tbl.get(bsp.idx):
                if (cd.occ_mask & cur_bag_mask) != 0:
                    continue
                if cur_bag_mask and (cd.occ_mask & adj_mask) == 0:
                    continue
                touch = (_adj4(cd.occ_mask) & cur_bag_mask).bit_count() if cur_bag_mask else 1
                sc = 0.35 * float(touch) - 0.08 * ((cd.center_r - 3.0) ** 2 + (cd.center_c - 4.0) ** 2)
                if bsp.bag_speed_bonus > 0:
                    for sm in speed_masks:
                        if (_adj4(_adj4(cd.occ_mask)) & sm) != 0:
                            sc += 1.8
                sc += rng.uniform(0.0, 1.4)
                cands.append((sc, cd))
            if not cands:
                ok_bags = False
                break
            cands.sort(key=lambda x: -x[0])
            chosen = cands[rng.randrange(min(4, len(cands)))][1]
            cur_bags.append({**mb, "at": [chosen.r, chosen.c], "r": chosen.rot_deg})
            cur_bag_mask |= chosen.occ_mask
            if bsp.bag_speed_bonus > 0:
                speed_masks.append(chosen.occ_mask)
        if not ok_bags or not _is_4_connected(cur_bag_mask):
            res = pack_bags_contiguous(bags, rng, allow_cpsat=(len(bags) <= 10))
            if res is None:
                return None
            cur_bags, cur_bag_mask = res
            fixed_bag_mask = 0

    # Also evict 1-3 major anchors / high-blame items (plus their immediate star zones) so they co-pack cleanly on new seams
    anchor_scores: List[Tuple[float, int]] = []
    for i, e in enumerate(items):
        sp = cat.spec_of(e["id"])
        sc_a = 0.6 * float(len(sp.occ_cells[0])) + sp.recipient_weight + (1.4 if any(sp.affects_empty) else 0.0)
        if blame is not None and i < len(blame):
            sc_a += 1.3 * float(blame[i])
        anchor_scores.append((sc_a + rng.uniform(0.0, 0.8), i))
    anchor_scores.sort(reverse=True)
    co_evict_idx: Set[int] = {idx for _, idx in anchor_scores[: rng.choice((2, 3))]}

    kept: List[dict] = []
    evicted: List[dict] = [strip_for_entry(s, keep_placement=False) for s in storage]
    kept_mask = 0
    keep_region = fixed_bag_mask & cur_bag_mask
    for idx_i, e in enumerate(items):
        sp = cat.spec_of(e["id"])
        om = item_occ_mask(sp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))
        if idx_i not in co_evict_idx and keep_region and (om & keep_region) == om:
            kept.append(e)
            kept_mask |= om
        else:
            evicted.append(strip_for_entry(e, keep_placement=False))

    new_items, new_storage, _ = pack_remaining_items(cur_bags, cur_bag_mask, kept, kept_mask, evicted, rng, noise=noise)
    if any(cat.spec_of(s["id"]).mandatory_static for s in new_storage):
        all_evicted = [strip_for_entry(e, keep_placement=False) for e in items] + list(storage)
        new_items, new_storage, _ = pack_remaining_items(cur_bags, cur_bag_mask, [], 0, all_evicted, rng, noise=noise)
        if any(cat.spec_of(s["id"]).mandatory_static for s in new_storage):
            return None

    all_items = cur_bags + new_items
    if not is_valid_layout_fast(all_items, new_storage, cat):
        return None
    return {**board, "items": all_items, "storage": new_storage}



def hub_repack_lns(
    board: dict,
    rng: random.Random,
    cat: SemanticCatalog,
    *,
    blame: Optional[np.ndarray] = None,
    noise: float = 0.25,
) -> Optional[dict]:
    """Hub-Centric Cluster LNS: relocate a high-star hub item + pack its compatible targets directly into its stars."""
    bags, items, storage, bag_mask, _ = _split_board(board, cat)
    if len(items) < 2:
        return None
    tbl = get_placement_table()

    # Weight anchor selection toward multi-star hub items & weapons/bags-synergy, boosted by blame
    hub_weights: List[float] = []
    for i, e in enumerate(items):
        sp = cat.spec_of(e["id"])
        star_cap = sum(len(sp.aff_cells[0][ci]) for ci in STAR_COLORS)
        w = 0.2 + float(star_cap) * 1.5 + (1.5 if sp.dps > 0 else 0.0)
        if blame is not None and len(blame) == len(items):
            w *= (1.0 + 1.5 * float(blame[i]))
        hub_weights.append(w)

    hub_idx = rng.choices(range(len(items)), weights=hub_weights, k=1)[0]
    hub_entry = items[hub_idx]
    hub_sp = cat.spec_of(hub_entry["id"])

    # Pick a hub candidate placement inside bag_mask prioritizing in-bounds stars + perk/speed bag overlaps!
    speed_bag_masks = []
    for b in bags:
        bsp = cat.spec_of(b["id"])
        if bsp.bag_speed_bonus > 0:
            speed_bag_masks.append((item_occ_mask(bsp, int(b["at"][0]), int(b["at"][1]), int(b.get("r", 0) or 0)), bsp.bag_speed_bonus))

    legal_hub: List[Tuple[float, PlacementCand]] = []
    for cd in tbl.get(hub_sp.idx):
        if (cd.occ_mask & bag_mask) != cd.occ_mask:
            continue
        in_stars = sum(am.bit_count() for am in cd.aff_masks)
        dist = (cd.center_r - 3.0) ** 2 + (cd.center_c - 4.0) ** 2
        fanny_bonus = sum(bsb * 10.0 for bm, bsb in speed_bag_masks if (bm & cd.occ_mask) != 0)
        sc = float(in_stars) * 1.4 + fanny_bonus - 0.12 * dist + rng.uniform(-0.8, 0.8)
        legal_hub.append((sc, cd))
    if not legal_hub:
        return None
    legal_hub.sort(key=lambda x: x[0], reverse=True)
    hub_cand = legal_hub[rng.randrange(min(6, len(legal_hub)))][1]

    # Collect target items that can synergize with hub (prioritizing mutual bidirectional triggers & high rate!),
    # plus anything colliding with hub_cand.occ_mask or sitting directly inside hub_cand star zone
    hub_star_union = 0
    for am in hub_cand.aff_masks:
        hub_star_union |= am
    evict_zone = hub_cand.occ_mask | hub_star_union

    compat_indices: List[Tuple[float, int]] = []
    zone_indices: Set[int] = set()
    for i, e in enumerate(items):
        if i == hub_idx:
            continue
        esp = cat.spec_of(e["id"])
        eom = item_occ_mask(esp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))
        if (eom & evict_zone) != 0:
            zone_indices.add(i)
            continue
        crafted_e = bool(e.get("crafted", False) or bool(e.get("effects")))
        crafted_h = bool(hub_entry.get("crafted", False) or bool(hub_entry.get("effects")))
        out_ok = any(hub_sp.has_star_color[ci] and cat.star_compatible(hub_sp.idx, esp.idx, ci, crafted_e) for ci in STAR_COLORS)
        in_ok = any(esp.has_star_color[ci] and cat.star_compatible(esp.idx, hub_sp.idx, ci, crafted_h) for ci in STAR_COLORS)
        if out_ok or in_ok:
            syn_sc = (3.5 if (out_ok and in_ok) else 1.0) + 0.3 * esp.expected_act_rate + rng.uniform(0.0, 1.0)
            compat_indices.append((syn_sc, i))

    compat_indices.sort(key=lambda x: x[0], reverse=True)
    evict_set: Set[int] = {hub_idx} | zone_indices
    for _, ci in compat_indices:
        if len(evict_set) >= 13:
            break
        evict_set.add(ci)

    kept: List[dict] = []
    kept_mask = 0
    evicted: List[dict] = list(storage)
    for i, e in enumerate(items):
        if i in evict_set:
            if i != hub_idx:
                evicted.append(strip_for_entry(e, keep_placement=False))
        else:
            sp = cat.spec_of(e["id"])
            om = item_occ_mask(sp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))
            kept.append(e)
            kept_mask |= om

    # Lock hub at hub_cand first, then repack compatible targets + neighbors around it
    if (kept_mask & hub_cand.occ_mask) != 0:
        return None
    placed_hub = {**strip_for_entry(hub_entry, keep_placement=False), "at": [hub_cand.r, hub_cand.c], "r": hub_cand.rot_deg}
    kept_with_hub = kept + [placed_hub]
    kept_mask |= hub_cand.occ_mask

    new_items, new_storage, _ = pack_remaining_items(bags, bag_mask, kept_with_hub, kept_mask, evicted, rng, noise=noise)
    if any(cat.spec_of(s["id"]).mandatory_static for s in new_storage):
        return None
    all_items = bags + new_items
    if not is_valid_layout_fast(all_items, new_storage, cat):
        return None
    return {**board, "items": all_items, "storage": new_storage}



def rescue_storage_lns(
    board: dict,
    rng: random.Random,
    cat: SemanticCatalog,
    *,
    noise: float = 0.2,
) -> Optional[dict]:
    """Pull a stranded item out of storage by clearing its colliding patch + a couple neighbors."""
    bags, items, storage, bag_mask, _ = _split_board(board, cat)
    if not storage:
        return None
    tbl = get_placement_table()

    # Prioritize rescuing larger / multi-cell / starred items from storage
    stor_sorted = sorted(
        enumerate(storage),
        key=lambda kv: (-len(cat.spec_of(kv[1]["id"]).occ_cells[0]), -sum(cat.spec_of(kv[1]["id"]).has_star_color), rng.random()),
    )
    pick_s_idx, target_entry = stor_sorted[0]
    sp = cat.spec_of(target_entry["id"])
    legal_cands = [cd for cd in tbl.get(sp.idx) if (cd.occ_mask & bag_mask) == cd.occ_mask]
    if not legal_cands:
        return None
    cand = legal_cands[rng.randrange(len(legal_cands))]
    halo = _adj4(cand.occ_mask)
    orig_storage_area = sum(len(cat.spec_of(s["id"]).occ_cells[0]) for s in storage)

    kept: List[dict] = []
    evicted: List[dict] = [s for si, s in enumerate(storage) if si != pick_s_idx]
    kept_mask = 0
    extra_evict_budget = 4
    for e in items:
        esp = cat.spec_of(e["id"])
        om = item_occ_mask(esp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))
        if (om & cand.occ_mask) != 0:
            evicted.append(strip_for_entry(e, keep_placement=False))
        elif extra_evict_budget > 0 and (om & halo) != 0 and len(esp.occ_cells[0]) <= 2 and rng.random() < 0.7:
            extra_evict_budget -= 1
            evicted.append(strip_for_entry(e, keep_placement=False))
        else:
            kept.append(e)
            kept_mask |= om

    placed_rescue = {**strip_for_entry(target_entry, keep_placement=False), "at": [cand.r, cand.c], "r": cand.rot_deg}
    new_items, new_storage, _ = pack_remaining_items(
        bags, bag_mask, kept + [placed_rescue], kept_mask | cand.occ_mask, evicted, rng, noise=noise
    )
    new_storage_area = sum(len(cat.spec_of(s["id"]).occ_cells[0]) for s in new_storage)
    if new_storage_area > orig_storage_area and len(new_storage) >= len(storage):
        return None
    if any(cat.spec_of(s["id"]).mandatory_static for s in new_storage):
        return None
    all_items = bags + new_items
    if not is_valid_layout_fast(all_items, new_storage, cat):
        return None
    return {**board, "items": all_items, "storage": new_storage}


def card_chain_repair_lns(
    board: dict,
    rng: random.Random,
    cat: SemanticCatalog,
    *,
    noise: float = 0.2,
) -> Optional[dict]:
    """Rebuild Deck -> Card0 -> Card1 -> ... as a contiguous reachable chain."""
    bags, items, storage, bag_mask, _ = _split_board(board, cat)
    decks: List[dict] = []
    cards: List[dict] = []
    other_placed: List[dict] = []
    other_storage: List[dict] = []
    for e in items:
        sp = cat.spec_of(e["id"])
        if sp.is_deck:
            decks.append(strip_for_entry(e, keep_placement=False))
        elif sp.is_card:
            cards.append(strip_for_entry(e, keep_placement=False))
        else:
            other_placed.append(e)
    for e in storage:
        sp = cat.spec_of(e["id"])
        if sp.is_deck:
            decks.append(strip_for_entry(e, keep_placement=False))
        elif sp.is_card:
            cards.append(strip_for_entry(e, keep_placement=False))
        else:
            other_storage.append(strip_for_entry(e, keep_placement=False))

    if not decks or not cards:
        return None

    # Evict nearby non-card items around a chosen deck/interior corridor so long chains don't get boxed in
    evict_k = min(len(other_placed), rng.choice((3, 5, 8)))
    placed_decks_orig = [e for e in items if cat.spec_of(e["id"]).is_deck]
    if placed_decks_orig and rng.random() < 0.7:
        ar, ac = int(placed_decks_orig[0]["at"][0]), int(placed_decks_orig[0]["at"][1])
    else:
        bag_cells = [(bit // COLS, bit % COLS) for bit in range(ROWS * COLS) if (bag_mask >> bit) & 1]
        if bag_cells:
            ar = sum(r for r, _ in bag_cells) / len(bag_cells)
            ac = sum(c for _, c in bag_cells) / len(bag_cells)
        else:
            ar, ac = 3.0, 4.0

    other_ranked = sorted(
        enumerate(other_placed),
        key=lambda kv: (
            ((int(kv[1]["at"][0]) - ar) ** 2 + (int(kv[1]["at"][1]) - ac) ** 2)
            + 2.5 * cat.spec_of(kv[1]["id"]).recipient_weight
            + rng.uniform(-1.2, 1.2)
        ),
    )
    evict_indices = {idx for idx, _ in other_ranked[:evict_k]}
    kept: List[dict] = []
    kept_mask = 0
    evicted_non_cards: List[dict] = list(other_storage)
    for i, e in enumerate(other_placed):
        if i in evict_indices:
            evicted_non_cards.append(strip_for_entry(e, keep_placement=False))
        else:
            sp = cat.spec_of(e["id"])
            om = item_occ_mask(sp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))
            kept.append(e)
            kept_mask |= om

    chain_placed, leftover_cards, chain_mask = pack_card_chain_onto_board(
        bag_mask, kept_mask, decks, cards, rng, noise=noise
    )
    if not chain_placed:
        return None

    res = _repack_partial(
        board,
        bags,
        bag_mask,
        kept + chain_placed,
        kept_mask | chain_mask,
        evicted_non_cards,
        rng,
        cat,
        noise=noise,
        build_card_chain=False,
    )
    if res is None:
        return None
    if leftover_cards:
        # Leave unreachable leftover cards in storage rather than wasting dead board cells
        res_storage = list(res.get("storage") or []) + [
            strip_for_entry(lc, keep_placement=False) for lc in leftover_cards
        ]
        if any(cat.spec_of(s["id"]).mandatory_static for s in res_storage):
            return None
        if not is_valid_layout_fast(res["items"], res_storage, cat):
            return None
        res = {**res, "storage": res_storage}
    return res


def potion_chain_repair_lns(
    board: dict,
    rng: random.Random,
    cat: SemanticCatalog,
    *,
    noise: float = 0.2,
) -> Optional[dict]:
    """Structural repair building connected vertical/branching Potion trigger cascades."""
    bags, items, storage, bag_mask, _ = _split_board(board, cat)
    all_entries = items + storage
    potions = [e for e in all_entries if cat.spec_of(e["id"]).is_potion]
    if len(potions) < 2:
        return None

    # Clear existing potions + non-carry items in a side/corner vertical zone so major carries stay intact!
    kept: List[dict] = []
    evicted_non_pots: List[dict] = []
    kept_mask = 0
    drop_r0 = rng.choice((0, max(0, ROWS - 4)))
    drop_c0 = rng.choice((0, max(0, COLS - 3)))
    clear_zone = 0
    for rr in range(drop_r0, min(ROWS, drop_r0 + 4)):
        for cc in range(drop_c0, min(COLS, drop_c0 + 3)):
            clear_zone |= 1 << (rr * COLS + cc)

    for e in items:
        sp = cat.spec_of(e["id"])
        if sp.is_potion:
            continue
        om = item_occ_mask(sp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))
        is_major_carry = sp.mandatory_static or len(sp.occ_cells[0]) >= 4 or sp.recipient_weight >= 2.0
        if (om & clear_zone) != 0 and not is_major_carry:
            evicted_non_pots.append(strip_for_entry(e, keep_placement=False))
        else:
            kept.append(e)
            kept_mask |= om
    for s in storage:
        if not cat.spec_of(s["id"]).is_potion:
            evicted_non_pots.append(strip_for_entry(s, keep_placement=False))

    pot_placed, leftover_pots, pot_mask = pack_potion_chain_onto_board(
        bag_mask, kept_mask, potions, rng, noise=noise
    )
    if len(pot_placed) < 2:
        return None

    return _repack_partial(
        board,
        bags,
        bag_mask,
        kept + pot_placed,
        kept_mask | pot_mask,
        evicted_non_pots + leftover_pots,
        rng,
        cat,
        noise=noise,
        build_potion_chain=False,
    )


def charge_circuit_repair_lns(
    board: dict,
    rng: random.Random,
    cat: SemanticCatalog,
    *,
    noise: float = 0.2,
) -> Optional[dict]:
    """Repair Charge circuits (EngineerBox + Sources -> Charge Splitter Relays -> Coils/Resistors)."""
    bags, items, storage, bag_mask, _ = _split_board(board, cat)
    is_charge_role = lambda sp: bool(sp.is_charge_source or sp.is_charge_relay or sp.reacts_to_charge)

    all_entries = items + storage
    n_charge = sum(1 for e in all_entries if is_charge_role(cat.spec_of(e["id"])))
    if n_charge < 2:
        return None

    eng_mask = 0
    for b in bags:
        bsp = cat.spec_of(b["id"])
        if bsp.is_engineer_box:
            eng_mask |= item_occ_mask(bsp, int(b["at"][0]), int(b["at"][1]), int(b.get("r", 0) or 0))

    # Anchor clearing center around Engineer Box (if any) or centroid of Charge items
    charge_placed = [e for e in items if is_charge_role(cat.spec_of(e["id"]))]
    if eng_mask and rng.random() < 0.7:
        ecells = [(bit // COLS, bit % COLS) for bit in range(ROWS * COLS) if (eng_mask >> bit) & 1]
        ar = sum(r for r, _ in ecells) / max(1, len(ecells))
        ac = sum(c for _, c in ecells) / max(1, len(ecells))
    elif charge_placed:
        ar = sum(float(e["at"][0]) for e in charge_placed) / len(charge_placed)
        ac = sum(float(e["at"][1]) for e in charge_placed) / len(charge_placed)
    else:
        ar, ac = 3.0, 4.0

    # Evict all Charge items + non-charge neighbors crowding Engineer Box or patch around (ar, ac)
    r_lo = max(0, int(round(ar)) - 2)
    r_hi = min(ROWS - 1, r_lo + 4)
    c_lo = max(0, int(round(ac)) - 2)
    c_hi = min(COLS - 1, c_lo + 4)
    patch_mask = 0
    for rr in range(r_lo, r_hi + 1):
        for cc in range(c_lo, c_hi + 1):
            patch_mask |= 1 << (rr * COLS + cc)
    patch_mask |= eng_mask

    kept: List[dict] = []
    kept_mask = 0
    evicted: List[dict] = [strip_for_entry(e, keep_placement=False) for e in storage]
    non_charge_evict_budget = 6
    for e in items:
        sp = cat.spec_of(e["id"])
        om = item_occ_mask(sp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))
        if is_charge_role(sp):
            evicted.append(strip_for_entry(e, keep_placement=False))
        elif non_charge_evict_budget > 0 and (om & patch_mask) != 0 and rng.random() < 0.75:
            non_charge_evict_budget -= 1
            evicted.append(strip_for_entry(e, keep_placement=False))
        else:
            kept.append(e)
            kept_mask |= om

    return _repack_partial(board, bags, bag_mask, kept, kept_mask, evicted, rng, cat, noise=noise)


def star_reclaim_lns(
    board: dict,
    rng: random.Random,
    cat: SemanticCatalog,
    *,
    blame: Optional[np.ndarray] = None,
    noise: float = 0.18,
) -> Optional[dict]:
    """Evict star-squatting fillers, dead dependents, and misplaced carries around a priority hub."""
    bags, items, storage, bag_mask, _ = _split_board(board, cat)
    if len(items) < 3:
        return None

    cb = cat.compile_board(board)
    tbl = get_placement_table()
    # node_struct: [0:in_card_chain, 1:card_pos, 2:charge_powered, 3:charge_in_deg,
    #               4:in_eb, 5:potion_chain, 6:dead_item, 7:live_w_out/6, 8:live_w_in/6, 9:live_w_out/cap]
    ns = cb.node_struct

    non_bag_to_ns: List[int] = []
    ns_ptr = 0
    for e in (board.get("items") or []):
        if e.get("storage") or "at" not in e:
            continue
        sp = cat.spec_of(e["id"])
        if not sp.is_bag:
            non_bag_to_ns.append(ns_ptr)
        ns_ptr += 1

    # Identify candidate anchor hubs (Bag of Stones, speed/amp hubs like Birb/Pine, dependent hubs, Engineer relics)
    hub_indices: List[Tuple[float, int]] = []
    evict_auto: Set[int] = set()
    has_bos = any(cat.spec_of(e["id"]).is_bag_of_stones for e in items + storage)
    has_uncovered_carry = any(
        (cat.spec_of(e["id"]).recipient_weight >= 1.5 or (has_bos and cat.spec_of(e["id"]).is_stone_tag))
        and i < len(non_bag_to_ns)
        and non_bag_to_ns[i] < len(ns)
        and float(ns[non_bag_to_ns[i], 8]) < 0.15
        for i, e in enumerate(items)
    ) or any(cat.spec_of(s["id"]).recipient_weight >= 1.35 for s in storage)

    for i, e in enumerate(items):
        sp = cat.spec_of(e["id"])
        ns_idx = non_bag_to_ns[i] if i < len(non_bag_to_ns) else -1
        row = ns[ns_idx] if (0 <= ns_idx < len(ns)) else None

        if row is not None:
            if row[6] > 0.5:  # dead item (0-target dependent, unpowered relay, dead card, unenabled stone)
                evict_auto.add(i)
            elif sp.recipient_weight < 0.85 and float(row[8]) > 0.08 and has_uncovered_carry:
                evict_auto.add(i)  # low-value filler squatting in someone's star
            if (sp.recipient_weight >= 1.5 or (has_bos and sp.is_stone_tag)) and float(row[8]) < 0.15:
                evict_auto.add(i)  # uncovered carry waiting to enter priority star

        n_stars_out = sum(len(s) for s in sp.aff_cells[0])
        if n_stars_out > 0:
            sc = 0.4 * float(min(n_stars_out, 8))
            if sp.is_bag_of_stones:
                sc += 4.0
            if sp.requires_star_target:
                sc += 2.2
            if sp.is_amp_source or sp.is_speed_source:
                sc += 2.0
            if row is not None:
                # Favor hubs with wasted/suboptimal outgoing star efficiency or dead_dep!
                sc += 1.5 * max(0.0, 1.5 - float(row[9])) + 3.0 * float(row[6])
            if blame is not None and i < len(blame):
                sc += 0.8 * float(blame[i])
            sc += rng.uniform(-0.5, 0.5)
            hub_indices.append((sc, i))

    if not hub_indices and not evict_auto:
        return None

    # Optionally lock the best-scoring hub in a fresh open star position & clear its star cone + squatters
    placed_hub_entry: Optional[dict] = None
    placed_hub_mask = 0
    must_evict: Set[int] = set()
    if hub_indices:
        hub_indices.sort(key=lambda x: x[0], reverse=True)
        hub_idx = hub_indices[rng.randrange(min(3, len(hub_indices)))][1]
        evict_auto.add(hub_idx)
        must_evict.add(hub_idx)
        hub_entry = items[hub_idx]
        hub_sp = cat.spec_of(hub_entry["id"])
        legal_hub = []
        for cd in tbl.get(hub_sp.idx):
            if (cd.occ_mask & bag_mask) != cd.occ_mask:
                continue
            in_b = sum((am & bag_mask).bit_count() for am in cd.aff_masks)
            dist = (cd.center_r - 3.0) ** 2 + (cd.center_c - 4.0) ** 2
            legal_hub.append((float(in_b) * 1.5 - 0.1 * dist + rng.uniform(-0.8, 0.8), cd))
        if legal_hub:
            legal_hub.sort(key=lambda x: x[0], reverse=True)
            h_cd = legal_hub[rng.randrange(min(5, len(legal_hub)))][1]
            hub_zone = h_cd.occ_mask
            for am in h_cd.aff_masks:
                hub_zone |= am
            for i, e in enumerate(items):
                esp = cat.spec_of(e["id"])
                eom = item_occ_mask(esp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))
                if (eom & h_cd.occ_mask) != 0:
                    must_evict.add(i)
                    evict_auto.add(i)
                elif (eom & hub_zone) != 0 and len(evict_auto) < 12:
                    evict_auto.add(i)
            placed_hub_entry = {**strip_for_entry(hub_entry, keep_placement=False), "at": [h_cd.r, h_cd.c], "r": h_cd.rot_deg}
            placed_hub_mask = h_cd.occ_mask
    else:
        hub_idx = -1

    # Cap total evictions while always keeping forced hub footprint collisions
    if len(evict_auto) > 13:
        rest_evict = sorted(
            evict_auto - must_evict,
            key=lambda i: (
                -(float(blame[i]) if (blame is not None and i < len(blame)) else 0.0),
                cat.spec_of(items[i]["id"]).recipient_weight,
            ),
        )[: max(0, 13 - len(must_evict))]
        evict_auto = must_evict | set(rest_evict)

    kept: List[dict] = []
    kept_mask = 0
    evicted: List[dict] = [strip_for_entry(s, keep_placement=False) for s in storage]
    for i, e in enumerate(items):
        if i in evict_auto:
            if i != hub_idx or placed_hub_entry is None:
                evicted.append(strip_for_entry(e, keep_placement=False))
        else:
            sp = cat.spec_of(e["id"])
            om = item_occ_mask(sp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))
            kept.append(e)
            kept_mask |= om

    if placed_hub_entry is not None:
        if (kept_mask & placed_hub_mask) != 0:
            return None
        kept.append(placed_hub_entry)
        kept_mask |= placed_hub_mask

    return _repack_partial(board, bags, bag_mask, kept, kept_mask, evicted, rng, cat, noise=noise)


def generate_lns_neighbors(
    state: dict,
    parents: Sequence[dict],
    rng: random.Random,
    cat: SemanticCatalog,
    *,
    seen_keys: Set[Tuple],
    parent_blames: Optional[Sequence[Optional[np.ndarray]]] = None,
    policy_net: Optional[CandidatePolicyNet] = None,
    pol_device: Optional[torch.device] = None,
    n_target: int = 40,
    bag_pool: Optional[Sequence[Tuple[List[dict], int]]] = None,
    candidate_audit=None,
    audit_iteration=0,
) -> List[dict]:
    """Generate mechanism-aware unique-topology LNS neighbors across all structural operators."""
    out: List[dict] = []
    if not parents:
        return out

    # Precompute mechanism presence & deficit cues per parent once (fast!)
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
    has_potions = sum(1 for e in all_entries if cat.spec_of(e["id"]).is_potion) >= 2
    parent_deficit: List[bool] = []
    for p in parents:
        cb = cat.compile_board(p)
        gf = cb.global_feat
        # Any dead cards, unpowered relays/recvs, dead deps, uncovered Stones, destroyed empty stars, or first-only overlap
        e_dest = float(gf[57]) if len(gf) > 57 else 0.0
        red_first = float(gf[60]) if len(gf) > 60 else 0.0
        parent_deficit.append(bool(gf[40] > 0.0 or gf[41] > 0.0 or gf[42] > 0.0 or gf[45] > 0.0 or gf[46] < 0.99 or e_dest > 0.0 or red_first > 0.0))

    attempts = 0
    max_attempts = max(n_target * 3, 120)
    while len(out) < n_target and attempts < max_attempts:
        attempts += 1
        p_idx = 0 if rng.random() < 0.45 else rng.randrange(len(parents))
        parent = parents[p_idx]
        blame = parent_blames[p_idx] if parent_blames and p_idx < len(parent_blames) else None
        has_stor = bool(parent.get("storage"))
        p_def = parent_deficit[p_idx]

        ops: List[str] = ["hole_punch", "hub_repack", "bag_lns", "bag_seam_anchor", "relocate_k", "swap2", "policy_restart"]
        weights: List[float] = [2.2, 2.2, 1.2, 1.8, 1.0, 0.55, 0.45]
        if bag_pool and len(bag_pool) >= 2:
            ops.append("bag_pool_swap")
            weights.append(0.85)
        if has_stor:
            ops.extend(["rescue_sto", "toggle_sto"])
            weights.extend([1.3, 0.3])
        if has_cards:
            ops.append("card_chain")
            weights.append(2.0 if p_def else 1.4)
        if has_charge:
            ops.append("charge_circuit")
            weights.append(2.0 if p_def else 1.4)
        if has_stars:
            ops.append("star_reclaim")
            weights.append(2.1 if p_def else 1.1)
        if has_potions:
            ops.append("potion_chain")
            weights.append(1.8 if p_def else 1.2)

        op = rng.choices(ops, weights=weights, k=1)[0]
        cand: Optional[dict] = None
        if op == "rescue_sto":
            cand = rescue_storage_lns(parent, rng, cat, noise=rng.choice((0.15, 0.3)))
        elif op == "card_chain":
            cand = card_chain_repair_lns(parent, rng, cat, noise=rng.choice((0.12, 0.28)))
        elif op == "potion_chain":
            cand = potion_chain_repair_lns(parent, rng, cat, noise=rng.choice((0.12, 0.28)))
        elif op == "charge_circuit":
            cand = charge_circuit_repair_lns(parent, rng, cat, noise=rng.choice((0.15, 0.3)))
        elif op == "star_reclaim":
            cand = star_reclaim_lns(parent, rng, cat, blame=blame, noise=rng.choice((0.12, 0.25)))
        elif op == "hole_punch":
            cand = hole_punch_window_lns(parent, rng, cat, blame=blame, noise=rng.choice((0.2, 0.4, 0.65)))
        elif op == "hub_repack":
            cand = hub_repack_lns(parent, rng, cat, blame=blame, noise=rng.choice((0.15, 0.3, 0.5)))
        elif op == "bag_lns":
            cand = dual_layer_bag_lns(parent, rng, cat, noise=rng.choice((0.2, 0.45)))
        elif op == "bag_seam_anchor":
            cand = bag_seam_and_anchor_lns(parent, rng, cat, blame=blame, noise=rng.choice((0.15, 0.35)))
        elif op == "relocate_k":
            cand = perturb_relocate_k(parent, rng, k=rng.choice((2, 3, 4)), noise=0.45)
        elif op == "swap2":
            cand = perturb_swap_two(parent, rng)
        elif op == "toggle_sto":
            cand = perturb_toggle_storage(parent, rng)
        elif op == "bag_pool_swap" and bag_pool:
            bp = bag_pool[rng.randrange(len(bag_pool))]
            if rng.random() < 0.6:
                cand = build_layout_full_greedy(state, rng, noise=rng.choice((0.15, 0.35)), bag_pool=[bp])
            else:
                cand = construct_layout_policy(
                    state, rng, policy_net=policy_net, device=pol_device,
                    temperature=rng.choice((0.15, 0.45)), anchor_first=True,
                    prepacked_bags=bp,
                )
        else:
            bp = bag_pool[rng.randrange(len(bag_pool))] if bag_pool else None
            cand = construct_layout_policy(
                state, rng, policy_net=policy_net, device=pol_device,
                temperature=rng.choice((0.35, 0.75)), anchor_first=rng.random() < 0.75,
                prepacked_bags=bp,
            )

        if cand is None:
            continue
        if parent.get("_resource_repaired") and op not in ("policy_restart", "bag_pool_swap"):
            cand["_resource_repaired"] = True
        if candidate_audit is not None:
            candidate_audit.observe(cand, op, "lns", audit_iteration)
        tk = topology_key(cand, cat)
        if tk in seen_keys:
            if candidate_audit is not None:
                candidate_audit.mark(cand, "deduplicated")
            continue
        seen_keys.add(tk)
        cand["_origin"] = op
        out.append(cand)
    return out


@dataclass
class _TrackedCand:
    board: dict
    tkey: Tuple
    origin: str
    surr_score: float
    packed: object = None
    n_placed: int = 0
    eval_count: int = 0
    wins_sum: float = 0.0
    outcomes: list[int] = field(default_factory=list)
    margins: list[float] = field(default_factory=list)
    hp_margin_sum: float = 0.0
    ctime_sum: float = 0.0
    oos_sum: float = 0.0
    acts_sum: Optional[np.ndarray] = None
    pred_acts: Optional[np.ndarray] = None

    @property
    def win_rate(self) -> float:
        return self.wins_sum / self.eval_count if self.eval_count > 0 else -1.0

    @property
    def mean_margin(self) -> float:
        return self.hp_margin_sum / self.eval_count if self.eval_count > 0 else -1.0

    @property
    def mean_acts(self) -> Optional[np.ndarray]:
        if self.acts_sum is None or self.eval_count <= 0:
            return None
        return self.acts_sum / float(self.eval_count)

    def rank_key(self) -> Tuple[float, float, float]:
        # Higher win_rate first, then mean health-bar margin, then surrogate score
        return (self.win_rate, self.mean_margin, self.surr_score)


def _advance_evaluations(
    cands: Sequence[_TrackedCand],
    target_count: int,
    opp_schedule: Sequence[Tuple[object, int]],
    *,
    rnd: int,
    below_master: bool,
    n_threads: int,
    sim,
    cat: SemanticCatalog,
    live_deferred: bool = True,
    deadline: float | None = None,
    latency: list[float] | None = None,
    candidate_audit=None,
    safety_s: float = 1.0,
) -> int:
    """Run only incremental new fights from each candidate's current eval_count to target_count."""
    if deadline is not None:
        pending = sum(max(0, target_count - c.eval_count) for c in cands)
        estimate = max(latency or [0.04]) * max(1, math.ceil(pending / n_threads))
        if time.monotonic() + estimate + safety_s >= deadline:
            if candidate_audit is not None:
                candidate_audit.batch(cands, target_count, "deadline_batch_not_started")
            return 0
    pairs = []
    job_slices: List[Tuple[_TrackedCand, int, int, int]] = []
    for c in cands:
        if c.eval_count >= target_count:
            continue
        if c.packed is None:
            ca = assemble_for_sim(c.board, cat)
            c.packed = sim.pack_side(ca)
            c.n_placed = sum(1 for e in ca["items"] if not e.get("storage") and "at" in e)
            c.acts_sum = np.zeros(c.n_placed, dtype=np.float64)
        start_idx = c.eval_count
        chunk_len = target_count - start_idx
        offset = len(pairs)
        for j in range(start_idx, target_count):
            op_p, f_seed = opp_schedule[j]
            opt = sim.make_options(
                seed=int(f_seed),
                round_id=rnd,
                below_master=below_master,
                label_rng_enabled=True,
                native_activation_order=True,
                reseed_after_player_character=True,
                record_per_item=True,
                live_deferred=live_deferred,
            )
            pairs.append((c.packed, op_p, opt))
        job_slices.append((c, offset, chunk_len, target_count))

    if not pairs:
        return 0

    # Packing new candidates also consumes wall time. Recheck immediately before
    # the synchronous native batch, with room for a slower unseen opponent.
    if deadline is not None and time.monotonic() + estimate + safety_s >= deadline:
        if candidate_audit is not None:
            candidate_audit.batch(cands, target_count, "deadline_after_packing")
        return 0

    batch_start = time.monotonic()
    results = sim.run_batch(pairs, n_threads=n_threads)
    if latency is not None:
        seconds = (time.monotonic() - batch_start) / max(1, math.ceil(len(pairs) / n_threads))
        latency[:] = (latency + [seconds * 1.6])[-6:]
    if deadline is not None and any(r.timed_out or r.formal_ev_capped for r in results):
        # An incomplete batch provides no comparable new evidence.
        if candidate_audit is not None:
            candidate_audit.batch(cands, target_count, "incomplete_batch_discarded")
        return len(pairs)
    for c, offset, chunk_len, new_cnt in job_slices:
        for res in results[offset : offset + chunk_len]:
            c.wins_sum += float(res.player_wins)
            c.outcomes.append(int(res.player_wins))
            gain = float(res.player_hp) / max(float(res.player_max_hp), 1.0)
            loss = float(res.opponent_hp) / max(float(res.opponent_max_hp), 1.0)
            c.hp_margin_sum += gain - loss
            c.margins.append(gain - loss)
            c.ctime_sum += float(res.combat_time)
            c.oos_sum += float(res.out_of_stamina_count) / max(float(res.combat_time), 1.0)
            limit = min(c.n_placed, int(res.n_placed_items), 64)
            if c.acts_sum is not None:
                for k in range(limit):
                    c.acts_sum[k] += float(res.item_activations[k])
        c.eval_count = new_cnt
    if candidate_audit is not None:
        candidate_audit.batch(cands, target_count)
    return len(pairs)


def resource_race_guard(best, tracked, minimum):
    """A repaired candidate needs a strict shared-prefix native-race advantage."""
    if not best.board.get("_resource_repaired"):
        return best
    originals = [c for c in tracked if not c.board.get("_resource_repaired") and c.eval_count >= minimum]
    if not originals:
        return next((c for c in tracked if not c.board.get("_resource_repaired")), best)
    shared = min(best.eval_count, max(c.eval_count for c in originals))
    original = max((c for c in originals if c.eval_count >= shared),
                   key=lambda c: (sum(c.outcomes[:shared]), sum(c.margins[:shared])))
    if shared < minimum or (sum(best.outcomes[:shared]), sum(best.margins[:shared])) <= (
            sum(original.outcomes[:shared]), sum(original.margins[:shared])):
        return original
    return best


def solve_board_lns(
    state: dict,
    opponents: Sequence[dict],
    *,
    seed: int = 1,
    time_budget_s: float = 28.0,
    surrogate: Optional[PlacementValueNet] = None,
    surr_device: Optional[torch.device] = None,
    policy_net: Optional[CandidatePolicyNet] = None,
    pol_device: Optional[torch.device] = None,
    n_threads: int = 10,
    stage_fights: Optional[Tuple[int, ...]] = None,
    n_init_seeds: int = 28,
    keep_init: Optional[int] = None,
    lns_pool_size: int = 48,
    lns_eval_top: int = 6,
    return_trace: bool = False,
    gem_rearrange: bool = False,
    geometry_plus: bool = False,
    guarded: bool = False,
    live_deferred: bool = True,
    simulator=None,
    starting_board: Optional[dict] = None,
    proposal_builder=None,
    late_neighbors=None,
    legacy_stamina=False,
    candidate_audit=None,
    resource_repair=None,
) -> dict:
    """Anytime Surrogate-Climbed Counterfactual Hub/Hole-Punch Dual-Layer LNS + CRN Racing."""
    t_start = time.monotonic()
    deadline = t_start + float(time_budget_s)
    if candidate_audit is not None:
        candidate_audit.start(t_start, time_budget_s)
    cat = get_catalog()
    sim = simulator or get_simulator()
    rng = random.Random(seed)
    rnd = int(state.get("round") or 1)
    below_master = (state.get("rating") is not None) and (float(state["rating"]) < 400.0)

    use_ordered_keys = gem_rearrange or geometry_plus
    def key(board):
        return battle_key(board, cat) if use_ordered_keys else topology_key(board, cat)

    latency: list[float] = []
    def common_rank(candidate, count):
        if not guarded:
            return candidate.rank_key()
        return (sum(candidate.outcomes[:count]), sum(candidate.margins[:count]), candidate.surr_score)

    battle_options = {"deadline": deadline if guarded else None,
                      "latency": latency if guarded else None, "live_deferred": live_deferred}
    if candidate_audit is not None:
        battle_options["candidate_audit"] = candidate_audit
    inv_bags, _ = extract_inventory_parts(state)
    if stage_fights is None:
        stage_fights = (8, 18, 44) if time_budget_s >= 20.0 else (8, 18, 36)
    if keep_init is None:
        keep_init = 12 if time_budget_s >= 20.0 else 10
    if time_budget_s >= 18.0:
        n_init_seeds = max(n_init_seeds, 42)
        lns_pool_size = max(lns_pool_size, 44)

    # Pre-pack paired CRN schedule once
    max_fights = max(stage_fights)
    raw_sched = schedule(list(opponents), max_fights, seed)
    opp_cache: Dict[int, object] = {}
    opp_schedule: List[Tuple[object, int]] = []
    for opp_raw, f_seed in raw_sched:
        oid = id(opp_raw)
        if oid not in opp_cache:
            opp_cache[oid] = sim.pack_side(assemble_for_sim(opp_raw, cat))
        opp_schedule.append((opp_cache[oid], int(f_seed)))

    # Pre-pack a diverse pool of bag tilings (perk-band central tilings + compact mixed tilings)
    bag_pool: Optional[List[Tuple[List[dict], int]]] = None
    if len(inv_bags) >= 4:
        bag_pool = prepack_bag_pool(inv_bags, rng, n_tilings=12 if time_budget_s >= 18.0 else 8, time_cap_s=0.95) or None

    # Phase 1: Diverse multi-start seed generation (policy + full greedy across bag tilings)
    seen_keys: set = set()
    init_boards: List[dict] = []

    def _add_seed(cand: Optional[dict], origin: str) -> None:
        if cand is None:
            return
        if candidate_audit is not None:
            candidate_audit.observe(cand, origin, "initial")
        tk = key(cand)
        if tk in seen_keys:
            if candidate_audit is not None:
                candidate_audit.mark(cand, "deduplicated")
            return
        seen_keys.add(tk)
        cand["_origin"] = origin
        init_boards.append(cand)

    if starting_board is not None:
        _add_seed(starting_board, "reference_start")

    # Include diverse greedy builders across ALL bag_pool tilings + policy builders (capped so Phase 2 keeps full LNS budget!)
    phase1_deadline = min(deadline - 5.0, t_start + min(4.2, time_budget_s * 0.16))
    n_greedy = max(12, n_init_seeds // 3) if time_budget_s >= 18.0 else max(6, n_init_seeds // 4)
    for i in range(n_greedy):
        bp_g = [bag_pool[i % len(bag_pool)]] if bag_pool else None
        _add_seed(build_layout_full_greedy(state, rng, noise=(0.15, 0.3, 0.5)[i % 3], bag_pool=bp_g), "greedy_init")
        if time.monotonic() > phase1_deadline and init_boards:
            break
    if proposal_builder is not None:
        for _ in range(8):
            if time.monotonic() >= phase1_deadline:
                break
            candidate = proposal_builder(state, rng, bag_pool)
            if candidate is not None:
                _add_seed(candidate, "reward_proposal")
    temps = (0.05, 0.25, 0.5, 0.85, 1.1)
    policy_bag_slow = False
    for i in range(n_init_seeds):
        if len(init_boards) >= n_init_seeds or (time.monotonic() > phase1_deadline and init_boards):
            break
        t = temps[i % len(temps)]
        anch = (i % 4 != 3)
        use_pool = bag_pool if (bag_pool and (policy_bag_slow or i % 2 == 1)) else None
        tp0 = time.monotonic()
        _add_seed(
            construct_layout_policy(
                state, rng, policy_net=policy_net, device=pol_device,
                temperature=t, anchor_first=anch, prepacked_bags=use_pool[i % len(use_pool)] if use_pool else None,
            ),
            f"policy_t{t}",
        )
        if use_pool is None and (time.monotonic() - tp0) > 0.25:
            policy_bag_slow = True

    # Safety fallback if empty
    if not init_boards:
        fallback = build_layout_full_greedy(state, rng, bag_pool=bag_pool)
        if fallback is None:
            raise RuntimeError("solve_board_lns could not produce any valid layout")
        fallback["_origin"] = "fallback"
        if candidate_audit is not None:
            candidate_audit.observe(fallback, "fallback", "initial")
        init_boards.append(fallback)
        seen_keys.add(key(fallback))

    # Add fast structural mechanism seeds derived from initial seeds so multi-hub, Card-chain, Charge, & star boards start clean
    all_state_entries = (state.get("items") or []) + (state.get("storage") or [])
    state_has_cards = any(cat.spec_of(e["id"]).is_deck for e in all_state_entries) and any(
        cat.spec_of(e["id"]).is_card for e in all_state_entries
    )
    state_has_charge = (
        sum(
            1
            for e in all_state_entries
            if (
                cat.spec_of(e["id"]).is_charge_source
                or cat.spec_of(e["id"]).is_charge_relay
                or cat.spec_of(e["id"]).reacts_to_charge
            )
        )
        >= 2
    )
    state_has_stars = any(cat.spec_of(e["id"]).star_out_total > 0 for e in all_state_entries)
    state_has_potions = sum(1 for e in all_state_entries if cat.spec_of(e["id"]).is_potion) >= 2

    seed_snap = list(init_boards[: min(4, len(init_boards))])
    for sb in seed_snap:
        if guarded and time.monotonic() >= deadline - 1.5:
            break
        _add_seed(hub_repack_lns(sb, rng, cat, noise=0.2), "init_hub")
        if state_has_stars:
            _add_seed(star_reclaim_lns(sb, rng, cat, noise=0.15), "init_star_reclaim")
    if state_has_cards:
        for sb in seed_snap[:3]:
            if guarded and time.monotonic() >= deadline - 1.5:
                break
            _add_seed(card_chain_repair_lns(sb, rng, cat, noise=0.15), "init_card_chain")
    if state_has_potions:
        for sb in seed_snap[:3]:
            if guarded and time.monotonic() >= deadline - 1.5:
                break
            _add_seed(potion_chain_repair_lns(sb, rng, cat, noise=0.15), "init_potion_chain")
    if state_has_charge:
        for sb in seed_snap[:3]:
            if guarded and time.monotonic() >= deadline - 1.5:
                break
            _add_seed(charge_circuit_repair_lns(sb, rng, cat, noise=0.15), "init_charge_circuit")
    rescued_cnt = 0
    for sb in init_boards:
        if guarded and time.monotonic() >= deadline - 1.5:
            break
        if sb.get("storage") and rescued_cnt < 4:
            _add_seed(rescue_storage_lns(sb, rng, cat, noise=0.2), "init_rescue")
            rescued_cnt += 1

    # Blend surrogate score with exact domain heuristic (prevents Goodhart exploitation of surrogate outliers)
    if guarded and time.monotonic() >= deadline - 0.8:
        init_surr, init_pacts = np.zeros(len(init_boards)), None
    else:
        init_surr, init_pacts = score_boards_batch(state, init_boards, cat, surrogate, surr_device)
    init_scores = (init_surr if guarded and time.monotonic() >= deadline - 0.7
                   else _blend_surr_heur(init_boards, init_surr, cat, surrogate is not None))

    order = np.argsort(-init_scores).tolist()

    # Keep top `keep_init - 2` with bag-footprint diversity quota so LNS explores distinct bag layouts simultaneously
    def _bag_sig(b: dict) -> Tuple:
        return tuple(sorted((e["id"], tuple(e["at"]), int(e.get("r", 0) or 0)) for e in (b.get("items") or []) if cat.spec_of(e["id"]).is_bag))

    chosen_idxs: List[int] = []
    chosen_set: Set[int] = set()
    sig_counts: Dict[Tuple, int] = {}
    target_top = max(1, keep_init - 2)
    for idx in order:
        if len(chosen_idxs) >= target_top:
            break
        bs = _bag_sig(init_boards[idx])
        if sig_counts.get(bs, 0) < 2:
            chosen_idxs.append(idx)
            chosen_set.add(idx)
            sig_counts[bs] = sig_counts.get(bs, 0) + 1
    for idx in order:
        if len(chosen_idxs) >= target_top:
            break
        if idx not in chosen_set:
            chosen_idxs.append(idx)
            chosen_set.add(idx)
    tail = [idx for idx in order[target_top:] if idx not in chosen_set]
    if tail:
        rng.shuffle(tail)
        chosen_idxs.extend(tail[:2])
    if candidate_audit is not None:
        candidate_audit.screen(init_boards, init_surr, init_scores, chosen_idxs)

    tracked: List[_TrackedCand] = []
    for idx in chosen_idxs:
        b = init_boards[idx]
        pa = init_pacts[idx] if (init_pacts is not None and idx < len(init_pacts)) else None
        tracked.append(
            _TrackedCand(
                board=b,
                tkey=key(b),
                origin=str(b.get("_origin", "init")),
                surr_score=float(init_scores[idx]),
                pred_acts=pa,
            )
        )

    total_fights = 0
    s1, s2 = stage_fights[0], (stage_fights[1] if len(stage_fights) > 1 else stage_fights[0])
    s3 = stage_fights[2] if len(stage_fights) > 2 else s2

    # Stage 1 evaluation of initial pool
    total_fights += _advance_evaluations(
        tracked, s1, opp_schedule, rnd=rnd, below_master=below_master, n_threads=n_threads, sim=sim, cat=cat, **battle_options
    )

    # Run the bounded bundle repair immediately after the first native evidence,
    # before ordinary LNS spends its refinement window. All ordinary seeds stay.
    if (resource_repair is not None and getattr(resource_repair, "early", False)
            and live_deferred and rnd >= 13 and time.monotonic() < deadline - 7.0):
        leaders = [c for c in tracked if c.eval_count >= s1]
        if leaders:
            leader = max(leaders, key=lambda c: common_rank(c, s1))
            diagnostic_opponents = []
            opponent_groups = set()
            for raw, fight_seed in raw_sched:
                identity = raw.get("group", raw.get("run", raw.get("name")))
                if identity not in opponent_groups:
                    opponent_groups.add(identity)
                    diagnostic_opponents.append((raw, fight_seed))
                if len(diagnostic_opponents) == 4:
                    break
            raw_repairs = resource_repair.propose_early(leader.board, diagnostic_opponents, deadline=deadline-5.0)
            repairs = []
            for board in raw_repairs:
                if candidate_audit is not None:
                    candidate_audit.observe(board, "resource_joint21", "resource_early", 0)
                signature = key(board)
                if signature in seen_keys:
                    if candidate_audit is not None:
                        candidate_audit.mark(board, "deduplicated")
                    continue
                seen_keys.add(signature)
                repairs.append(board)
            if repairs and time.monotonic() < deadline - 3.0:
                raw_scores, acts = score_boards_batch(state, repairs, cat, surrogate, surr_device)
                scores = _blend_surr_heur(repairs, raw_scores, cat, surrogate is not None)
                if candidate_audit is not None:
                    candidate_audit.screen(repairs, raw_scores, scores, range(len(repairs)))
                candidates = [_TrackedCand(board=b, tkey=key(b), origin="resource_joint21", surr_score=float(scores[i]),
                              pred_acts=acts[i] if acts is not None else None) for i,b in enumerate(repairs)]
                tracked.extend(candidates)
                total_fights += _advance_evaluations(candidates, s1, opp_schedule, rnd=rnd, below_master=below_master,
                    n_threads=n_threads, sim=sim, cat=cat, **battle_options)

    # Phase 2: Iterative Surrogate-Steered Hub/Hole-Punch + Dual-Layer Bag LNS + Racing
    lns_round = 0
    reserve_final = min(4.2, time_budget_s * 0.16)
    max_rounds = 18 if time_budget_s <= 30 else max(18, int(time_budget_s))
    while tracked and time.monotonic() < deadline - reserve_final and lns_round < max_rounds:
        lns_round += 1
        max_eval = max(c.eval_count for c in tracked)
        eligible = [c for c in tracked if c.eval_count >= min(max_eval, s1)]
        frontier = sorted(eligible, key=lambda c: common_rank(c, min(max_eval, s1)), reverse=True)
        parents: List[_TrackedCand] = list(frontier[:2])
        if len(frontier) >= 3:
            p0_sig = _bag_sig(frontier[0].board)
            alt_parent = next((fc for fc in frontier[2:] if _bag_sig(fc.board) != p0_sig), None)
            parents.append(alt_parent if alt_parent is not None else frontier[2])

        parent_blames = [
            compute_item_blame(c.board, cat, sim_acts=c.mean_acts, pred_acts=c.pred_acts)
            for c in parents
        ]

        # Keep ordinary geometry proposals as a separate family from socket moves.
        geometry_keys = seen_keys if not use_ordered_keys else {topology_key(c.board, cat) for c in tracked}
        proposals = generate_lns_neighbors(
            state,
            [c.board for c in parents],
            rng,
            cat,
            seen_keys=geometry_keys,
            parent_blames=parent_blames,
            policy_net=policy_net,
            pol_device=pol_device,
            n_target=lns_pool_size,
            bag_pool=bag_pool,
            candidate_audit=candidate_audit,
            audit_iteration=lns_round,
        )
        if use_ordered_keys:
            variants = list(proposals)
            for parent in parents:
                if time.monotonic() >= deadline - 1.8:
                    break
                if gem_rearrange:
                    variants.extend(gem_neighbors(parent.board, rng, cat, limit=10))
                if geometry_plus:
                    variants.extend(anchor_repairs(parent.board, rng, cat, limit=4, legacy_stamina=legacy_stamina))
                    if state_has_cards:
                        variants.extend(card_order_neighbors(parent.board, rng, cat, limit=3))
            proposals = []
            for candidate in variants:
                if candidate_audit is not None:
                    candidate_audit.observe(candidate, candidate.get("_origin", "lns"), "lns", lns_round)
                signature = key(candidate)
                if signature not in seen_keys:
                    seen_keys.add(signature)
                    proposals.append(candidate)
                elif candidate_audit is not None:
                    candidate_audit.mark(candidate, "deduplicated")
        extension_indices = []
        # Logged repairs use the same pre-packed opponents and CRN seeds. They
        # bypass static rejection, but receive no free wins or final score bonus.
        if (resource_repair is not None and not getattr(resource_repair, "early", False)
                and live_deferred and rnd >= 13 and max_eval >= s1
                and time.monotonic() < deadline - reserve_final - 2.0):
            opponent, diagnostic_seed = opp_schedule[len(resource_repair.records) % len(opp_schedule)]
            for candidate in resource_repair.propose(parents[0].board, opponent, diagnostic_seed,
                    simulator=sim, deadline=min(deadline-reserve_final-.4,time.monotonic()+1.8)):
                if candidate_audit is not None:
                    candidate_audit.observe(candidate, "resource_joint", "resource", lns_round)
                signature = key(candidate)
                if signature not in seen_keys:
                    seen_keys.add(signature)
                    extension_indices.append(len(proposals))
                    proposals.append(candidate)
                elif candidate_audit is not None:
                    candidate_audit.mark(candidate, "deduplicated")
        if late_neighbors is not None and rnd >= 13 and max_eval > 0 and lns_eval_top > 1 and time.monotonic() < deadline - 4.0:
            for candidate in late_neighbors(parents[0].board, deadline - 4.0):
                if candidate_audit is not None:
                    candidate_audit.observe(candidate, candidate.get("_origin", "late"), "late", lns_round)
                signature = key(candidate)
                if signature not in seen_keys:
                    seen_keys.add(signature)
                    extension_indices.append(len(proposals))
                    proposals.append(candidate)
                    if len(extension_indices) >= min(2, lns_eval_top - 1):
                        break
                elif candidate_audit is not None:
                    candidate_audit.mark(candidate, "deduplicated")
        if not proposals:
            break

        if time.monotonic() >= deadline - 2.0:
            break

        p_surr, p_acts = score_boards_batch(state, proposals, cat, surrogate, surr_device)
        p_scores = _blend_surr_heur(proposals, p_surr, cat, surrogate is not None)

        p_ord = np.argsort(-p_scores).tolist()
        selected_new: List[_TrackedCand] = []
        # Operator-stratified selection so no single operator starves mechanism/structural repairs
        pick_list = sorted(extension_indices, key=lambda i: p_scores[i], reverse=True)
        picked_set = set(pick_list)
        groups = [
            ("card_chain", "potion_chain", "charge_circuit", "card_order"),
            ("star_reclaim",),
            ("bag_seam_anchor", "bag_lns", "bag_pool_swap", "anchor_seam", "anchor_bag_swap"),
            ("hub_repack", "rescue_sto"),
            ("hole_punch",),
        ]
        if gem_rearrange:
            groups.insert(0, ("gem_swap", "gem_attach", "gem_detach", "gem_place", "gem_store"))
        for op_group in groups:
            if len(pick_list) >= max(1, lns_eval_top - 2):
                break
            for pi in p_ord:
                if pi not in picked_set and proposals[pi].get("_origin") in op_group:
                    pick_list.append(pi)
                    picked_set.add(pi)
                    break
        for pi in p_ord:
            if len(pick_list) >= max(1, lns_eval_top - 1):
                break
            if pi not in picked_set:
                pick_list.append(pi)
                picked_set.add(pi)
        rem_pool = [pi for pi in p_ord if pi not in picked_set]
        if rem_pool:
            pick_list.append(rem_pool[rng.randrange(len(rem_pool))])
        if candidate_audit is not None:
            candidate_audit.screen(proposals, p_surr, p_scores, pick_list)
        for pi in pick_list:
            b = proposals[pi]
            pa = p_acts[pi] if (p_acts is not None and pi < len(p_acts)) else None
            selected_new.append(
                _TrackedCand(
                    board=b,
                    tkey=key(b),
                    origin=str(b.get("_origin", "lns")),
                    surr_score=float(p_scores[pi]),
                    pred_acts=pa,
                )
            )
        tracked.extend(selected_new)

        if time.monotonic() >= deadline - 1.5:
            break

        total_fights += _advance_evaluations(
            selected_new, s1, opp_schedule, rnd=rnd, below_master=below_master, n_threads=n_threads, sim=sim, cat=cat, **battle_options
        )

        # Promote top 3 candidates at s1 up to s2 while reserving ample LNS rounds
        if s2 > s1 and time.monotonic() < deadline - 2.0:
            top_for_s2 = sorted((c for c in tracked if not guarded or c.eval_count >= s1),
                                key=lambda c: common_rank(c, s1), reverse=True)[: max(3, min(4, len(tracked)))]
            need_s2 = [c for c in top_for_s2 if c.eval_count < s2]
            if need_s2:
                total_fights += _advance_evaluations(
                    need_s2, s2, opp_schedule, rnd=rnd, below_master=below_master, n_threads=n_threads, sim=sim, cat=cat, **battle_options
                )

    # Phase 3: Final confirmation racing up to s3 on top contenders
    if s3 > s1 and time.monotonic() < deadline - 1.2:
        pool_s2 = [c for c in tracked if c.eval_count >= s2]
        if not pool_s2:
            pool_s2 = tracked
        finalists = sorted(pool_s2, key=lambda c: common_rank(c, s2 if c.eval_count >= s2 else s1),
                           reverse=True)[:4]
        if any(c.eval_count < s3 for c in finalists):
            total_fights += _advance_evaluations(
                finalists, s3, opp_schedule, rnd=rnd, below_master=below_master, n_threads=n_threads, sim=sim, cat=cat, **battle_options
            )

    # Pick Stage-3 geometry winner cleanly
    evaluated = [c for c in tracked if c.eval_count > 0]
    if not evaluated:
        best_c = tracked[0]
    elif guarded:
        counts = sorted((c.eval_count for c in evaluated), reverse=True)
        shared = counts[min(1, len(counts) - 1)]
        tier = [c for c in evaluated if c.eval_count >= shared]
        best_c = max(tier, key=lambda c: (sum(c.outcomes[:shared]), sum(c.margins[:shared]), c.surr_score))
    else:
        max_n = max(c.eval_count for c in evaluated)
        min_req = min(max_n, s2) if max_n >= s2 else max_n
        tier = [c for c in evaluated if c.eval_count >= min_req]
        top_tier = [c for c in tier if c.eval_count == max_n]
        if len(top_tier) >= 2:
            best_c = max(top_tier, key=lambda c: c.rank_key())
        else:
            best_c = max(tier, key=lambda c: c.rank_key())

    # Phase 4: Surgical Surrogate-v4-Guided Finalist Gem Polish (only when gem_pool present & geometry already settled!)
    if ("gem_pool" in state) and (not gem_rearrange) and best_c.eval_count >= 12 and time.monotonic() < deadline - 0.55:
        g_raw = gem_neighbors(best_c.board, rng, cat, limit=28)
        base_bk = battle_key(best_c.board, cat)
        seen_gbk = {base_bk}
        g_unique = []
        for gb in g_raw:
            if candidate_audit is not None:
                candidate_audit.observe(gb, "gem_polish", "final_gems")
            bk = battle_key(gb, cat)
            if bk not in seen_gbk:
                seen_gbk.add(bk)
                g_unique.append(gb)
            elif candidate_audit is not None:
                candidate_audit.mark(gb, "deduplicated")
        if g_unique:
            g_surr, _ = score_boards_batch(state, g_unique, cat, surrogate, surr_device)
            g_ord = np.argsort(-g_surr).tolist()[:2]
            if candidate_audit is not None:
                candidate_audit.screen(g_unique, g_surr, g_surr, g_ord)
            gem_cands = [
                _TrackedCand(board=g_unique[gi], tkey=key(g_unique[gi]), origin="gem_polish", surr_score=float(g_surr[gi]))
                for gi in g_ord
            ]
            n_cmp = min(best_c.eval_count, max_fights)
            total_fights += _advance_evaluations(
                gem_cands, n_cmp, opp_schedule, rnd=rnd, below_master=below_master, n_threads=n_threads,
                sim=sim, cat=cat, live_deferred=live_deferred,
                deadline=deadline if guarded else None, latency=latency if guarded else None,
                candidate_audit=candidate_audit,
            )
            tracked.extend(gem_cands)
            for gc in gem_cands:
                if gc.eval_count >= n_cmp:
                    if (sum(gc.outcomes[:n_cmp]), sum(gc.margins[:n_cmp])) > (sum(best_c.outcomes[:n_cmp]), sum(best_c.margins[:n_cmp])):
                        best_c = gc

    # A changed layout must beat an original-family contender on exactly the
    # same prefix. A static-score tie alone never authorizes a repair takeover.
    if resource_repair is not None:
        best_c = resource_race_guard(best_c, tracked, s1)

    elapsed = time.monotonic() - t_start
    if candidate_audit is not None:
        candidate_audit.finish(best_c)
    best_board = {
        **best_c.board,
        "items": [strip_for_entry(e, keep_placement=True) for e in best_c.board["items"]],
        "storage": [strip_for_entry(e, keep_placement=False) for e in (best_c.board.get("storage") or [])],
    }
    best_board.pop("_origin", None)
    best_board.pop("_resource_repaired", None)
    if gem_rearrange:
        check_gem_inventory(best_board, state)

    result = {
        "board": best_board,
        "win_rate": best_c.win_rate,
        "mean_margin": best_c.mean_margin,
        "eval_count": best_c.eval_count,
        "surr_score": best_c.surr_score,
        "origin": best_c.origin,
        "lns_rounds": lns_round,
        "unique_seen": len(seen_keys),
        "total_sims": total_fights,
        "elapsed_s": elapsed,
    }
    if return_trace:
        trace = []
        for c in evaluated:
            clean_b = {
                **c.board,
                "items": [strip_for_entry(e, keep_placement=True) for e in c.board["items"]],
                "storage": [strip_for_entry(e, keep_placement=False) for e in (c.board.get("storage") or [])],
            }
            clean_b.pop("_origin", None)
            trace.append({
                "board": clean_b,
                "origin": c.origin,
                "win_rate": c.win_rate,
                "hp_margin": c.mean_margin,
                "combat_time": c.ctime_sum / c.eval_count,
                "oos_rate": c.oos_sum / c.eval_count,
                "item_acts": (c.acts_sum / c.eval_count).tolist() if c.acts_sum is not None else [],
                "eval_count": c.eval_count,
                "outcomes": c.outcomes,
            })
        result["trace"] = trace
    return result
