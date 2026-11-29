"""Candidate-Centric Joint Placement Policy + Anchor-Bag Co-Construction + Storage Gate."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backpack_v2 import COLS, ROTATIONS, ROWS
from backpack_v2.board_ops import (
    FULL_BOARD_MASK,
    PlacementCand,
    extract_inventory_parts,
    get_placement_table,
    is_valid_layout_fast,
    item_aff_masks,
    item_occ_mask,
    item_placement_priority,
    pack_bags_contiguous,
    pack_bags_cpsat,
    strip_for_entry,
)
from backpack_v2.semantics import (
    D_ITEM_CAT,
    D_ITEM_CONT,
    D_ITEM_FEAT,
    D_ITEM_PARAMS,
    D_ITEM_ROLES,
    D_ITEM_STACKS,
    ItemSpec,
    STAR_COLORS,
    SemanticCatalog,
    get_catalog,
)
from backpack_v2.surrogate import pick_device

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "output" / "backpack_v2" / "checkpoints"

D_CAND_FEAT = 54
D_CTX_FEAT = 72
D_PLACED_TOKEN = D_ITEM_FEAT + 4
_OFF_ROLES = D_ITEM_CONT + D_ITEM_CAT + D_ITEM_STACKS + D_ITEM_PARAMS
_NO_RIGHT1_MASK = 0b011111111_011111111_011111111_011111111_011111111_011111111_011111111
_NO_RIGHT2_MASK = 0b001111111_001111111_001111111_001111111_001111111_001111111_001111111


def _count_free_neighbors(free_mask: int) -> int:
    """Count orthogonal adjacent free pairs (higher = less fragmented empty space)."""
    no_right_col = free_mask & _NO_RIGHT1_MASK
    horiz = (no_right_col & (free_mask >> 1)).bit_count()
    vert = (free_mask & (free_mask >> COLS)).bit_count()
    return horiz + vert


def _count_2x2_slots(free_mask: int) -> int:
    """Count valid 2x2 empty squares inside free_mask (O(1) bit ops)."""
    h2 = free_mask & _NO_RIGHT1_MASK & (free_mask >> 1)
    return (h2 & (h2 >> COLS)).bit_count()


def _count_3line_slots(free_mask: int) -> int:
    """Count valid 1x3 or 3x1 empty lines inside free_mask (O(1) bit ops)."""
    h3 = (free_mask & _NO_RIGHT2_MASK & (free_mask >> 1) & (free_mask >> 2)).bit_count()
    v3 = (free_mask & (free_mask >> COLS) & (free_mask >> (2 * COLS))).bit_count()
    return h3 + v3


class BoardStateTracker:
    """Fast 63-bit bitmask tracker during sequential bag/item construction."""

    def __init__(self, state: dict, cat: Optional[SemanticCatalog] = None):
        self.state = state
        self.cat = cat or get_catalog()
        self.tbl = get_placement_table()
        self.rnd = float(state.get("round") or 1)
        mods = state.get("class_modifiers") or {}
        self.regen = float(mods.get("stamina_regen", 1.0) or 1.0)
        self.bag_mask = 0
        self.item_mask = 0
        self.placed_bags: List[Tuple[dict, ItemSpec, int, float, float]] = []  # (entry, spec, occ_mask, cr, cc)
        self.placed_items: List[Tuple[dict, ItemSpec, int, Tuple[int, int, int, int], bool]] = []
        self.storage: List[dict] = []
        self.total_sps = 0.0
        self.total_dps = 0.0
        # Open star masks waiting for targets: list of (src_idx, src_spec, color, star_mask)
        self.open_stars: List[Tuple[int, ItemSpec, int, int]] = []
        self.star_cell_mask = 0
        # Mechanism tracking masks (v3)
        self.powered_lightning_mask = 0
        self.engineer_box_mask = 0
        self.has_bag_of_stones = False
        self.has_deck_placed = False
        self.card_chain_tails = 0
        self.card_chain_len = 0
        self.unpowered_relays = 0
        self.powered_emitters = 0
        # Empty-star / first-only / token tracking (v4)
        self.empty_protected_masks: List[Tuple[int, float]] = []
        self.first_star_filled: set = set()
        self.placed_tokens: List[Tuple[int, float, float, float, float]] = []  # (sp_idx, cr/6, cc/8, stars/8, rec_w/3)

    def add_bag(self, entry: dict, cand: PlacementCand) -> None:
        sp = self.cat.spec_of(entry["id"])
        pe = {**strip_for_entry(entry, keep_placement=False), "at": [cand.r, cand.c], "r": cand.rot_deg}
        self.placed_bags.append((pe, sp, cand.occ_mask, cand.center_r, cand.center_c))
        self.bag_mask |= cand.occ_mask
        if sp.is_engineer_box:
            self.engineer_box_mask |= cand.occ_mask

    def _recompute_mech_masks(self) -> None:
        """Keep powered charge beam, relay status, and active Deck->Card tail mask exact."""
        pw_mask = 0
        eb_cnt = 0
        for _, sp, om, am, _ in self.placed_items:
            if sp.is_charge_source:
                pw_mask |= am[3]
                eb_cnt += 1
        # Propagate across placed Charge Splitters
        changed = True
        powered_relays = set()
        while changed:
            changed = False
            for idx, (_, sp, om, am, _) in enumerate(self.placed_items):
                if sp.is_charge_relay and idx not in powered_relays and (om & pw_mask) != 0:
                    powered_relays.add(idx)
                    pw_mask |= am[3]
                    eb_cnt += 1
                    changed = True
        self.powered_lightning_mask = pw_mask
        self.powered_emitters = eb_cnt
        self.unpowered_relays = sum(
            1 for idx, (_, sp, _, _, _) in enumerate(self.placed_items)
            if sp.is_charge_relay and idx not in powered_relays
        )

        # Follow exact Deck -> Card -> ... chain from placed items
        self.has_deck_placed = any(sp.is_deck for _, sp, _, _, _ in self.placed_items)
        self.has_bag_of_stones = any(sp.is_bag_of_stones for _, sp, _, _, _ in self.placed_items)
        tails = 0
        max_len = 0
        if self.has_deck_placed:
            for d_idx, (_, dsp, _, dam, _) in enumerate(self.placed_items):
                if not dsp.is_deck:
                    continue
                cur_star = dam[0]
                seen = set()
                clen = 0
                while cur_star:
                    nxt = None
                    for c_idx, (_, csp, com, cam, _) in enumerate(self.placed_items):
                        if c_idx != d_idx and c_idx not in seen and csp.is_card and (com & cur_star) != 0:
                            nxt = (c_idx, cam[0])
                            break
                    if nxt is None:
                        if (cur_star & self.item_mask) == 0:
                            tails |= cur_star
                        break
                    seen.add(nxt[0])
                    clen += 1
                    cur_star = nxt[1]
                max_len = max(max_len, clen)
        self.card_chain_tails = tails
        self.card_chain_len = max_len

    def add_item(self, entry: dict, cand: PlacementCand) -> None:
        sp = self.cat.spec_of(entry["id"])
        crafted = bool(entry.get("crafted", False) or bool(entry.get("effects")))
        pe = {**strip_for_entry(entry, keep_placement=False), "at": [cand.r, cand.c], "r": cand.rot_deg}
        idx = len(self.placed_items)
        self.placed_items.append((pe, sp, cand.occ_mask, cand.aff_masks, crafted))
        self.item_mask |= cand.occ_mask
        spd = 1.0
        for _, bsp, bm, _, _ in self.placed_bags:
            if (bm & cand.occ_mask) != 0 and self.cat.bag_compatible(bsp.idx, sp.idx):
                spd += bsp.bag_speed_bonus
        self.total_sps += sp.sps * spd
        self.total_dps += sp.dps * spd
        for ci in STAR_COLORS:
            if cand.aff_masks[ci]:
                self.open_stars.append((idx, sp, ci, cand.aff_masks[ci]))
                self.star_cell_mask |= cand.aff_masks[ci]
        # Track empty-star protection masks (for any item with affects_empty[ci])
        n_es = sum(len(sp.aff_cells[0][ci]) for ci in STAR_COLORS if sp.affects_empty[ci])
        if n_es > 0:
            ew = min(2.4, 7.0 / max(3.0, float(n_es)))
            for ci in STAR_COLORS:
                if sp.affects_empty[ci] and cand.aff_masks[ci]:
                    self.empty_protected_masks.append((cand.aff_masks[ci] & self.bag_mask, ew))
        # Track only_first_star saturation
        if sp.only_first_star:
            for ci in STAR_COLORS:
                pm = cand.aff_masks[ci]
                if not pm:
                    continue
                for q_idx, (_, q_sp, q_om, _, q_cr) in enumerate(self.placed_items[:-1]):
                    if (pm & q_om) != 0 and self.cat.star_compatible(sp.idx, q_sp.idx, ci, q_cr):
                        self.first_star_filled.add((idx, ci))
                        break
        for p_idx, (_, p_sp, _, p_am, _) in enumerate(self.placed_items[:-1]):
            if p_sp.only_first_star:
                for ci in STAR_COLORS:
                    if (p_am[ci] & cand.occ_mask) != 0 and self.cat.star_compatible(p_sp.idx, sp.idx, ci, crafted):
                        self.first_star_filled.add((p_idx, ci))
        self.placed_tokens.append((
            sp.idx,
            cand.center_r / 6.0,
            cand.center_c / 8.0,
            float(sp.star_out_total) / 8.0,
            sp.recipient_weight / 3.0,
        ))
        self._recompute_mech_masks()

    def add_storage(self, entry: dict) -> None:
        self.storage.append(strip_for_entry(entry, keep_placement=False))

    def context_vector(self, remaining_items: Sequence[dict] | int) -> np.ndarray:
        """Encode global board state, placed mechanism status, and remaining inventory summary."""
        v = np.zeros(D_CTX_FEAT, dtype=np.float32)
        if isinstance(remaining_items, int):
            rem_list: Sequence[dict] = ()
            rem_count = remaining_items
        else:
            rem_list = remaining_items
            rem_count = len(rem_list)

        v[0] = self.rnd / 18.0
        v[1] = float(self.bag_mask.bit_count()) / 63.0
        v[2] = float(self.item_mask.bit_count()) / max(1.0, float(self.bag_mask.bit_count()))
        v[3] = float(len(self.placed_bags)) / 16.0
        v[4] = float(len(self.placed_items)) / 30.0
        v[5] = float(len(self.storage)) / 10.0
        v[6] = float(rem_count) / 30.0
        v[7] = self.total_sps / max(0.2, self.regen)
        v[8] = self.total_dps / 30.0
        v[9] = self.regen / 3.0
        free_bag = self.bag_mask & ~self.item_mask
        v[10] = float(free_bag.bit_count()) / 63.0
        v[11] = float(_count_free_neighbors(free_bag)) / 100.0

        # Placed mechanism summary (12..17)
        v[12] = float(self.powered_emitters) / 6.0
        v[13] = float(self.unpowered_relays) / 4.0
        v[14] = float(self.card_chain_len) / 8.0
        open_scarce = sum(
            1.0 for _, psp, _, sm in self.open_stars
            if psp.star_out_total <= 5 and (sm & free_bag) != 0
        )
        v[15] = float(open_scarce) / 8.0
        v[16] = float(self.engineer_box_mask.bit_count()) / 9.0
        v[17] = float(self.has_bag_of_stones)

        # Remaining unplaced inventory cues + pooled item features (18..71)
        if rem_list:
            rem_specs = [self.cat.spec_of(e.get("id") or e.get("key") or "") for e in rem_list]
            v[18] = float(sum(1 for rsp in rem_specs if rsp.is_card)) / 8.0
            v[19] = float(sum(1 for rsp in rem_specs if rsp.is_charge_source)) / 6.0
            v[20] = float(sum(1 for rsp in rem_specs if rsp.is_charge_relay)) / 4.0
            v[21] = float(sum(1 for rsp in rem_specs if rsp.reacts_to_charge)) / 6.0
            v[22] = float(sum(1 for rsp in rem_specs if rsp.is_stone_tag)) / 4.0
            v[23] = float(sum(1 for rsp in rem_specs if rsp.recipient_weight >= 1.4)) / 6.0
            v[24] = float(sum(1 for rsp in rem_specs if rsp.requires_star_target)) / 4.0
            v[25] = float(max(rsp.recipient_weight for rsp in rem_specs)) / 3.0
            feat_mat = np.stack([rsp.feat for rsp in rem_specs], axis=0)
            mean_f = feat_mat.mean(axis=0)
            v[26:38] = mean_f[:12]
            v[38:64] = mean_f[_OFF_ROLES : _OFF_ROLES + 26]
            v[64] = float(sum(1 for rsp in rem_specs if any(rsp.affects_empty))) / 4.0
            v[65] = float(sum(1 for rsp in rem_specs if rsp.only_first_star)) / 4.0
            v[66] = float(sum(1 for rsp in rem_specs if rsp.has_combat_start_only)) / 4.0
            v[67] = float(sum(1 for rsp in rem_specs if rsp.grants_duration_or_invuln)) / 4.0
            v[68] = float(max(len(rsp.occ_cells[0]) for rsp in rem_specs)) / 6.0
            v[69] = float(np.mean([rsp.expected_act_rate for rsp in rem_specs])) / 12.0
        v[70] = float(len(self.empty_protected_masks)) / 6.0
        v[71] = float(sum(1 for _, sp_p, _, _, _ in self.placed_items if sp_p.only_first_star)) / 4.0
        return v

    def placed_token_matrix(self) -> np.ndarray:
        """Return (P, D_PLACED_TOKEN) features for already-placed items on the board."""
        if not self.placed_tokens:
            return np.zeros((0, D_PLACED_TOKEN), dtype=np.float32)
        out = np.empty((len(self.placed_tokens), D_PLACED_TOKEN), dtype=np.float32)
        for i, (sp_idx, cr, cc, st, rw) in enumerate(self.placed_tokens):
            out[i, :D_ITEM_FEAT] = self.cat.item_feats[sp_idx]
            out[i, D_ITEM_FEAT] = cr
            out[i, D_ITEM_FEAT + 1] = cc
            out[i, D_ITEM_FEAT + 2] = st
            out[i, D_ITEM_FEAT + 3] = rw
        return out

    def remaining_token_matrix(self, remaining_items: Sequence[dict]) -> np.ndarray:
        """Return (R, D_ITEM_FEAT) features for remaining unplaced inventory items."""
        if not remaining_items:
            return np.zeros((0, D_ITEM_FEAT), dtype=np.float32)
        return np.stack(
            [self.cat.spec_of(e.get("id") or e.get("key") or "").feat for e in remaining_items],
            axis=0,
        ).astype(np.float32)

    def bag_candidate_features(
        self,
        sp: ItemSpec,
        cands: Sequence[PlacementCand],
        anchor_items: Sequence[Tuple[ItemSpec, int]],
    ) -> np.ndarray:
        """Compute exact candidate geometry features for placing a bag."""
        feats = np.zeros((len(cands), D_CAND_FEAT), dtype=np.float32)
        free_before = self.bag_mask
        adj_before = _count_free_neighbors(free_before)
        cur_cr = sum(x[3] for x in self.placed_bags) / max(1, len(self.placed_bags)) if self.placed_bags else 3.0
        cur_cc = sum(x[4] for x in self.placed_bags) / max(1, len(self.placed_bags)) if self.placed_bags else 4.0

        for idx, cd in enumerate(cands):
            om = cd.occ_mask
            new_bag = free_before | om
            adj_after = _count_free_neighbors(new_bag)
            # Edge touches with existing bags
            up = (om >> COLS) & free_before
            dn = ((om << COLS) & FULL_BOARD_MASK) & free_before
            no_l = om & 0b111111110_111111110_111111110_111111110_111111110_111111110_111111110
            no_r = om & 0b011111111_011111111_011111111_011111111_011111111_011111111_011111111
            lf = (no_l >> 1) & free_before
            rt = (no_r << 1) & free_before
            touch = up.bit_count() + dn.bit_count() + lf.bit_count() + rt.bit_count()

            feats[idx, 0] = 1.0  # is_bag_action
            feats[idx, 1] = float(cd.r) / 6.0
            feats[idx, 2] = float(cd.c) / 8.0
            feats[idx, 3 + cd.rot_idx] = 1.0
            feats[idx, 7] = float(touch) / 8.0
            feats[idx, 8] = float(adj_after - adj_before) / 10.0
            feats[idx, 9] = -((cd.center_r - 3.0) ** 2 + (cd.center_c - 4.0) ** 2) / 20.0
            feats[idx, 10] = -((cd.center_r - cur_cr) ** 2 + (cd.center_c - cur_cc) ** 2) / 20.0
            # Center bonus for Fanny Pack / special perk bags (so fast weapons/items can straddle them!)
            if sp.bag_speed_bonus > 0:
                feats[idx, 11] = sp.bag_speed_bonus * 10.0
                # Check if adjacent to another Fanny Pack (creates multi-Fanny straddle bridge!)
                fanny_adj = sum(
                    1
                    for _, bsp, bm, br, bc in self.placed_bags
                    if bsp.bag_speed_bonus > 0 and (abs(cd.center_r - br) + abs(cd.center_c - bc)) <= 2.5
                )
                feats[idx, 12] = float(fanny_adj) / 3.0
            # Anchor overlap potential
            anc_compat = sum(
                1.0 for asp, amask in anchor_items
                if (amask & om) != 0 and self.cat.bag_compatible(sp.idx, asp.idx)
            )
            feats[idx, 13] = anc_compat / 4.0
        return feats

    def item_candidate_features(
        self,
        entry: dict,
        sp: ItemSpec,
        cands: Sequence[PlacementCand],
        remaining_after: Sequence[dict] = (),
    ) -> np.ndarray:
        """Compute exact bitmask compatibility, star-value priority, chain/circuit cues, and STORAGE row."""
        n = len(cands)
        # Extra row at end (index n) represents placing item into STORAGE
        feats = np.zeros((n + 1, D_CAND_FEAT), dtype=np.float32)
        crafted = bool(entry.get("crafted", False) or bool(entry.get("effects")))
        free_before = self.bag_mask & ~self.item_mask
        adj_before = _count_free_neighbors(free_before)

        rem_specs = [self.cat.spec_of(e.get("id") or e.get("key") or "") for e in remaining_after]
        waiting_high = sum(1 for rsp in rem_specs if rsp.recipient_weight >= 1.35)
        waiting_stones = sum(1 for rsp in rem_specs if rsp.is_stone_tag)
        waiting_emitters = sum(1 for rsp in rem_specs if rsp.is_charge_source or rsp.is_charge_relay)
        waiting_cards = any(rsp.is_card for rsp in rem_specs)
        waiting_weapons = any(rsp.can_be_empowered and rsp.dps > 0 for rsp in rem_specs)
        needs_2x2 = any(len(rsp.occ_cells[0]) >= 4 for rsp in rem_specs)
        needs_3line = any(len(rsp.occ_cells[0]) >= 3 for rsp in rem_specs)
        slots_2x2_before = _count_2x2_slots(free_before) if needs_2x2 else 0
        slots_3l_before = _count_3line_slots(free_before) if needs_3line else 0
        n_empty_sp = sum(len(sp.aff_cells[0][ci]) for ci in STAR_COLORS if sp.affects_empty[ci])
        sp_empty_w = min(2.4, 7.0 / max(3.0, float(n_empty_sp))) if n_empty_sp > 0 else 0.0

        # Precompute unpowered relay masks among placed items
        unpowered_relay_idx = {
            p_idx for p_idx, (_, p_sp, p_om, _, _) in enumerate(self.placed_items)
            if p_sp.is_charge_relay and (p_om & self.powered_lightning_mask) == 0
        }

        for idx, cd in enumerate(cands):
            om = cd.occ_mask
            free_after = free_before & ~om
            adj_after = _count_free_neighbors(free_after)

            # 1. Bag perks & Engineer Box containment
            compat_bags = 0
            speed_gain = 0.0
            block_bag = 0
            in_eb = 0.0
            eb_hog_pen = 0.0
            for _, bsp, bm, _, _ in self.placed_bags:
                if (bm & om) != 0 and self.cat.bag_compatible(bsp.idx, sp.idx):
                    compat_bags += 1
                    speed_gain += bsp.bag_speed_bonus
                    if bsp.bag_block_bonus > 0:
                        block_bag += 1
                    if bsp.is_engineer_box and (sp.is_charge_source or sp.is_charge_relay):
                        in_eb = 1.0
                elif bsp.is_engineer_box and (bm & om) != 0 and waiting_emitters > 0:
                    if not (sp.is_charge_source or sp.is_charge_relay):
                        eb_hog_pen = 1.0

            # 2. Outgoing stars hitting already-placed items (weighted + mechanism-aware)
            out_compat_hits = 0
            out_compat_cells = 0
            out_incompat_hits = 0
            out_oob_or_empty = 0
            w_out_syn = 0.0
            powers_load = 0.0
            bag_stone_link = 0.0
            amp_carry_hit = 0.0
            pot_chain = 0.0
            empty_star_gain = 0.0
            first_only_red = 0.0
            trig_flow = 0.0
            cs_qual = 0.0
            dur_match = 0.0
            is_unpowered_self = sp.is_charge_relay and ((om & self.powered_lightning_mask) == 0)

            for ci in STAR_COLORS:
                sm = cd.aff_masks[ci]
                if not sm:
                    continue
                if sp.affects_empty[ci]:
                    empty_star_gain += sp_empty_w * float((sm & free_after).bit_count())
                hits_c = 0
                for _, p_sp, p_om, _, p_cr in self.placed_items:
                    ov = (sm & p_om).bit_count()
                    if ov:
                        if self.cat.star_compatible(sp.idx, p_sp.idx, ci, p_cr):
                            if sp.is_card:
                                # Non-deck card outgoing edges are only real when extended from Deck
                                continue
                            if sp.only_first_star and hits_c >= 1:
                                first_only_red += 1.0
                            hits_c += 1
                            out_compat_hits += 1
                            out_compat_cells += ov
                            w_p = p_sp.recipient_weight
                            if ci == 3:
                                if p_sp.is_charge_relay or p_sp.reacts_to_charge:
                                    w_p += 1.2
                                    powers_load += 1.0 if not is_unpowered_self else 0.25
                                elif p_sp.has_cooldown:
                                    powers_load += 0.4 if not is_unpowered_self else 0.1
                            if sp.is_bag_of_stones and p_sp.is_stone_tag:
                                w_p += 1.5
                                bag_stone_link += 1.0
                            if (sp.is_amp_source or sp.is_speed_source) and p_sp.recipient_weight >= 1.4:
                                amp_carry_hit += 1.0
                            if sp.is_potion and p_sp.is_potion:
                                pot_chain += 1.0
                            if sp.expected_act_rate > 0 and p_sp.expected_act_rate > 0:
                                trig_flow += math.log1p(min(sp.expected_act_rate, p_sp.expected_act_rate))
                            if sp.has_combat_start_only:
                                if p_sp.is_shop_econ_only:
                                    cs_qual -= 1.0
                                elif p_sp.expected_act_rate > 0 or p_sp.dps > 0:
                                    cs_qual += 0.6
                            if sp.grants_duration_or_invuln and (p_sp.dps > 0 or p_sp.grants_duration_or_invuln or p_sp.recipient_weight >= 1.2):
                                dur_match += 1.0
                            w_out_syn += w_p
                        else:
                            out_incompat_hits += 1
                out_oob_or_empty += (sm & free_after).bit_count()

            empty_star_blocked = 0.0
            if self.empty_protected_masks:
                for em_mask, em_w in self.empty_protected_masks:
                    bv = (om & em_mask).bit_count()
                    if bv:
                        empty_star_blocked += float(bv) * em_w

            # 3. Incoming stars + scarce star opportunity cost / waste checks
            in_compat_hits = 0
            in_compat_cells = 0
            wasted_open_stars = 0.0
            w_in_syn = 0.0
            steal_opp_cost = 0.0
            wait_conflict = 0.0
            powered_hits_me = 0.0

            for p_idx, p_sp, ci, sm in self.open_stars:
                ov = (sm & om).bit_count()
                if not ov:
                    continue
                p_unpowered = p_idx in unpowered_relay_idx
                if self.cat.star_compatible(p_sp.idx, sp.idx, ci, crafted):
                    if p_sp.is_card:
                        continue
                    in_compat_hits += 1
                    in_compat_cells += ov
                    if p_sp.only_first_star and (p_idx, ci) in self.first_star_filled:
                        first_only_red += 1.0
                    w_src = 0.6 + 0.5 * p_sp.recipient_weight
                    if p_unpowered:
                        w_src *= 0.25
                    if ci == 3 and not p_unpowered:
                        powered_hits_me += 1.0
                        if sp.is_charge_relay or sp.reacts_to_charge:
                            w_src += 1.8
                    if p_sp.is_bag_of_stones and sp.is_stone_tag:
                        w_src += 2.0
                        bag_stone_link += 1.0
                    if (p_sp.is_amp_source or p_sp.is_speed_source) and sp.recipient_weight >= 1.4:
                        amp_carry_hit += 1.0
                    if p_sp.is_potion and sp.is_potion:
                        pot_chain += 1.0
                    if p_sp.expected_act_rate > 0 and sp.expected_act_rate > 0:
                        trig_flow += math.log1p(min(p_sp.expected_act_rate, sp.expected_act_rate))
                    if p_sp.has_combat_start_only:
                        if sp.is_shop_econ_only:
                            cs_qual -= 1.2
                        elif sp.expected_act_rate > 0 or sp.dps > 0:
                            cs_qual += 0.6
                    if p_sp.grants_duration_or_invuln and (sp.dps > 0 or sp.recipient_weight >= 1.2):
                        dur_match += 1.0
                    w_in_syn += w_src
                    if (
                        sp.recipient_weight < 0.85
                        and p_sp.star_out_total <= 5
                        and (waiting_high > 0 or (p_sp.is_bag_of_stones and waiting_stones > 0))
                    ):
                        steal_opp_cost += 1.2
                        wait_conflict = 1.0
                else:
                    scarcity = min(2.5, 3.0 / max(1.0, float(p_sp.star_out_total)))
                    if p_sp.is_bag_of_stones or p_sp.requires_star_target or p_sp.is_charge_source or p_sp.is_charge_relay:
                        scarcity += 1.0
                    wasted_open_stars += float(ov) * scarcity
                    if p_sp.star_out_total <= 4 and (waiting_high > 0 or waiting_stones > 0):
                        wait_conflict = 1.0

            # Card chain & dependent item status
            card_ext = 0.0
            card_open = 0.0
            if sp.is_card:
                if (self.card_chain_tails & om) != 0:
                    card_ext = 1.0
                else:
                    card_ext = -1.0
                if (cd.aff_masks[0] & free_after) != 0:
                    card_open = 1.0
            elif sp.is_deck:
                if (cd.aff_masks[0] & free_after) != 0:
                    card_open = 1.0
                    if waiting_cards:
                        card_ext = 0.6
                else:
                    card_ext = -1.0

            dep_sat = 0.0
            if sp.requires_star_target:
                if out_compat_hits > 0:
                    dep_sat = 1.0
                elif (
                    sum((am & free_after).bit_count() for am in cd.aff_masks) > 0
                    and (waiting_high > 0 or waiting_weapons or waiting_stones > 0 or waiting_cards)
                ):
                    dep_sat = 0.35
                else:
                    dep_sat = -1.0

            unpowered_risk = float(sp.is_charge_relay and (om & self.powered_lightning_mask) == 0)
            fanny_hog = float(compat_bags > 0 and speed_gain > 0 and sp.cd <= 0.01 and sp.recipient_weight < 0.85 and waiting_high > 0)

            feats[idx, 0] = 0.0
            feats[idx, 1] = float(cd.r) / 6.0
            feats[idx, 2] = float(cd.c) / 8.0
            feats[idx, 3 + cd.rot_idx] = 1.0
            feats[idx, 7] = float(compat_bags) / 3.0
            feats[idx, 8] = float(compat_bags >= 2)
            feats[idx, 9] = speed_gain * 5.0 * (1.0 + sp.feat[2])
            feats[idx, 10] = float(out_compat_hits) / 4.0
            feats[idx, 11] = float(in_compat_hits) / 4.0
            feats[idx, 12] = float(out_compat_cells + in_compat_cells) / 8.0
            feats[idx, 13] = float(wasted_open_stars) / 4.0
            feats[idx, 14] = float(out_oob_or_empty) / 6.0
            feats[idx, 15] = float(out_incompat_hits) / 4.0
            feats[idx, 16] = float(adj_after - adj_before) / 10.0
            feats[idx, 17] = -((cd.center_r - 3.0) ** 2 + (cd.center_c - 4.0) ** 2) / 20.0
            feats[idx, 18] = float((om & ~self.star_cell_mask).bit_count()) / max(1.0, float(cd.n_cells))
            feats[idx, 19] = (self.total_sps + sp.sps * (1.0 + speed_gain)) / max(0.2, self.regen)
            feats[idx, 20] = float(block_bag > 0)
            # v3 mechanism candidate features (28..42)
            feats[idx, 28] = min(3.0, w_out_syn / 4.0)
            feats[idx, 29] = min(3.0, w_in_syn / 4.0)
            feats[idx, 30] = min(3.0, steal_opp_cost / 2.0)
            feats[idx, 31] = card_ext
            feats[idx, 32] = card_open
            feats[idx, 33] = min(2.0, powered_hits_me)
            feats[idx, 34] = min(2.0, powers_load)
            feats[idx, 35] = in_eb - eb_hog_pen
            feats[idx, 36] = dep_sat
            feats[idx, 37] = min(2.0, bag_stone_link)
            feats[idx, 38] = min(2.0, amp_carry_hit)
            feats[idx, 39] = unpowered_risk
            feats[idx, 40] = fanny_hog
            feats[idx, 41] = min(1.0, pot_chain)
            feats[idx, 42] = wait_conflict
            # v4 universal placement mechanics (44..52)
            feats[idx, 44] = min(3.0, empty_star_gain / 3.0)
            feats[idx, 45] = min(3.0, empty_star_blocked / 3.0)
            feats[idx, 46] = min(2.0, first_only_red)
            feats[idx, 47] = min(3.0, trig_flow / 3.0)
            feats[idx, 48] = float(np.clip(cs_qual, -2.0, 2.0))
            feats[idx, 49] = min(2.0, dur_match)
            runway_pen = 0.0
            if needs_2x2 and slots_2x2_before > 0 and _count_2x2_slots(free_after) == 0:
                runway_pen -= 1.0
            elif needs_3line and slots_3l_before > 0 and _count_3line_slots(free_after) == 0:
                runway_pen -= 0.7
            feats[idx, 50] = runway_pen
            feats[idx, 51] = float(len(entry.get("gems") or [])) / 3.0
            feats[idx, 52] = min(1.0, float(len(self.placed_items)) / 24.0)

        # Storage candidate features at index n
        is_dead_card_sto = float(sp.is_card and not self.has_deck_placed and not waiting_cards)
        feats[n, 21] = 1.0
        feats[n, 22] = sp.dps / 15.0
        feats[n, 23] = sp.sps
        feats[n, 24] = self.total_sps / max(0.2, self.regen)
        feats[n, 25] = float(self.item_mask.bit_count()) / max(1.0, float(self.bag_mask.bit_count()))
        feats[n, 26] = float(sum(sp.has_star_color)) / 4.0
        feats[n, 27] = float(not sp.mandatory_static)
        feats[n, 43] = is_dead_card_sto
        feats[n, 53] = float(sp.is_shop_econ_only and any(psp.has_combat_start_only for _, psp, _, _, _ in self.placed_items))
        return feats


class CandidatePolicyNet(nn.Module):
    """Set/Graph-Aware Candidate Policy Network for Anchor-Bag Co-Construction & Placement."""

    def __init__(self, n_catalog_items: int, d_hidden: int = 224):
        super().__init__()
        self.d_hidden = d_hidden
        self.has_set_attn = True
        self.item_emb = nn.Embedding(n_catalog_items, 32)
        self.item_ctx_enc = nn.Sequential(
            nn.Linear(32 + D_ITEM_FEAT + D_CTX_FEAT, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
        )
        self.placed_enc = nn.Sequential(
            nn.Linear(D_PLACED_TOKEN, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
        )
        self.rem_enc = nn.Sequential(
            nn.Linear(D_ITEM_FEAT, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
        )
        self.set_proj = nn.Linear(d_hidden * 2, d_hidden)
        self.cand_enc = nn.Sequential(
            nn.Linear(D_CAND_FEAT, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(d_hidden * 2, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.GELU(),
            nn.Linear(d_hidden // 2, 1),
        )

    def _attend_sets(
        self,
        ic: torch.Tensor,                      # (B, H)
        placed_feats: Optional[torch.Tensor],  # (B, P, D_PLACED_TOKEN)
        placed_mask: Optional[torch.Tensor],   # (B, P)
        rem_feats: Optional[torch.Tensor],     # (B, R, D_ITEM_FEAT)
        rem_mask: Optional[torch.Tensor],      # (B, R)
    ) -> torch.Tensor:
        if placed_feats is None and rem_feats is None:
            return ic
        bsz, h_dim = ic.shape
        scale = 1.0 / math.sqrt(float(h_dim))
        if placed_feats is not None and placed_feats.size(1) > 0:
            pe = self.placed_enc(placed_feats)
            logits_p = torch.einsum("bh,bph->bp", ic, pe) * scale
            if placed_mask is not None:
                logits_p = logits_p.masked_fill(~placed_mask, -1e4)
                has_p = placed_mask.any(dim=1, keepdim=True)
            else:
                has_p = torch.ones((bsz, 1), dtype=torch.bool, device=ic.device)
            w_p = F.softmax(logits_p, dim=-1) * has_p.to(ic.dtype)
            ctx_p = torch.einsum("bp,bph->bh", w_p, pe)
        else:
            ctx_p = torch.zeros_like(ic)
        if rem_feats is not None and rem_feats.size(1) > 0:
            re = self.rem_enc(rem_feats)
            logits_r = torch.einsum("bh,brh->br", ic, re) * scale
            if rem_mask is not None:
                logits_r = logits_r.masked_fill(~rem_mask, -1e4)
                has_r = rem_mask.any(dim=1, keepdim=True)
            else:
                has_r = torch.ones((bsz, 1), dtype=torch.bool, device=ic.device)
            w_r = F.softmax(logits_r, dim=-1) * has_r.to(ic.dtype)
            ctx_r = torch.einsum("br,brh->bh", w_r, re)
        else:
            ctx_r = torch.zeros_like(ic)
        return ic + self.set_proj(torch.cat([ctx_p, ctx_r], dim=-1))

    def score_candidates(
        self,
        item_idx: torch.Tensor,     # () scalar
        item_feat: torch.Tensor,    # (D_ITEM_FEAT,)
        ctx_feat: torch.Tensor,     # (D_CTX_FEAT,)
        cand_feats: torch.Tensor,   # (K, D_CAND_FEAT)
        placed_feats: Optional[torch.Tensor] = None,  # (P, D_PLACED_TOKEN)
        rem_feats: Optional[torch.Tensor] = None,     # (R, D_ITEM_FEAT)
    ) -> torch.Tensor:
        ic = self.item_ctx_enc(torch.cat([self.item_emb(item_idx), item_feat, ctx_feat], dim=-1))  # (H,)
        if placed_feats is not None or rem_feats is not None:
            pf = placed_feats.unsqueeze(0) if placed_feats is not None else None
            rf = rem_feats.unsqueeze(0) if rem_feats is not None else None
            ic = self._attend_sets(ic.unsqueeze(0), pf, None, rf, None).squeeze(0)
        ce = self.cand_enc(cand_feats)  # (K, H)
        ic_exp = ic.unsqueeze(0).expand(ce.size(0), -1)
        return self.head(torch.cat([ic_exp, ce], dim=-1)).squeeze(-1)  # (K,)

    def score_candidates_batched(
        self,
        item_idx: torch.Tensor,     # (B,)
        item_feat: torch.Tensor,    # (B, D_ITEM_FEAT)
        ctx_feat: torch.Tensor,     # (B, D_CTX_FEAT)
        cand_feats: torch.Tensor,   # (B, K, D_CAND_FEAT)
        cand_mask: torch.Tensor,    # (B, K) bool
        placed_feats: Optional[torch.Tensor] = None,
        placed_mask: Optional[torch.Tensor] = None,
        rem_feats: Optional[torch.Tensor] = None,
        rem_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ic = self.item_ctx_enc(torch.cat([self.item_emb(item_idx), item_feat, ctx_feat], dim=-1))  # (B, H)
        ic = self._attend_sets(ic, placed_feats, placed_mask, rem_feats, rem_mask)
        ce = self.cand_enc(cand_feats)  # (B, K, H)
        ic_exp = ic.unsqueeze(1).expand(-1, ce.size(1), -1)
        logits = self.head(torch.cat([ic_exp, ce], dim=-1)).squeeze(-1)  # (B, K)
        return logits.masked_fill(~cand_mask, -1e4)


def _heuristic_cand_scores(cand_feats: np.ndarray, is_bag: bool, can_store: bool) -> np.ndarray:
    """Mechanism-weighted semantic prior score preventing dead items, broken chains, and star stealing."""
    if is_bag:
        return (
            2.5 * cand_feats[:, 7]    # touches existing bags
            + 1.5 * cand_feats[:, 8]  # unfragmented free area
            + 0.8 * cand_feats[:, 9]  # central position
            + 0.6 * cand_feats[:, 10] # near bag cluster
            + 1.8 * cand_feats[:, 12] # Fanny pack bridging
            + 1.2 * cand_feats[:, 13] # anchor bag alignment
        )
    scores = (
        1.2 * cand_feats[:, 10]   # outgoing compatible hits
        + 1.2 * cand_feats[:, 11] # incoming compatible hits
        + 2.4 * cand_feats[:, 28] # recipient-weighted outgoing synergy!
        + 2.4 * cand_feats[:, 29] # source-weighted incoming synergy!
        + 0.5 * cand_feats[:, 12] # star cell overlap
        + 2.4 * cand_feats[:, 9]  # fanny pack effective speed gain
        + 1.2 * cand_feats[:, 8]  # multi-bag straddle
        + 0.7 * cand_feats[:, 7]  # compatible bag count
        - 2.2 * cand_feats[:, 13] # PENALTY for wasting open stars of placed items!
        - 2.4 * cand_feats[:, 30] # OPPORTUNITY COST penalty for low-val filler taking scarce hub star!
        + 4.0 * cand_feats[:, 31] # Deck -> Card chain extension (or -4.0 broken card!)
        + 1.4 * cand_feats[:, 32] # future Card/Deck chain corridor open
        + 2.8 * cand_feats[:, 33] # powered charge stream hitting relay/receiver!
        + 2.6 * cand_feats[:, 34] # emitter hitting Charge Splitter / Coil / Resistor!
        + 3.5 * cand_feats[:, 35] # inside Engineer Box (or -3.5 hogging EB!)
        + 3.0 * cand_feats[:, 36] # dependent item target satisfaction (+3 / -3 dead)
        + 2.8 * cand_feats[:, 37] # Bag of Stones <-> Stone synergy!
        + 2.0 * cand_feats[:, 38] # amp/speed hitting high-value carry (e.g. Birb -> Snowmaster)
        - 1.8 * cand_feats[:, 39] # unpowered Charge Splitter warning
        - 1.5 * cand_feats[:, 40] # passive filler hogging Fanny Pack
        + 1.4 * cand_feats[:, 41] # Potion vertical chain
        - 1.2 * cand_feats[:, 42] # waiting carry conflict
        + 2.2 * cand_feats[:, 44] # v4 empty-star active gain
        - 3.4 * cand_feats[:, 45] # v4 empty-star destroyed penalty
        - 2.2 * cand_feats[:, 46] # v4 redundant only_first_star warning
        + 1.8 * cand_feats[:, 47] # v4 trigger-flow frequency product
        + 2.4 * cand_feats[:, 48] # v4 combat-start quality (repel shop econ)
        + 1.4 * cand_feats[:, 49] # v4 duration/invuln match
        + 1.6 * cand_feats[:, 50] # v4 preserve 2x2 / 3-line future bag runway
        + 0.5 * cand_feats[:, 16] # preserve unfragmented free space
        + 0.3 * cand_feats[:, 14] # future open star cells inside bag
        + 0.3 * cand_feats[:, 18] # avoid stepping on open stars if not needed
    )
    if can_store:
        scores[-1] = -3.6 + max(0.0, cand_feats[-1, 24] - 1.35) * 4.0 + 2.8 * cand_feats[-1, 43] + 1.2 * cand_feats[-1, 53]
    else:
        scores[-1] = -1e6
    return scores


def construct_layout_policy(
    state: dict,
    rng: random.Random,
    *,
    policy_net: Optional[CandidatePolicyNet] = None,
    device: Optional[torch.device] = None,
    temperature: float = 0.6,
    anchor_first: bool = True,
    prepacked_bags: Optional[Tuple[Sequence[dict], int]] = None,
    teacher: Optional[dict] = None,
    corrections: Optional[List[dict]] = None,
) -> Optional[dict]:
    """Build a complete valid schema-2 layout using Anchor-Bag Co-Construction + Candidate Policy."""
    cat = get_catalog()
    tbl = get_placement_table()
    bags, items = extract_inventory_parts(state, cat)
    tracker = BoardStateTracker(state, cat)
    targets = {}
    if teacher is not None:
        from backpack_ai.provenance import digest, unpositioned

        def identity(entry):
            return digest({k: v for k, v in unpositioned(entry).items() if k != "gems"})

        for entry in teacher.get("items", []) + teacher.get("storage", []):
            targets.setdefault(identity(entry), []).append(entry)

    def observe(entry, spec, legal, chosen, feats, remaining, can_store):
        if corrections is None or teacher is None:
            return
        options = targets.get(identity(entry), [])
        for target in list(options):
            if "at" in target:
                alternative = next((i for i, cand in enumerate(legal)
                                    if [cand.r, cand.c] == target["at"]
                                    and cand.rot_deg == target.get("r", 0)), None)
            else:
                alternative = len(legal) if can_store else None
            if alternative is not None:
                options.remove(target)
                if alternative != chosen:
                    corrections.append({
                        "item_idx": spec.idx,
                        "ctx_feat": tracker.context_vector(remaining),
                        "cand_feats": feats,
                        "placed_tokens": np.asarray(tracker.placed_tokens, dtype=np.float32) if tracker.placed_tokens else None,
                        "rem_idx": np.asarray([cat.spec_of(x["id"]).idx for x in remaining[1:]], dtype=np.int32) if len(remaining) > 1 else None,
                        "target": alternative,
                        "weight": 1.5,
                    })
                break

    has_bos = any(cat.spec_of(e["id"]).is_bag_of_stones for e in items)
    has_deck = any(cat.spec_of(e["id"]).is_deck for e in items)

    def _order_key(e: dict) -> tuple:
        sp = cat.spec_of(e["id"])
        pr = item_placement_priority(sp, has_bag_of_stones=has_bos)
        # Keep Cards right behind Deck of Cards when Deck is present so chain forms uninterrupted!
        if has_deck and sp.is_card:
            return (1, -1.5 - sp.recipient_weight, -len(sp.occ_cells[0]), rng.random() * 0.25)
        return (*pr, rng.random() * 0.35)

    items_ordered = sorted(items, key=_order_key)

    # Phase 1: Anchor-Bag Co-Construction (or fast reuse of prepacked bag tiling!)
    if prepacked_bags is not None:
        p_bags, _ = prepacked_bags
        bag_ok = False
        res = (list(p_bags), int(prepacked_bags[1]))
    else:
        bags_ordered = list(bags)
        perk_first_bags = rng.random() < 0.6
        bags_ordered.sort(
            key=lambda e: (
                -(1 if (perk_first_bags and (cat.spec_of(e["id"]).bag_speed_bonus > 0 or cat.spec_of(e["id"]).is_engineer_box)) else 0),
                -len(cat.spec_of(e["id"]).occ_cells[0]),
                -(1 if cat.spec_of(e["id"]).bag_speed_bonus > 0 else 0),
                rng.random() * 0.3,
            )
        )
        anchor_items_preview: List[Tuple[ItemSpec, int]] = []
        if anchor_first and items_ordered:
            top_sp = cat.spec_of(items_ordered[0]["id"])
            # Anchor top item near center so special bags surround it
            center_mask = 1 << (3 * COLS + 4)
            anchor_items_preview.append((top_sp, center_mask))

        # Try sequential bag placement; fallback to CP-SAT if tight corner packing fails
        bag_ok = True
        res = None
        for b_idx, b_entry in enumerate(bags_ordered):
            sp = cat.spec_of(b_entry["id"])
            legal = [c for c in tbl.get(sp.idx) if (c.occ_mask & tracker.bag_mask) == 0]
            if not legal:
                bag_ok = False
                break
            feats = tracker.bag_candidate_features(sp, legal, anchor_items_preview)
            scores = _heuristic_cand_scores(feats, is_bag=True, can_store=False)
            if policy_net is not None and device is not None:
                with torch.no_grad():
                    it_t = torch.tensor(sp.idx, dtype=torch.long, device=device)
                    if_t = torch.from_numpy(sp.feat).to(device)
                    cx_t = torch.from_numpy(tracker.context_vector(items_ordered)).to(device)
                    cf_t = torch.from_numpy(feats).to(device)
                    if getattr(policy_net, "has_set_attn", False):
                        rf_t = torch.from_numpy(tracker.remaining_token_matrix(items_ordered)).to(device)
                        sc_net = policy_net.score_candidates(it_t, if_t, cx_t, cf_t, rem_feats=rf_t)
                    else:
                        sc_net = policy_net.score_candidates(it_t, if_t, cx_t, cf_t)
                    scores = scores + sc_net.cpu().numpy()

            # Softmax sample with temperature
            if temperature <= 0.05:
                pick = int(np.argmax(scores))
            else:
                logits = (scores - np.max(scores)) / temperature
                probs = np.exp(np.clip(logits, -20.0, 0.0))
                probs /= probs.sum()
                pick = int(rng.choices(range(len(legal)), weights=probs.tolist(), k=1)[0])
            observe(b_entry, sp, legal, pick, feats, items_ordered, False)
            tracker.add_bag(b_entry, legal[pick])
        if not bag_ok:
            res = pack_bags_contiguous(bags_ordered, rng)
            if res is None:
                return None

    if not bag_ok:
        assert res is not None
        p_bags, b_mask = res
        tracker = BoardStateTracker(state, cat)
        for be in p_bags:
            bsp = cat.spec_of(be["id"])
            om = item_occ_mask(bsp, int(be["at"][0]), int(be["at"][1]), int(be.get("r", 0) or 0))
            am = item_aff_masks(bsp, int(be["at"][0]), int(be["at"][1]), int(be.get("r", 0) or 0))
            tracker.add_bag(
                be,
                PlacementCand(
                    r=int(be["at"][0]),
                    c=int(be["at"][1]),
                    rot_idx=(int(be.get("r", 0) or 0) // 90) % 4,
                    rot_deg=int(be.get("r", 0) or 0),
                    occ_mask=om,
                    aff_masks=am,
                    center_r=float(be["at"][0]),
                    center_c=float(be["at"][1]),
                    n_cells=len(bsp.occ_cells[0]),
                ),
            )

    # Phase 2: Sequential Item Placement + Storage Gate
    for idx_i, entry in enumerate(items_ordered):
        sp = cat.spec_of(entry["id"])
        legal = [
            c for c in tbl.get(sp.idx)
            if (c.occ_mask & tracker.item_mask) == 0
            and (c.occ_mask & tracker.bag_mask) == c.occ_mask
        ]
        can_store = not sp.mandatory_static
        if not legal:
            if not can_store:
                return None
            tracker.add_storage(entry)
            continue

        feats = tracker.item_candidate_features(entry, sp, legal, remaining_after=items_ordered[idx_i + 1 :])
        scores = _heuristic_cand_scores(feats, is_bag=False, can_store=can_store)
        if policy_net is not None and device is not None:
            with torch.no_grad():
                it_t = torch.tensor(sp.idx, dtype=torch.long, device=device)
                if_t = torch.from_numpy(sp.feat).to(device)
                cx_t = torch.from_numpy(tracker.context_vector(items_ordered[idx_i:])).to(device)
                cf_t = torch.from_numpy(feats).to(device)
                if getattr(policy_net, "has_set_attn", False):
                    pf_t = torch.from_numpy(tracker.placed_token_matrix()).to(device)
                    rf_t = torch.from_numpy(tracker.remaining_token_matrix(items_ordered[idx_i + 1 :])).to(device)
                    sc_net = policy_net.score_candidates(it_t, if_t, cx_t, cf_t, placed_feats=pf_t, rem_feats=rf_t)
                else:
                    sc_net = policy_net.score_candidates(it_t, if_t, cx_t, cf_t)
                scores = scores + sc_net.cpu().numpy()

        if not can_store:
            scores[-1] = -1e9
        if temperature <= 0.05:
            pick = int(np.argmax(scores))
        else:
            logits = (scores - np.max(scores)) / temperature
            probs = np.exp(np.clip(logits, -20.0, 0.0))
            if not can_store:
                probs[-1] = 0.0
            s_prob = float(probs.sum())
            if s_prob <= 0:
                pick = int(np.argmax(scores[:-1]))
            else:
                probs /= s_prob
                pick = int(rng.choices(range(len(legal) + 1), weights=probs.tolist(), k=1)[0])

        observe(entry, sp, legal, pick, feats, items_ordered[idx_i:], can_store)
        if pick >= len(legal):
            tracker.add_storage(entry)
        else:
            tracker.add_item(entry, legal[pick])

    all_items = [b[0] for b in tracker.placed_bags] + [x[0] for x in tracker.placed_items]
    if not is_valid_layout_fast(all_items, tracker.storage, cat):
        return None
    return {
        **state,
        "items": all_items,
        "storage": tracker.storage,
    }


def collect_trajectory_steps(
    board: dict,
    cat: Optional[SemanticCatalog] = None,
    *,
    rng: Optional[random.Random] = None,
    order_noise: float = 0.0,
    bag_perk_first: bool = False,
) -> List[dict]:
    """Decompose a winning/master schema-2 layout into candidate-ranking supervision steps."""
    cat = cat or get_catalog()
    tbl = get_placement_table()
    bags = []
    non_bags = []
    for e in board.get("items") or []:
        if e.get("storage") or "at" not in e:
            continue
        sp = cat.spec_of(e["id"])
        if sp.is_bag:
            bags.append(strip_for_entry(e, keep_placement=True))
        else:
            non_bags.append(strip_for_entry(e, keep_placement=True))
    storage = [strip_for_entry(e, keep_placement=False) for e in (board.get("storage") or [])]

    # Order bags (matching construct_layout_policy's size-first vs perk-first distribution) & items
    bags.sort(
        key=lambda e: (
            -(1 if (bag_perk_first and (cat.spec_of(e["id"]).bag_speed_bonus > 0 or cat.spec_of(e["id"]).is_engineer_box)) else 0),
            -len(cat.spec_of(e["id"]).occ_cells[0]),
            e["at"][0],
            e["at"][1],
        )
    )

    # Follow any Deck -> Card -> Card chain inside teacher board so imitation sees ordered chain steps
    chain_rank: Dict[int, int] = {}
    has_bos = any(cat.spec_of(e["id"]).is_bag_of_stones for e in non_bags)
    has_deck = any(cat.spec_of(e["id"]).is_deck for e in non_bags)
    if has_deck:
        nb_occ = [
            item_occ_mask(cat.spec_of(e["id"]), int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))
            for e in non_bags
        ]
        nb_aff = [
            item_aff_masks(cat.spec_of(e["id"]), int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))[0]
            for e in non_bags
        ]
        for di, de in enumerate(non_bags):
            if cat.spec_of(de["id"]).is_deck:
                cur_star = nb_aff[di]
                pos = 0
                while cur_star:
                    nxt = next(
                        (ci for ci, ce in enumerate(non_bags)
                         if ci not in chain_rank and cat.spec_of(ce["id"]).is_card and (nb_occ[ci] & cur_star) != 0),
                        None,
                    )
                    if nxt is None:
                        break
                    chain_rank[nxt] = pos
                    pos += 1
                    cur_star = nb_aff[nxt]

    nb_indexed = list(enumerate(non_bags))

    def _teacher_key(pair: Tuple[int, dict]) -> tuple:
        orig_i, e = pair
        sp = cat.spec_of(e["id"])
        pr = item_placement_priority(sp, has_bag_of_stones=has_bos)
        jit = (rng.uniform(-order_noise, order_noise) if (rng is not None and order_noise > 0.0) else 0.0)
        if has_deck and sp.is_card:
            cr = chain_rank.get(orig_i, 999)
            return (1, -1.6 + 0.01 * cr, -len(sp.occ_cells[0]), e["at"][0], e["at"][1])
        return (pr[0], pr[1] + jit, pr[2], e["at"][0], e["at"][1])

    nb_indexed.sort(key=_teacher_key)
    non_bags = [e for _, e in nb_indexed]

    tracker = BoardStateTracker(board, cat)
    steps: List[dict] = []
    all_rem_items = non_bags + storage

    for b_idx, be in enumerate(bags):
        sp = cat.spec_of(be["id"])
        legal = [c for c in tbl.get(sp.idx) if (c.occ_mask & tracker.bag_mask) == 0]
        if len(legal) < 2:
            if legal:
                tracker.add_bag(be, legal[0])
            continue
        target_r, target_c, target_rot = int(be["at"][0]), int(be["at"][1]), int(be.get("r", 0) or 0) % 360
        target_mask = item_occ_mask(sp, target_r, target_c, target_rot)
        target_idx = next((i for i, cd in enumerate(legal) if cd.occ_mask == target_mask and cd.rot_deg == target_rot), None)
        if target_idx is None:
            target_idx = next((i for i, cd in enumerate(legal) if cd.occ_mask == target_mask), None)
        if target_idx is not None:
            feats = tracker.bag_candidate_features(sp, legal, ())
            steps.append({
                "item_idx": sp.idx,
                "ctx_feat": tracker.context_vector(all_rem_items),
                "cand_feats": feats,
                "target": target_idx,
            })
            tracker.add_bag(be, legal[target_idx])

    for i_idx, ie in enumerate(non_bags):
        sp = cat.spec_of(ie["id"])
        legal = [
            c for c in tbl.get(sp.idx)
            if (c.occ_mask & tracker.item_mask) == 0
            and (c.occ_mask & tracker.bag_mask) == c.occ_mask
        ]
        target_r, target_c, target_rot = int(ie["at"][0]), int(ie["at"][1]), int(ie.get("r", 0) or 0) % 360
        target_mask = item_occ_mask(sp, target_r, target_c, target_rot)
        target_idx = next((i for i, cd in enumerate(legal) if cd.occ_mask == target_mask and cd.rot_deg == target_rot), None)
        if target_idx is None:
            target_idx = next((i for i, cd in enumerate(legal) if cd.occ_mask == target_mask), None)
        if target_idx is not None and len(legal) >= 1:
            rem_after = non_bags[i_idx + 1 :] + storage
            feats = tracker.item_candidate_features(ie, sp, legal, remaining_after=rem_after)
            steps.append({
                "item_idx": sp.idx,
                "ctx_feat": tracker.context_vector(non_bags[i_idx:] + storage),
                "cand_feats": feats,
                "placed_tokens": np.asarray(tracker.placed_tokens, dtype=np.float32) if tracker.placed_tokens else None,
                "rem_idx": np.asarray([cat.spec_of(x["id"]).idx for x in rem_after], dtype=np.int32) if rem_after else None,
                "target": target_idx,
            })
            tracker.add_item(ie, legal[target_idx])

    for s_idx, se in enumerate(storage):
        sp = cat.spec_of(se["id"])
        if sp.mandatory_static:
            continue
        legal = [
            c for c in tbl.get(sp.idx)
            if (c.occ_mask & tracker.item_mask) == 0
            and (c.occ_mask & tracker.bag_mask) == c.occ_mask
        ]
        if legal:
            rem_s = storage[s_idx + 1 :]
            feats = tracker.item_candidate_features(se, sp, legal, remaining_after=rem_s)
            steps.append({
                "item_idx": sp.idx,
                "ctx_feat": tracker.context_vector(storage[s_idx:]),
                "cand_feats": feats,
                "placed_tokens": np.asarray(tracker.placed_tokens, dtype=np.float32) if tracker.placed_tokens else None,
                "rem_idx": np.asarray([cat.spec_of(x["id"]).idx for x in rem_s], dtype=np.int32) if rem_s else None,
                "target": len(legal),  # STORAGE index
            })
            tracker.add_storage(se)

    return steps


def train_policy_imitation(
    boards: Sequence[dict],
    *,
    epochs: int = 8,
    lr: float = 5e-4,
    max_boards: int = 2500,
    seed: int = 42,
    init_ckpt: Optional[Path] = None,
    out_ckpt: Optional[Path] = None,
    correct_student: bool = False,
) -> Path:
    """Train CandidatePolicyNet via exact listwise cross-entropy over legal candidates."""
    cat = get_catalog()
    dev = pick_device()
    rng = random.Random(seed)
    torch.manual_seed(seed)

    sample = list(boards)
    rng.shuffle(sample)
    sample = sample[:max_boards]

    all_steps: List[dict] = []
    for b_idx, b in enumerate(sample):
        all_steps.extend(collect_trajectory_steps(b, cat, bag_perk_first=(b_idx % 3 == 1)))
        if int(b.get("round") or 1) >= 12 and (b_idx % 2 == 0):
            all_steps.extend(collect_trajectory_steps(b, cat, rng=rng, order_noise=0.45, bag_perk_first=True))

    d_hidden = 224
    model = CandidatePolicyNet(cat.n_items, d_hidden=d_hidden).to(dev)
    if init_ckpt and init_ckpt.exists():
        payload = torch.load(init_ckpt, map_location=dev, weights_only=False)
        if (
            int(payload.get("d_item_feat", 0)) == D_ITEM_FEAT
            and int(payload.get("d_ctx_feat", 0)) == D_CTX_FEAT
            and int(payload.get("d_cand_feat", 0)) == D_CAND_FEAT
            and int(payload.get("d_hidden", 0)) == d_hidden
            and bool(payload.get("has_set_attn", False)) == getattr(model, "has_set_attn", False)
        ):
            model.load_state_dict(payload["model_state"])

    if correct_student:
        model.eval()
        for board in sample:
            learner_input = {**board, "items": [strip_for_entry(item, keep_placement=False)
                                                for item in board["items"]]}
            extra = []
            construct_layout_policy(learner_input, rng, policy_net=model, device=dev, temperature=0.05,
                                    teacher=board, corrections=extra)
            all_steps.extend(extra)
        print(f"Distillation uses {sum('weight' in step for step in all_steps)} student correction steps.",
              flush=True)
    if not all_steps:
        raise ValueError("no legal policy training steps")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    bsz = 128
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(all_steps)
        tot_loss = 0.0
        tot_acc = 0
        for start in range(0, len(all_steps), bsz):
            batch = all_steps[start:start + bsz]
            b_len = len(batch)
            k_max = max(int(st["cand_feats"].shape[0]) for st in batch)
            p_max = max((int(st["placed_tokens"].shape[0]) if st.get("placed_tokens") is not None else 0) for st in batch)
            r_max = max((int(st["rem_idx"].shape[0]) if st.get("rem_idx") is not None else 0) for st in batch)
            d_cand = int(batch[0]["cand_feats"].shape[1])

            it_arr = np.empty((b_len,), dtype=np.int64)
            if_arr = np.empty((b_len, D_ITEM_FEAT), dtype=np.float32)
            cx_arr = np.empty((b_len, D_CTX_FEAT), dtype=np.float32)
            cf_arr = np.zeros((b_len, k_max, d_cand), dtype=np.float32)
            cm_arr = np.zeros((b_len, k_max), dtype=bool)
            pf_arr = np.zeros((b_len, max(1, p_max), D_PLACED_TOKEN), dtype=np.float32)
            pm_arr = np.zeros((b_len, max(1, p_max)), dtype=bool)
            rf_arr = np.zeros((b_len, max(1, r_max), D_ITEM_FEAT), dtype=np.float32)
            rm_arr = np.zeros((b_len, max(1, r_max)), dtype=bool)
            tgt_arr = np.empty((b_len,), dtype=np.int64)

            for bi, st in enumerate(batch):
                sp = cat.specs[st["item_idx"]]
                it_arr[bi] = sp.idx
                if_arr[bi] = sp.feat
                cx_arr[bi] = st["ctx_feat"]
                k_cur = int(st["cand_feats"].shape[0])
                cf_arr[bi, :k_cur] = st["cand_feats"]
                cm_arr[bi, :k_cur] = True
                pt = st.get("placed_tokens")
                if pt is not None and len(pt) > 0:
                    p_cur = len(pt)
                    p_idxs = pt[:, 0].astype(np.int64)
                    pf_arr[bi, :p_cur, :D_ITEM_FEAT] = cat.item_feats[p_idxs]
                    pf_arr[bi, :p_cur, D_ITEM_FEAT:] = pt[:, 1:]
                    pm_arr[bi, :p_cur] = True
                ri = st.get("rem_idx")
                if ri is not None and len(ri) > 0:
                    r_cur = len(ri)
                    rf_arr[bi, :r_cur] = cat.item_feats[ri]
                    rm_arr[bi, :r_cur] = True
                tgt_arr[bi] = int(st["target"])

            logits = model.score_candidates_batched(
                torch.from_numpy(it_arr).to(dev),
                torch.from_numpy(if_arr).to(dev),
                torch.from_numpy(cx_arr).to(dev),
                torch.from_numpy(cf_arr).to(dev),
                torch.from_numpy(cm_arr).to(dev),
                placed_feats=torch.from_numpy(pf_arr).to(dev) if p_max > 0 else None,
                placed_mask=torch.from_numpy(pm_arr).to(dev) if p_max > 0 else None,
                rem_feats=torch.from_numpy(rf_arr).to(dev) if r_max > 0 else None,
                rem_mask=torch.from_numpy(rm_arr).to(dev) if r_max > 0 else None,
            )
            targets = torch.from_numpy(tgt_arr).to(dev)
            loss_by_step = F.cross_entropy(logits, targets, reduction="none")
            weights = torch.as_tensor([step.get("weight", 1.0) for step in batch], device=dev)
            loss = (loss_by_step * weights).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tot_loss += float(loss.item()) * b_len
            tot_acc += int((logits.argmax(dim=-1) == targets).sum().item())
        sched.step()
        print(
            f"[policy ep {ep:02d}/{epochs}] steps={len(all_steps)} "
            f"ce={tot_loss/max(1, len(all_steps)):.4f} top1={tot_acc/max(1, len(all_steps)):.3f}",
            flush=True,
        )

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    path = out_ckpt or (CKPT_DIR / "policy_v4.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "n_items": cat.n_items,
            "d_hidden": d_hidden,
            "d_item_feat": D_ITEM_FEAT,
            "d_ctx_feat": D_CTX_FEAT,
            "d_cand_feat": D_CAND_FEAT,
            "has_set_attn": True,
        },
        path,
    )
    return path


def load_policy(ckpt_path: Optional[Path] = None, device: Optional[torch.device] = None) -> Tuple[Optional[CandidatePolicyNet], torch.device]:
    cat = get_catalog()
    dev = device or pick_device()
    path = ckpt_path
    if path is None:
        v4_p = CKPT_DIR / "policy_v4.pt"
        v3_p = CKPT_DIR / "policy_v3.pt"
        path = v4_p if v4_p.exists() else (v3_p if v3_p.exists() else (CKPT_DIR / "policy_v2.pt"))
    if not path.exists():
        return None, dev
    payload = torch.load(path, map_location=dev, weights_only=False)
    if (
        int(payload.get("d_item_feat", 100)) != D_ITEM_FEAT
        or int(payload.get("d_ctx_feat", 24)) != D_CTX_FEAT
        or int(payload.get("d_cand_feat", 28)) != D_CAND_FEAT
        or not bool(payload.get("has_set_attn", False))
    ):
        print(f"[policy] Skipping incompatible legacy checkpoint {path.name}; using v4 semantic prior.", flush=True)
        return None, dev
    model = CandidatePolicyNet(
        int(payload.get("n_items", cat.n_items)),
        d_hidden=int(payload.get("d_hidden", 224)),
    ).to(dev)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, dev
