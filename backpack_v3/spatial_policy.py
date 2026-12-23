"""SpatialPolicyNetV3: Zero-hardcoding 7x9 Spatial CNN + Causal/Straddle Placement & LNS Repair Policy.

Trained via Combat-Weighted Expert Iteration (AlphaZero ExIt):
- Iter 0: Combat-WR-weighted training across 1.1.10-evaluated train boards + R0 combat winners
  (NOT uniform human imitation: high-WR boards get exponentially higher weight, low-WR boards near 0).
- Iter 1+: Distilled strictly from AI search-discovered superhuman layouts that BEAT humans in v0.7.6!
- Handles BOTH bag placement (clustering perk bags for multi-bag straddling) AND non-bag item
  construction / LNS Destroy-and-Repair with zero hardcoded item names or archetype templates!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backpack_v3 import COLS, FULL_BOARD_MASK, OUTPUT_V3_DIR, ROWS
from backpack_v3.catalog import (
    D_ITEM_FEAT,
    ItemSpecV3,
    N_STAR_COLORS,
    PlacementCandV3,
    PlacementTableV3,
    UniversalCatalogV3,
    get_catalog_v3,
    get_placement_table_v3,
)
from backpack_v3.causal_probe import CAUSAL_CACHE_PATH, load_causal_physics
from backpack_v3.legality import is_valid_layout_v3, strip_entry_v3
from backpack_v3.search import _adj4, _bag_is_special, _extract_inventory
from backpack_v3.sim_backend import PackedOpponentCache, evaluate_candidates_batch, get_v3_simulator
from backpack_v3.splits import build_crn_schedule, load_train_pool, match_opponents_v3

C_POL_SPATIAL = 18
D_POL_CAND = 48
CKPT_V3_DIR = OUTPUT_V3_DIR / "checkpoints"

_NO_RIGHT1 = sum(1 << (r * COLS + c) for r in range(ROWS) for c in range(COLS - 1))
_NO_RIGHT2 = sum(1 << (r * COLS + c) for r in range(ROWS) for c in range(COLS - 2))


def _count_2x2(mask: int) -> int:
    h2 = mask & _NO_RIGHT1 & (mask >> 1)
    return (h2 & (h2 >> COLS)).bit_count()


def _count_3line(mask: int) -> int:
    h3 = mask & _NO_RIGHT2 & (mask >> 1) & (mask >> 2)
    v3 = mask & (mask >> COLS) & (mask >> (2 * COLS))
    return h3.bit_count() + v3.bit_count()


class _CausalTables:
    """Lazy-loaded black-box causal physics tables (zero hardcoding)."""
    _inst = None

    def __init__(self):
        if CAUSAL_CACHE_PATH.exists():
            cp = load_causal_physics(build_if_missing=False)
            self.c_star_hit = cp["c_star_hit"]      # (5, 519, 519)
            self.c_star_delta = np.clip(cp["c_star_delta"], -1.5, 2.5)
            self.c_bag_hit = cp["c_bag_hit"]        # (519, 519)
            self.c_bag_delta = np.clip(cp["c_bag_delta"], -1.0, 2.5)
            self.c_empty_pref = cp.get("c_star_empty_pref", np.zeros((5, 519), dtype=np.float32))
        else:
            self.c_star_hit = np.zeros((5, 519, 519), dtype=np.float32)
            self.c_star_delta = np.zeros((5, 519, 519), dtype=np.float32)
            self.c_bag_hit = np.zeros((519, 519), dtype=np.float32)
            self.c_bag_delta = np.zeros((519, 519), dtype=np.float32)
            self.c_empty_pref = np.zeros((5, 519), dtype=np.float32)

    @classmethod
    def get(cls) -> "_CausalTables":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst


class _BagCache:
    """Precomputed static per-board bag geometry, ID grid & seam grid (reused across all 40 item steps!)."""
    __slots__ = (
        "bag_mask",
        "spatial_bag_occ",
        "spatial_seam",
        "bag_id_grid",
        "bag_entries",  # List[(bm, bidx, bits_tuple, star_masks_or_None)]
    )

    def __init__(self, placed_bags: Sequence[dict], bag_mask: int, cat: UniversalCatalogV3):
        self.bag_mask = bag_mask
        sp_occ = np.zeros((ROWS, COLS), dtype=np.float32)
        bag_node_grid = np.full(63, -1, dtype=np.int32)
        bag_id_grid = np.full(63, -1, dtype=np.int32)
        entries = []
        for bi, b in enumerate(placed_bags):
            bsp = cat.spec_of(b["id"])
            bidx = bsp.idx
            bm = cat.item_occ_mask(bsp, b["at"][0], b["at"][1], b["r"])
            bits = []
            m = bm
            while m:
                lsb = m & -m
                bit = lsb.bit_length() - 1
                bits.append(bit)
                bag_node_grid[bit] = bi
                bag_id_grid[bit] = bidx
                sp_occ[bit // COLS, bit % COLS] = 1.0
                m ^= lsb
            bam = None
            if sum(bsp.star_counts) > 0:
                bam, _ = cat.item_aff_masks(bsp, b["at"][0], b["at"][1], b["r"])
            entries.append((bm, bidx, tuple(bits), bam))
        self.bag_entries = entries
        self.spatial_bag_occ = sp_occ
        self.bag_id_grid = bag_id_grid

        seam = np.zeros((ROWS, COLS), dtype=np.float32)
        for r in range(ROWS):
            base = r * COLS
            for c in range(COLS):
                bn = int(bag_node_grid[base + c])
                if bn < 0:
                    continue
                seams = 0
                if c + 1 < COLS and bag_node_grid[base + c + 1] >= 0 and bag_node_grid[base + c + 1] != bn:
                    seams += 1
                if c > 0 and bag_node_grid[base + c - 1] >= 0 and bag_node_grid[base + c - 1] != bn:
                    seams += 1
                if r + 1 < ROWS and bag_node_grid[base + COLS + c] >= 0 and bag_node_grid[base + COLS + c] != bn:
                    seams += 1
                if r > 0 and bag_node_grid[base - COLS + c] >= 0 and bag_node_grid[base - COLS + c] != bn:
                    seams += 1
                seam[r, c] = seams * 0.25
        self.spatial_seam = seam


def build_step_tensors(
    sp: ItemSpecV3,
    valid_cands: Sequence[PlacementCandV3],
    bag_mask: int,
    item_mask: int,
    placed_bags: Sequence[dict],
    placed_items: Sequence[dict],
    cat: UniversalCatalogV3,
    *,
    rnd: float = 16.0,
    n_remaining: int = 10,
    bag_cache: Optional[_BagCache] = None,
    return_v4_extras: bool = False,
):
    """Build universal (spatial[18,7,9], cand_feat[K,48], cand_occ_w[K,63], cand_star_w[K,63], ctx[4]).
    When return_v4_extras=True, also returns (item_id_grid[63], bag_id_grid[63]) with zero extra loops!
    """
    k = len(valid_cands)
    ct = _CausalTables.get()
    u_idx = sp.idx

    spatial = np.zeros((C_POL_SPATIAL, ROWS, COLS), dtype=np.float32)
    item_id_grid = np.full(63, -1, dtype=np.int32)
    item_node_grid = np.full(63, -1, dtype=np.int32)
    bag_id_grid = bag_cache.bag_id_grid if (bag_cache is not None and not sp.is_bag) else np.full(63, -1, dtype=np.int32)

    in_star_by_color = [0, 0, 0, 0, 0]
    causal_in_star_mask = 0
    causal_in_star_cell = np.zeros(63, dtype=np.float32)
    bag_masks_list: List[Tuple[int, int, float, float]] = []  # (mask, bidx, c_hit, c_delta)
    same_bag_type_mask = 0

    if bag_cache is not None and not sp.is_bag:
        spatial[0] = bag_cache.spatial_bag_occ
        spatial[14] = bag_cache.spatial_seam
        sp13 = spatial[13].ravel()
        for bm, bidx, bits, bam in bag_cache.bag_entries:
            bh = float(ct.c_bag_hit[bidx, u_idx])
            bd = float(ct.c_bag_delta[bidx, u_idx])
            bag_masks_list.append((bm, bidx, bh, bd))
            val13 = bh * 0.5 + bd * 0.5
            if val13 != 0.0:
                for bit in bits:
                    sp13[bit] = val13
            if bam is not None:
                for ci in range(N_STAR_COLORS):
                    am = bam[ci]
                    if am:
                        in_star_by_color[ci] |= am
                        ch = float(ct.c_star_hit[ci, bidx, u_idx])
                        cd = float(ct.c_star_delta[ci, bidx, u_idx])
                        if ch > 0.5:
                            causal_in_star_mask |= am
                        tm = am
                        while tm:
                            lsb = tm & -tm
                            bit = lsb.bit_length() - 1
                            rr, cc = bit // COLS, bit % COLS
                            spatial[3 + ci, rr, cc] += 0.25
                            if ch > 0.5:
                                spatial[8 + ci, rr, cc] += 0.5 + 0.5 * cd
                                causal_in_star_cell[bit] += 0.5 + cd
                            tm ^= lsb
    else:
        bag_node_grid = np.full(63, -1, dtype=np.int32)
        for bi, b in enumerate(placed_bags):
            bsp = cat.spec_of(b["id"])
            bidx = bsp.idx
            bm = cat.item_occ_mask(bsp, b["at"][0], b["at"][1], b["r"])
            if sp.is_bag and bidx == u_idx:
                same_bag_type_mask |= bm
            bh = float(ct.c_bag_hit[bidx, u_idx]) if not sp.is_bag else 0.0
            bd = float(ct.c_bag_delta[bidx, u_idx]) if not sp.is_bag else 0.0
            bag_masks_list.append((bm, bidx, bh, bd))
            m = bm
            while m:
                lsb = m & -m
                bit = lsb.bit_length() - 1
                rr, cc = bit // COLS, bit % COLS
                bag_node_grid[bit] = bi
                bag_id_grid[bit] = bidx
                spatial[0, rr, cc] = 1.0
                if not sp.is_bag:
                    spatial[13, rr, cc] = bh * 0.5 + bd * 0.5
                else:
                    spatial[13, rr, cc] = 1.0 if bidx == u_idx else (0.4 if _bag_is_special(bsp) else 0.1)
                m ^= lsb
            if sum(bsp.star_counts) > 0:
                bam, _ = cat.item_aff_masks(bsp, b["at"][0], b["at"][1], b["r"])
                for ci in range(N_STAR_COLORS):
                    am = bam[ci]
                    if am:
                        in_star_by_color[ci] |= am
                        ch = float(ct.c_star_hit[ci, bidx, u_idx]) if not sp.is_bag else 0.0
                        cd = float(ct.c_star_delta[ci, bidx, u_idx]) if not sp.is_bag else 0.0
                        if ch > 0.5:
                            causal_in_star_mask |= am
                        tm = am
                        while tm:
                            lsb = tm & -tm
                            bit = lsb.bit_length() - 1
                            rr, cc = bit // COLS, bit % COLS
                            spatial[3 + ci, rr, cc] += 0.25
                            if ch > 0.5:
                                spatial[8 + ci, rr, cc] += 0.5 + 0.5 * cd
                                causal_in_star_cell[bit] += 0.5 + cd
                            tm ^= lsb

        # Bag seam channel (14): cells adjacent to a DIFFERENT bag node (teaches multi-bag straddling!)
        for r in range(ROWS):
            base = r * COLS
            for c in range(COLS):
                bn = int(bag_node_grid[base + c])
                if bn < 0:
                    continue
                seams = 0
                if c + 1 < COLS and bag_node_grid[base + c + 1] >= 0 and bag_node_grid[base + c + 1] != bn:
                    seams += 1
                if c > 0 and bag_node_grid[base + c - 1] >= 0 and bag_node_grid[base + c - 1] != bn:
                    seams += 1
                if r + 1 < ROWS and bag_node_grid[base + COLS + c] >= 0 and bag_node_grid[base + COLS + c] != bn:
                    seams += 1
                if r > 0 and bag_node_grid[base - COLS + c] >= 0 and bag_node_grid[base - COLS + c] != bn:
                    seams += 1
                spatial[14, r, c] = seams * 0.25

    type_match_mask = 0
    stack_gu_mask = 0
    stack_ug_mask = 0
    stack_gr_mask = 0
    causal_out_masks = [0, 0, 0, 0, 0]

    for ni, it in enumerate(placed_items):
        isp = cat.spec_of(it["id"])
        vidx = isp.idx
        im = cat.item_occ_mask(isp, it["at"][0], it["at"][1], it["r"])
        t_ov = 1.0 if (sp.types_mask & isp.types_mask) else 0.0
        if t_ov:
            type_match_mask |= im
        s_gu = 1.0 if (sp.gained_stacks & isp.used_stacks) else 0.0
        s_ug = 1.0 if (isp.gained_stacks & sp.used_stacks) else 0.0
        s_gr = 1.0 if ((sp.gained_stacks & isp.removed_stacks) or (isp.gained_stacks & sp.removed_stacks)) else 0.0
        if s_gu:
            stack_gu_mask |= im
        if s_ug:
            stack_ug_mask |= im
        if s_gr:
            stack_gr_mask |= im
        for ci in range(N_STAR_COLORS):
            if sp.star_counts[ci] > 0 and ct.c_star_hit[ci, u_idx, vidx] > 0.5:
                causal_out_masks[ci] |= im
        cd_rate = (1.0 / max(isp.cd, 0.5)) if isp.cd > 1e-6 else 0.0
        m = im
        while m:
            lsb = m & -m
            bit = lsb.bit_length() - 1
            rr, cc = bit // COLS, bit % COLS
            item_id_grid[bit] = vidx
            item_node_grid[bit] = ni
            spatial[1, rr, cc] = 1.0
            spatial[15, rr, cc] = cd_rate
            spatial[16, rr, cc] = t_ov
            spatial[17, rr, cc] = (s_gu + s_ug + s_gr) / 3.0
            m ^= lsb
        if sum(isp.star_counts) > 0:
            iam, _ = cat.item_aff_masks(isp, it["at"][0], it["at"][1], it["r"])
            for ci in range(N_STAR_COLORS):
                am = iam[ci]
                if am:
                    in_star_by_color[ci] |= am
                    ch = float(ct.c_star_hit[ci, vidx, u_idx]) if not sp.is_bag else 0.0
                    cd = float(ct.c_star_delta[ci, vidx, u_idx]) if not sp.is_bag else 0.0
                    if ch > 0.5:
                        causal_in_star_mask |= am
                    tm = am
                    while tm:
                        lsb = tm & -tm
                        bit = lsb.bit_length() - 1
                        rr, cc = bit // COLS, bit % COLS
                        spatial[3 + ci, rr, cc] += 0.25
                        if ch > 0.5:
                            spatial[8 + ci, rr, cc] += 0.5 + 0.5 * cd
                            causal_in_star_cell[bit] += 0.5 + cd
                        tm ^= lsb

    spatial[2] = np.clip(spatial[0] - spatial[1], 0.0, 1.0)

    # Candidate features + spatial pooling weights (occ & star)
    cand_feat = np.zeros((k, D_POL_CAND), dtype=np.float32)
    cand_occ_w = np.zeros((k, 63), dtype=np.float32)
    cand_star_w = np.zeros((k, 63), dtype=np.float32)

    free_mask = (FULL_BOARD_MASK & ~bag_mask) if sp.is_bag else (bag_mask & ~item_mask)
    base_2x2 = _count_2x2(free_mask)
    base_3l = _count_3line(free_mask)
    adj_occ = _adj4(bag_mask if sp.is_bag else item_mask) if (bag_mask if sp.is_bag else item_mask) else 0
    adj_same_bag = _adj4(same_bag_type_mask) if (sp.is_bag and same_bag_type_mask) else 0
    inv_cells = 1.0 / max(1, sp.n_cells)
    has_stars = sum(sp.star_counts) > 0

    # Pre-split bag masks into causal-hit bags vs plain masks for ultra-fast inner loop
    bag_only_masks = tuple(bm for bm, _, _, _ in bag_masks_list)
    causal_bags = tuple((bm, bd) for bm, _, bh, bd in bag_masks_list if bh > 0.5)
    any_in_causal = causal_in_star_mask != 0
    stack_any_mask = stack_gu_mask | stack_ug_mask | stack_gr_mask
    has_stack_any = stack_any_mask != 0
    has_in_star = any(in_star_by_color)

    for idx, p in enumerate(valid_cands):
        om = p.occ_mask
        cand_feat[idx, 0] = p.center_r * (1.0 / 6.0)
        cand_feat[idx, 1] = p.center_c * (1.0 / 8.0)
        cand_feat[idx, 2 + p.rot_idx] = 1.0
        cand_feat[idx, 6] = sp.n_cells * (1.0 / 9.0)

        # Populate occ pooling weights using precomputed p.occ_bits (zero bit-scan loop!)
        in_causal_sum = 0.0
        for bit in p.occ_bits:
            cand_occ_w[idx, bit] = inv_cells
            if any_in_causal:
                in_causal_sum += float(causal_in_star_cell[bit])

        all_star_m = p.all_star_mask
        out_causal_delta_sum = 0.0
        if has_stars:
            for ci in range(N_STAR_COLORS):
                am = p.aff_masks[ci]
                if am:
                    if item_mask:
                        cand_feat[idx, 7 + ci] = (am & item_mask).bit_count() * (1.0 / 6.0)
                        if type_match_mask:
                            cand_feat[idx, 12 + ci] = (am & type_match_mask).bit_count() * (1.0 / 6.0)
                        cm_ci = causal_out_masks[ci]
                        if cm_ci:
                            hm = am & cm_ci
                            if hm:
                                cand_feat[idx, 17 + ci] = hm.bit_count() * (1.0 / 6.0)
                                seen_n = set()
                                while hm:
                                    lsb = hm & -hm
                                    bit = lsb.bit_length() - 1
                                    vn = int(item_node_grid[bit])
                                    if vn >= 0 and vn not in seen_n:
                                        seen_n.add(vn)
                                        out_causal_delta_sum += float(ct.c_star_delta[ci, u_idx, int(item_id_grid[bit])])
                                    hm ^= lsb
                    if not sp.is_bag:
                        cand_feat[idx, 22 + ci] = (am & free_mask).bit_count() * (1.0 / 6.0)
                cand_feat[idx, 27 + ci] = p.oob_star_counts[ci] * (1.0 / 6.0)
                if has_in_star and in_star_by_color[ci]:
                    cand_feat[idx, 32 + ci] = (om & in_star_by_color[ci]).bit_count() * 0.25
        elif has_in_star:
            for ci in range(N_STAR_COLORS):
                if in_star_by_color[ci]:
                    cand_feat[idx, 32 + ci] = (om & in_star_by_color[ci]).bit_count() * 0.25

        # Populate star pooling weights using precomputed p.star_bits (zero bit-scan loop!)
        if p.star_bits:
            inv_s = 1.0 / len(p.star_bits)
            for bit in p.star_bits:
                cand_star_w[idx, bit] = inv_s

        cand_feat[idx, 37] = out_causal_delta_sum * 0.25
        if any_in_causal:
            cand_feat[idx, 38] = (om & causal_in_star_mask).bit_count() * 0.25
            cand_feat[idx, 39] = in_causal_sum * 0.25

        # Distinct bag straddling + causal bag bonus (or same-bag clustering for bags!)
        if not sp.is_bag:
            n_dist_b = 0
            for bm in bag_only_masks:
                if om & bm:
                    n_dist_b += 1
            n_caus_b = 0
            b_delta_s = 0.0
            for bm, bd in causal_bags:
                if om & bm:
                    n_caus_b += 1
                    b_delta_s += bd
            cand_feat[idx, 40] = (6 if n_dist_b > 6 else n_dist_b) * 0.25
            cand_feat[idx, 41] = (6 if n_caus_b > 6 else n_caus_b) * 0.25
            cand_feat[idx, 42] = b_delta_s * (1.0 / 3.0)
        else:
            cand_feat[idx, 40] = (om & adj_same_bag).bit_count() * inv_cells if adj_same_bag else 0.0
            cand_feat[idx, 41] = 1.0 if _bag_is_special(sp) else 0.0
            cand_feat[idx, 42] = (abs(p.center_r - 3.0) + abs(p.center_c - 4.0)) * (1.0 / 7.0)

        # Stack synergy & spatial packing fragmentation preservation (using precomputed p.adj4_mask!)
        if has_stack_any:
            cand_feat[idx, 43] = ((all_star_m | p.adj4_mask) & stack_any_mask).bit_count() * (1.0 / 6.0)
        cand_feat[idx, 44] = (om & adj_occ).bit_count() * inv_cells if adj_occ else 0.0
        rem_free = free_mask & ~om
        cand_feat[idx, 45] = (_count_2x2(rem_free) - base_2x2) * (1.0 / 6.0)
        cand_feat[idx, 46] = (_count_3line(rem_free) - base_3l) * 0.125
        cand_feat[idx, 47] = 1.0 if has_stars else 0.0

    fill_ratio = (bag_mask.bit_count() / 63.0) if sp.is_bag else (item_mask.bit_count() / max(1.0, float(bag_mask.bit_count())))
    ctx = np.array([rnd / 18.0, fill_ratio, min(1.0, n_remaining / 40.0), 1.0 if sp.is_bag else 0.0], dtype=np.float32)
    if return_v4_extras:
        return spatial, cand_feat, cand_occ_w, cand_star_w, ctx, item_id_grid, bag_id_grid
    return spatial, cand_feat, cand_occ_w, cand_star_w, ctx


class SpatialPolicyNetV3(nn.Module):
    """Fast 7x9 Spatial ResNet + Cross-Gated Candidate Placement & Repair Policy.
    - v4 mode (use_v4_context=True): Placed Item/Bag Identity Grids (16+8 ch) + Remaining-Inventory 146-dim Context.
    - v5 mode (use_v5_attn=True): adds 2D learned cell positional embeddings + 2-layer Pre-LN Transformer
      Self-Attention over all 63 cells (global multi-hop chain reasoning across the entire 7x9 board!).
    """

    def __init__(
        self,
        n_catalog_items: int,
        cnn_ch: int = 64,
        d_hidden: int = 256,
        dropout: float = 0.12,
        use_v4_context: bool = False,
        use_v5_attn: bool = False,
    ):
        super().__init__()
        self.n_catalog_items = n_catalog_items
        self.cnn_ch = cnn_ch
        self.d_hidden = d_hidden
        self.use_v5_attn = bool(use_v5_attn)
        self.use_v4_context = bool(use_v4_context or use_v5_attn)

        if self.use_v4_context:
            self.placed_item_emb = nn.Embedding(n_catalog_items + 1, 16, padding_idx=0)
            self.placed_bag_emb = nn.Embedding(n_catalog_items + 1, 8, padding_idx=0)
            self.grid_emb_drop = nn.Dropout(min(0.25, dropout + 0.08))
            in_ch = C_POL_SPATIAL + 16 + 8
            self.rem_inv_enc = nn.Sequential(
                nn.Linear(D_ITEM_FEAT, 64),
                nn.LayerNorm(64),
                nn.GELU(),
            )
            rem_dim = 64
        else:
            in_ch = C_POL_SPATIAL
            rem_dim = 0

        self.sp_in = nn.Conv2d(in_ch, cnn_ch, 3, padding=1, bias=False)
        self.sp_blocks = nn.Sequential(
            self._res(cnn_ch),
            self._res(cnn_ch),
            self._res(cnn_ch),
            *( [self._res(cnn_ch)] if self.use_v4_context else [] ),
        )
        self.sp_norm = nn.GroupNorm(8, cnn_ch)

        if self.use_v5_attn:
            self.pos_emb_63 = nn.Parameter(torch.randn(1, ROWS * COLS, cnn_ch) * 0.02)
            n_heads = max(4, cnn_ch // 16)
            while cnn_ch % n_heads != 0:
                n_heads -= 1
            enc_layer = nn.TransformerEncoderLayer(
                d_model=cnn_ch,
                nhead=n_heads,
                dim_feedforward=cnn_ch * 3,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.sp_attn = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
            self.sp_attn_norm = nn.LayerNorm(cnn_ch)
        else:
            self.pos_emb_63 = None
            self.sp_attn = None
            self.sp_attn_norm = None

        self.item_emb = nn.Embedding(n_catalog_items, 32)
        self.emb_drop = nn.Dropout(min(0.35, dropout + 0.12))
        self.item_enc = nn.Sequential(
            nn.Linear(D_ITEM_FEAT + 32 + 4 + cnn_ch + rem_dim, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
        )

        self.cand_enc = nn.Sequential(
            nn.Linear(D_POL_CAND + cnn_ch * 2, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
        )

        self.head = nn.Sequential(
            nn.Linear(d_hidden * 3, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.GELU(),
            nn.Linear(d_hidden // 2, 1),
        )

    @staticmethod
    def _res(ch: int) -> nn.Module:
        class _R(nn.Module):
            def __init__(self):
                super().__init__()
                self.f = nn.Sequential(
                    nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1, bias=False),
                    nn.GroupNorm(8, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1, bias=False),
                )
            def forward(self, x):
                return x + self.f(x)
        return _R()

    def forward(
        self,
        spatial: torch.Tensor,      # (B, 18, 7, 9)
        item_idx: torch.Tensor,     # (B,)
        item_feat: torch.Tensor,    # (B, D_ITEM_FEAT)
        ctx: torch.Tensor,          # (B, 4)
        cand_feat: torch.Tensor,    # (B, K, 48)
        cand_occ_w: torch.Tensor,   # (B, K, 63)
        cand_star_w: torch.Tensor,  # (B, K, 63)
        item_id_grid: Optional[torch.Tensor] = None,  # (B, 63) long (0=empty, else idx+1)
        bag_id_grid: Optional[torch.Tensor] = None,   # (B, 63) long (0=empty, else idx+1)
        rem_inv_feat: Optional[torch.Tensor] = None,  # (B, D_ITEM_FEAT) float
    ) -> torch.Tensor:
        if self.use_v4_context:
            bsz = spatial.shape[0]
            pe = self.grid_emb_drop(self.placed_item_emb(item_id_grid)).transpose(1, 2).view(bsz, 16, ROWS, COLS)
            be = self.grid_emb_drop(self.placed_bag_emb(bag_id_grid)).transpose(1, 2).view(bsz, 8, ROWS, COLS)
            sp_in = torch.cat([spatial.to(pe.dtype), pe, be], dim=1)
        else:
            sp_in = spatial
        sp = F.gelu(self.sp_norm(self.sp_blocks(self.sp_in(sp_in))))  # (B, C, 7, 9)
        bsz = sp.shape[0]
        sp_flat = sp.view(bsz, self.cnn_ch, 63).transpose(1, 2)         # (B, 63, C)
        if self.use_v5_attn and self.sp_attn is not None:
            sp_flat = self.sp_attn_norm(self.sp_attn(sp_flat + self.pos_emb_63.to(sp_flat.dtype)))
            sp_glob = sp_flat.mean(dim=1)                                # (B, C)
        else:
            sp_glob = sp.mean(dim=(2, 3))                                # (B, C)

        c_occ = torch.bmm(cand_occ_w.to(sp_flat.dtype), sp_flat)        # (B, K, C)
        c_star = torch.bmm(cand_star_w.to(sp_flat.dtype), sp_flat)      # (B, K, C)

        ie = self.emb_drop(self.item_emb(item_idx))
        item_parts = [ie, item_feat.to(ie.dtype), ctx.to(ie.dtype), sp_glob.to(ie.dtype)]
        if self.use_v4_context:
            rem_h = self.rem_inv_enc(rem_inv_feat.to(ie.dtype))
            item_parts.append(rem_h)
        h_item = self.item_enc(torch.cat(item_parts, dim=-1))
        h_cand = self.cand_enc(torch.cat([cand_feat.to(c_occ.dtype), c_occ, c_star], dim=-1))
        h_item_e = h_item.unsqueeze(1).expand_as(h_cand)
        z = torch.cat([h_item_e, h_cand, h_item_e * h_cand], dim=-1)
        return self.head(z).squeeze(-1)  # (B, K)


class SpatialPolicyRunner:
    """Fast GPU-batched inference wrapper for cold-start bag+item construction AND LNS repair."""

    def __init__(self, model: SpatialPolicyNetV3, device: torch.device, cat: Optional[UniversalCatalogV3] = None, *, max_batch: int = 64):
        from backpack_v3.fast_ops import ensure_placements_inited
        self.model = model.to(device).eval()
        self.device = device
        self.cat = cat or get_catalog_v3()
        self.tbl = get_placement_table_v3()
        self.use_bf16 = device.type == "cuda"
        self.use_v4 = bool(getattr(model, "use_v4_context", False))
        self._c_lib = ensure_placements_inited(self.cat, self.tbl)
        # Preallocated contiguous batch buffers (eliminates np.stack / np.zeros on every step!)
        if max_batch < 1:
            raise ValueError("max_batch must be positive")
        self._max_b = max_batch
        self._max_k = 256
        self._b_sp = np.empty((self._max_b, C_POL_SPATIAL, ROWS, COLS), dtype=np.float32)
        self._b_cf = np.empty((self._max_b, self._max_k, D_POL_CAND), dtype=np.float32)
        self._b_ow = np.empty((self._max_b, self._max_k, 63), dtype=np.float32)
        self._b_sw = np.empty((self._max_b, self._max_k, 63), dtype=np.float32)
        self._b_ctx = np.empty((self._max_b, 4), dtype=np.float32)
        self._b_ig = np.empty((self._max_b, 63), dtype=np.int32)
        self._b_bg = np.empty((self._max_b, 63), dtype=np.int32)
        self._b_lidx = np.empty((self._max_b, self._max_k), dtype=np.int32)
        self._b_idx = np.empty(self._max_b, dtype=np.int64)
        self._b_rm = np.empty((self._max_b, D_ITEM_FEAT), dtype=np.float32)

    @torch.inference_mode()
    def _forward_preallocated(self, bsz: int, k_max: int, ks: Sequence[int]) -> np.ndarray:
        """Zero-copy GPU forward directly from preallocated C batch buffers."""
        idx_arr = self._b_idx[:bsz]
        t_sp = torch.from_numpy(self._b_sp[:bsz]).to(self.device, non_blocking=True)
        t_idx = torch.from_numpy(idx_arr).to(self.device, non_blocking=True)
        t_if = torch.from_numpy(self.cat.item_feats[idx_arr]).to(self.device, non_blocking=True)
        t_ctx = torch.from_numpy(self._b_ctx[:bsz]).to(self.device, non_blocking=True)
        t_cf = torch.from_numpy(np.ascontiguousarray(self._b_cf[:bsz, :k_max])).to(self.device, non_blocking=True)
        t_ow = torch.from_numpy(np.ascontiguousarray(self._b_ow[:bsz, :k_max])).to(self.device, non_blocking=True)
        t_sw = torch.from_numpy(np.ascontiguousarray(self._b_sw[:bsz, :k_max])).to(self.device, non_blocking=True)
        if self.use_v4:
            t_ig = torch.from_numpy(self._b_ig[:bsz].astype(np.int64) + 1).to(self.device, non_blocking=True)
            t_bg = torch.from_numpy(self._b_bg[:bsz].astype(np.int64) + 1).to(self.device, non_blocking=True)
            t_rm = torch.from_numpy(self._b_rm[:bsz]).to(self.device, non_blocking=True)
        else:
            t_ig = t_bg = t_rm = None
        if self.use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = self.model(t_sp, t_idx, t_if, t_ctx, t_cf, t_ow, t_sw, t_ig, t_bg, t_rm)
        else:
            logits = self.model(t_sp, t_idx, t_if, t_ctx, t_cf, t_ow, t_sw, t_ig, t_bg, t_rm)
        return logits.float().cpu().numpy()

    @torch.inference_mode()
    def _forward_batch(self, step_list: Sequence[tuple]) -> List[np.ndarray]:
        """Score a batch of B variable-K placement steps in ONE single GPU forward pass!"""
        bsz = len(step_list)
        if bsz == 0:
            return []
        k_max = max(x[2].shape[0] for x in step_list)
        sp_arr = np.stack([x[1] for x in step_list], axis=0)
        idx_arr = np.array([x[0].idx for x in step_list], dtype=np.int64)
        if_arr = self.cat.item_feats[idx_arr]
        ctx_arr = np.stack([x[5] for x in step_list], axis=0)
        cf_arr = np.zeros((bsz, k_max, D_POL_CAND), dtype=np.float32)
        ow_arr = np.zeros((bsz, k_max, 63), dtype=np.float32)
        sw_arr = np.zeros((bsz, k_max, 63), dtype=np.float32)
        ks = []
        for bi, x in enumerate(step_list):
            kk = x[2].shape[0]
            ks.append(kk)
            cf_arr[bi, :kk] = x[2]
            ow_arr[bi, :kk] = x[3]
            sw_arr[bi, :kk] = x[4]

        t_sp = torch.from_numpy(sp_arr).to(self.device, non_blocking=True)
        t_idx = torch.from_numpy(idx_arr).to(self.device, non_blocking=True)
        t_if = torch.from_numpy(if_arr).to(self.device, non_blocking=True)
        t_ctx = torch.from_numpy(ctx_arr).to(self.device, non_blocking=True)
        t_cf = torch.from_numpy(cf_arr).to(self.device, non_blocking=True)
        t_ow = torch.from_numpy(ow_arr).to(self.device, non_blocking=True)
        t_sw = torch.from_numpy(sw_arr).to(self.device, non_blocking=True)
        if self.use_v4:
            ig_arr = np.stack([x[6] for x in step_list], axis=0).astype(np.int64) + 1
            bg_arr = np.stack([x[7] for x in step_list], axis=0).astype(np.int64) + 1
            rm_arr = np.stack([x[8] for x in step_list], axis=0).astype(np.float32)
            t_ig = torch.from_numpy(ig_arr).to(self.device, non_blocking=True)
            t_bg = torch.from_numpy(bg_arr).to(self.device, non_blocking=True)
            t_rm = torch.from_numpy(rm_arr).to(self.device, non_blocking=True)
        else:
            t_ig = t_bg = t_rm = None
        if self.use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = self.model(t_sp, t_idx, t_if, t_ctx, t_cf, t_ow, t_sw, t_ig, t_bg, t_rm)
        else:
            logits = self.model(t_sp, t_idx, t_if, t_ctx, t_cf, t_ow, t_sw, t_ig, t_bg, t_rm)
        out_np = logits.float().cpu().numpy()
        return [out_np[bi, : ks[bi]] for bi in range(bsz)]

    @torch.inference_mode()
    def score_step(
        self,
        sp: ItemSpecV3,
        valid_cands: Sequence[PlacementCandV3],
        bag_mask: int,
        item_mask: int,
        placed_bags: Sequence[dict],
        placed_items: Sequence[dict],
        *,
        rnd: float = 16.0,
        n_remaining: int = 10,
        rem_inv_feat: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if self.use_v4:
            spatial, cf, ow, sw, ctx, ig, bg = build_step_tensors(
                sp, valid_cands, bag_mask, item_mask, placed_bags, placed_items, self.cat,
                rnd=rnd, n_remaining=n_remaining, return_v4_extras=True,
            )
            rm = rem_inv_feat if rem_inv_feat is not None else np.zeros(D_ITEM_FEAT, dtype=np.float32)
            return self._forward_batch([(sp, spatial, cf, ow, sw, ctx, ig, bg, rm)])[0]
        spatial, cf, ow, sw, ctx = build_step_tensors(
            sp, valid_cands, bag_mask, item_mask, placed_bags, placed_items, self.cat,
            rnd=rnd, n_remaining=n_remaining,
        )
        return self._forward_batch([(sp, spatial, cf, ow, sw, ctx)])[0]

    def make_repair_callback(self, *, rnd: float = 16.0, temperature: float = 0.0, rng: Optional[random.Random] = None):
        def _cb(sp, valid_cands, bag_mask, item_mask, star_mask, spec_bag_mask, placed_items, placed_bags):
            logits = self.score_step(sp, valid_cands, bag_mask, item_mask, placed_bags, placed_items, rnd=rnd, n_remaining=6)
            if temperature > 1e-4 and rng is not None:
                u = np.clip(np.array([rng.random() for _ in range(len(logits))], dtype=np.float64), 1e-6, 1.0 - 1e-6)
                gumbel = -np.log(-np.log(u))
                return (logits / temperature + gumbel).astype(np.float32)
            return logits
        return _cb

    def construct_boards_batched(
        self,
        state: dict,
        rng: random.Random,
        *,
        n_boards: int = 12,
        bag_portfolio: Optional[Sequence[Tuple[List[dict], int]]] = None,
        temperatures: Sequence[float] = (0.0, 0.20, 0.35, 0.50, 0.70, 0.90),
        affinity_placer=None,
        surrogate_fn=None,
    ) -> List[dict]:
        """Construct N full 7x9 boards in lockstep GPU batches (with optional V5-pruned mid-build beam!)."""
        cat, tbl = self.cat, self.tbl
        rnd = float(state.get("round") or 16)
        bags, items = _extract_inventory(state, cat)

        # Initialize N parallel board states
        states = []
        for i in range(n_boards):
            temp = temperatures[i % len(temperatures)]
            use_port = (bag_portfolio is not None and len(bag_portfolio) > 0 and (i % 2 == 1))
            if use_port:
                pb, bm = bag_portfolio[i % len(bag_portfolio)]
                placed_b = [strip_entry_v3(b, keep_placement=True) for b in pb]
                b_rem = []
                bmask = bm
            else:
                placed_b = []
                b_rem = sorted(bags, key=lambda b: (-cat.spec_of(b["id"]).n_cells, -int(_bag_is_special(cat.spec_of(b["id"]))), rng.random()))
                bmask = 0
            if affinity_placer is not None and (i % 3 == 1) and len(items) >= 4:
                # 1/3 Prim's BFS Synergy-Tree ordering (places high-degree hubs + clusters together!)
                m_it = len(items)
                specs_it = [cat.spec_of(e["id"]) for e in items]
                idxs_it = [sp.idx for sp in specs_it]
                syn = affinity_placer.inventory_synergy_matrix(idxs_it)
                hub_deg = syn.sum(axis=1)
                prios_it = np.array([affinity_placer.item_priority(ix) for ix in idxs_it], dtype=np.float32)
                cells_it = np.array([sp.n_cells for sp in specs_it], dtype=np.float32)
                rem_set = set(range(m_it))
                start_sc = hub_deg * 0.75 + cells_it * 1.2 + prios_it * 0.4 + np.array([rng.uniform(-1.5, 1.5) for _ in range(m_it)], dtype=np.float32)
                first_u = int(np.argmax(start_sc))
                seq_u = [first_u]
                rem_set.remove(first_u)
                f_syn = syn[first_u].copy()
                while rem_set:
                    bu, bv = -1, -1e9
                    for u_i in rem_set:
                        sz_u = cells_it[u_i] * 1.35 if cells_it[u_i] >= 4 else cells_it[u_i] * 0.6
                        val = float(f_syn[u_i]) * 1.35 + sz_u + float(prios_it[u_i]) * 0.25 + rng.uniform(-0.8, 0.8)
                        if val > bv:
                            bv, bu = val, u_i
                    seq_u.append(bu)
                    rem_set.remove(bu)
                    f_syn += syn[bu]
                i_rem = [items[u_i] for u_i in seq_u]
            elif affinity_placer is not None and (i % 3 == 2) and len(items) >= 4:
                # 1/3 DFS Directed-Synergy-Chain ordering (assembles multi-hop chains/circuits consecutively!)
                m_it = len(items)
                specs_it = [cat.spec_of(e["id"]) for e in items]
                idxs_it = [sp.idx for sp in specs_it]
                syn = affinity_placer.inventory_synergy_matrix(idxs_it)
                # Directed star matrix: strong directed edge u -> v follows chain head -> tail!
                a_st = affinity_placer.a_star
                dir_syn = np.zeros((m_it, m_it), dtype=np.float32)
                for a_i in range(m_it):
                    ui = idxs_it[a_i]
                    for b_i in range(m_it):
                        if a_i != b_i:
                            vi = idxs_it[b_i]
                            # Max positive directed star synergy across all 5 colors
                            dir_syn[a_i, b_i] = max(0.0, float(a_st[:, ui, vi].max()))
                cells_it = np.array([sp.n_cells for sp in specs_it], dtype=np.float32)
                out_deg = dir_syn.sum(axis=1)
                in_deg = dir_syn.sum(axis=0)
                rem_set = set(range(m_it))
                # Start from a large item or high-out-degree chain head
                start_sc = cells_it * 1.1 + (out_deg - 0.3 * in_deg) * 0.9 + np.array([rng.uniform(-1.5, 1.5) for _ in range(m_it)], dtype=np.float32)
                cur_u = int(np.argmax(start_sc))
                seq_u = [cur_u]
                rem_set.remove(cur_u)
                while rem_set:
                    # Strongly prefer direct chain successor of cur_u if strong directed synergy exists!
                    bu, bv = -1, -1e9
                    for u_i in rem_set:
                        link = float(dir_syn[cur_u, u_i]) * 2.2 + float(syn[cur_u, u_i]) * 0.7
                        sz_u = cells_it[u_i] * 1.15 if cells_it[u_i] >= 5 else cells_it[u_i] * 0.45
                        val = link + sz_u + rng.uniform(-0.6, 0.6)
                        if val > bv:
                            bv, bu = val, u_i
                    seq_u.append(bu)
                    rem_set.remove(bu)
                    cur_u = bu
                i_rem = [items[u_i] for u_i in seq_u]
            elif affinity_placer is not None:
                i_rem = sorted(
                    items,
                    key=lambda e: -(cat.spec_of(e["id"]).n_cells * 2.2 + sum(cat.spec_of(e["id"]).star_counts) * 0.4 + affinity_placer.item_priority(cat.spec_of(e["id"]).idx) * 0.4) + rng.uniform(-1.0, 1.0),
                )
            else:
                i_rem = sorted(
                    items,
                    key=lambda e: -(cat.spec_of(e["id"]).n_cells * 2.2 + sum(cat.spec_of(e["id"]).star_counts) * 0.4 + cat.spec_of(e["id"]).price * 0.15) + rng.uniform(-1.0, 1.0),
                )
            states.append({
                "alive": True,
                "temp": temp,
                "placed_bags": placed_b,
                "bag_mask": bmask,
                "b_rem": b_rem,
                "b_pos": 0,
                "placed_items": [],
                "storage": [],
                "item_mask": 0,
                "i_rem": i_rem,
                "i_pos": 0,
            })

        # Helper to initialize contiguous C arrays for a state's placed bags/items
        from backpack_v3.fast_ops import _p_i32, fast_step_into_buffers
        k2i = cat.key_to_idx
        c_lib = self._c_lib

        def _init_c_state(st_d):
            if c_lib is None:
                return
            ba = np.empty((4, 64), dtype=np.int32)
            ia = np.empty((4, 128), dtype=np.int32)
            nb = 0
            for bg in st_d["placed_bags"]:
                ba[0, nb] = k2i[bg["id"]]; ba[1, nb] = bg["at"][0]; ba[2, nb] = bg["at"][1]; ba[3, nb] = (bg["r"] // 90) % 4
                nb += 1
            ni = 0
            for it in st_d["placed_items"]:
                ia[0, ni] = k2i[it["id"]]; ia[1, ni] = it["at"][0]; ia[2, ni] = it["at"][1]; ia[3, ni] = (it["r"] // 90) % 4
                ni += 1
            st_d["ba"] = ba; st_d["nb"] = nb
            st_d["bp"] = (_p_i32(ba[0]), _p_i32(ba[1]), _p_i32(ba[2]), _p_i32(ba[3]))
            st_d["ia"] = ia; st_d["ni"] = ni
            st_d["ip"] = (_p_i32(ia[0]), _p_i32(ia[1]), _p_i32(ia[2]), _p_i32(ia[3]))

        for st in states:
            _init_c_state(st)

        # Step 1: Lockstep batched bag placement for all states without prepacked bags
        max_b = max((len(s["b_rem"]) for s in states), default=0)
        use_c_fast = (c_lib is not None) and (len(states) <= self._max_b)
        for _ in range(max_b):
            active_idx = []
            if use_c_fast:
                bi = 0
                ks = []
                k_max = 0
                for si, st in enumerate(states):
                    if not st["alive"] or st["b_pos"] >= len(st["b_rem"]):
                        continue
                    b = st["b_rem"][st["b_pos"]]
                    u_idx = k2i[b["id"]]
                    kk = fast_step_into_buffers(
                        c_lib, u_idx, st["bag_mask"], 0,
                        st["nb"], *st["bp"], 0, *st["ip"],
                        rnd, len(st["b_rem"]) - st["b_pos"],
                        self._b_lidx[bi], self._b_sp[bi], self._b_cf[bi], self._b_ow[bi],
                        self._b_sw[bi], self._b_ctx[bi], self._b_ig[bi], self._b_bg[bi],
                    )
                    if kk <= 0:
                        if bag_portfolio:
                            pb, bm = bag_portfolio[si % len(bag_portfolio)]
                            st["placed_bags"] = [strip_entry_v3(x, keep_placement=True) for x in pb]
                            st["bag_mask"] = bm
                            st["b_pos"] = len(st["b_rem"])
                            _init_c_state(st)
                        else:
                            st["alive"] = False
                        continue
                    self._b_idx[bi] = u_idx
                    if self.use_v4:
                        rem_b = st["b_rem"][st["b_pos"] + 1 :]
                        if rem_b:
                            self._b_rm[bi] = cat.item_feats[[k2i[x["id"]] for x in rem_b]].mean(axis=0)
                        else:
                            self._b_rm[bi].fill(0.0)
                    ks.append(kk)
                    if kk > k_max:
                        k_max = kk
                    active_idx.append((si, b, u_idx, bi, kk))
                    bi += 1
                if bi == 0:
                    break
                out_np = self._forward_preallocated(bi, k_max, ks)
                for si, b, u_idx, row_i, kk in active_idx:
                    st = states[si]
                    logits = out_np[row_i, :kk]
                    t = st["temp"]
                    if t > 1e-4:
                        s = logits / max(0.05, t)
                        s -= s.max()
                        pr = np.exp(s)
                        pr /= pr.sum()
                        pick = int(rng.choices(range(kk), weights=pr.tolist(), k=1)[0])
                    else:
                        pick = int(np.argmax(logits))
                    p = tbl.cands[u_idx][int(self._b_lidx[row_i, pick])]
                    st["placed_bags"].append({**strip_entry_v3(b, keep_placement=False), "at": [p.r, p.c], "r": p.rot_deg})
                    nb_i = st["nb"]
                    ba = st["ba"]
                    ba[0, nb_i] = u_idx; ba[1, nb_i] = p.r; ba[2, nb_i] = p.c; ba[3, nb_i] = p.rot_idx
                    st["nb"] = nb_i + 1
                    st["bag_mask"] |= p.occ_mask
                    st["b_pos"] += 1
            else:
                batch_in = []
                valid_lists = []
                for si, st in enumerate(states):
                    if not st["alive"] or st["b_pos"] >= len(st["b_rem"]):
                        continue
                    b = st["b_rem"][st["b_pos"]]
                    sp = cat.spec_of(b["id"])
                    valid = [p for p in tbl.get(sp.idx) if (p.occ_mask & st["bag_mask"]) == 0]
                    if not valid:
                        if bag_portfolio:
                            pb, bm = bag_portfolio[si % len(bag_portfolio)]
                            st["placed_bags"] = [strip_entry_v3(x, keep_placement=True) for x in pb]
                            st["bag_mask"] = bm
                            st["b_pos"] = len(st["b_rem"])
                        else:
                            st["alive"] = False
                        continue
                    if self.use_v4:
                        tensors = build_step_tensors(
                            sp, valid, st["bag_mask"], 0, st["placed_bags"], [], cat,
                            rnd=rnd, n_remaining=len(st["b_rem"]) - st["b_pos"], return_v4_extras=True,
                        )
                        rem_b = st["b_rem"][st["b_pos"] + 1 :]
                        rm_f = cat.item_feats[[cat.spec_of(x["id"]).idx for x in rem_b]].mean(axis=0) if rem_b else np.zeros(D_ITEM_FEAT, dtype=np.float32)
                        batch_in.append((sp, *tensors, rm_f))
                    else:
                        tensors = build_step_tensors(sp, valid, st["bag_mask"], 0, st["placed_bags"], [], cat, rnd=rnd, n_remaining=len(st["b_rem"]) - st["b_pos"])
                        batch_in.append((sp, *tensors))
                    active_idx.append((si, b))
                    valid_lists.append(valid)
                if not batch_in:
                    break
                logits_list = self._forward_batch(batch_in)
                for (si, b), valid, logits in zip(active_idx, valid_lists, logits_list):
                    st = states[si]
                    t = st["temp"]
                    if t > 1e-4:
                        s = logits / max(0.05, t)
                        s -= s.max()
                        pr = np.exp(s)
                        pr /= pr.sum()
                        pick = int(rng.choices(range(len(valid)), weights=pr.tolist(), k=1)[0])
                    else:
                        pick = int(np.argmax(logits))
                    p = valid[pick]
                    st["placed_bags"].append({**strip_entry_v3(b, keep_placement=False), "at": [p.r, p.c], "r": p.rot_deg})
                    st["bag_mask"] |= p.occ_mask
                    st["b_pos"] += 1

        # Precompute static bag cache (Python fallback only) + O(1) incremental remaining-inventory feature sum!
        for st in states:
            if st["alive"]:
                if not use_c_fast:
                    st["bag_cache"] = _BagCache(st["placed_bags"], st["bag_mask"], cat)
                if self.use_v4:
                    st["rem_sum"] = (
                        cat.item_feats[[k2i[x["id"]] for x in st["i_rem"]]].sum(axis=0).astype(np.float32)
                        if st["i_rem"]
                        else np.zeros(D_ITEM_FEAT, dtype=np.float32)
                    )

        # Step 2: Lockstep batched non-bag item placement across all alive states
        max_i = max((len(s["i_rem"]) for s in states), default=0)
        for step_idx in range(max_i):
            if use_c_fast:
                active_idx = []
                bi = 0
                ks = []
                k_max = 0
                for si, st in enumerate(states):
                    if not st["alive"] or st["i_pos"] >= len(st["i_rem"]):
                        continue
                    e = st["i_rem"][st["i_pos"]]
                    u_idx = k2i[e["id"]]
                    sp = cat.specs[u_idx]
                    free_mask = st["bag_mask"] & ~st["item_mask"]
                    if self.use_v4:
                        st["rem_sum"] = st["rem_sum"] - cat.item_feats[u_idx]
                    if free_mask.bit_count() < sp.n_cells:
                        st["storage"].append(strip_entry_v3(e, keep_placement=False))
                        st["i_pos"] += 1
                        continue
                    n_after = len(st["i_rem"]) - st["i_pos"] - 1
                    kk = fast_step_into_buffers(
                        c_lib, u_idx, st["bag_mask"], st["item_mask"],
                        st["nb"], *st["bp"], st["ni"], *st["ip"],
                        rnd, n_after + 1,
                        self._b_lidx[bi], self._b_sp[bi], self._b_cf[bi], self._b_ow[bi],
                        self._b_sw[bi], self._b_ctx[bi], self._b_ig[bi], self._b_bg[bi],
                    )
                    if kk <= 0:
                        st["storage"].append(strip_entry_v3(e, keep_placement=False))
                        st["i_pos"] += 1
                        continue
                    self._b_idx[bi] = u_idx
                    if self.use_v4:
                        if n_after > 0:
                            self._b_rm[bi] = st["rem_sum"] * (1.0 / float(n_after))
                        else:
                            self._b_rm[bi].fill(0.0)
                    ks.append(kk)
                    if kk > k_max:
                        k_max = kk
                    active_idx.append((si, e, u_idx, bi, kk))
                    bi += 1
                if bi == 0:
                    continue
                out_np = self._forward_preallocated(bi, k_max, ks)
                for si, e, u_idx, row_i, kk in active_idx:
                    st = states[si]
                    logits = out_np[row_i, :kk]
                    t = st["temp"]
                    if t > 1e-4:
                        s = logits / max(0.05, t)
                        s -= s.max()
                        pr = np.exp(s)
                        pr /= pr.sum()
                        pick = int(rng.choices(range(kk), weights=pr.tolist(), k=1)[0])
                    else:
                        pick = int(np.argmax(logits))
                    p = tbl.cands[u_idx][int(self._b_lidx[row_i, pick])]
                    st["placed_items"].append({**strip_entry_v3(e, keep_placement=False), "at": [p.r, p.c], "r": p.rot_deg})
                    ni_i = st["ni"]
                    ia = st["ia"]
                    ia[0, ni_i] = u_idx; ia[1, ni_i] = p.r; ia[2, ni_i] = p.c; ia[3, ni_i] = p.rot_idx
                    st["ni"] = ni_i + 1
                    st["item_mask"] |= p.occ_mask
                    st["i_pos"] += 1
            else:
                active_idx = []
                batch_in = []
                valid_lists = []
                for si, st in enumerate(states):
                    if not st["alive"] or st["i_pos"] >= len(st["i_rem"]):
                        continue
                    e = st["i_rem"][st["i_pos"]]
                    sp = cat.spec_of(e["id"])
                    free_mask = st["bag_mask"] & ~st["item_mask"]
                    if self.use_v4:
                        st["rem_sum"] = st["rem_sum"] - cat.item_feats[sp.idx]
                    if free_mask.bit_count() < sp.n_cells:
                        st["storage"].append(strip_entry_v3(e, keep_placement=False))
                        st["i_pos"] += 1
                        continue
                    valid = [p for p in tbl.get(sp.idx) if (p.occ_mask & ~free_mask) == 0]
                    if not valid:
                        st["storage"].append(strip_entry_v3(e, keep_placement=False))
                        st["i_pos"] += 1
                        continue
                    n_after = len(st["i_rem"]) - st["i_pos"] - 1
                    if self.use_v4:
                        tensors = build_step_tensors(
                            sp, valid, st["bag_mask"], st["item_mask"], st["placed_bags"], st["placed_items"], cat,
                            rnd=rnd, n_remaining=n_after + 1, bag_cache=st["bag_cache"], return_v4_extras=True,
                        )
                        rm_f = (st["rem_sum"] / float(n_after)) if n_after > 0 else np.zeros(D_ITEM_FEAT, dtype=np.float32)
                        batch_in.append((sp, *tensors, rm_f))
                    else:
                        tensors = build_step_tensors(
                            sp, valid, st["bag_mask"], st["item_mask"], st["placed_bags"], st["placed_items"], cat,
                            rnd=rnd, n_remaining=n_after + 1, bag_cache=st["bag_cache"],
                        )
                        batch_in.append((sp, *tensors))
                    active_idx.append((si, e))
                    valid_lists.append(valid)
                if not batch_in:
                    continue
                logits_list = self._forward_batch(batch_in)
                for (si, e), valid, logits in zip(active_idx, valid_lists, logits_list):
                    st = states[si]
                    t = st["temp"]
                    if t > 1e-4:
                        s = logits / max(0.05, t)
                        s -= s.max()
                        pr = np.exp(s)
                        pr /= pr.sum()
                        pick = int(rng.choices(range(len(valid)), weights=pr.tolist(), k=1)[0])
                    else:
                        pick = int(np.argmax(logits))
                    p = valid[pick]
                    st["placed_items"].append({**strip_entry_v3(e, keep_placement=False), "at": [p.r, p.c], "r": p.rot_deg})
                    st["item_mask"] |= p.occ_mask
                    st["i_pos"] += 1

        out = []
        for st in states:
            if not st["alive"]:
                continue
            b = {**state, "items": st["placed_bags"] + st["placed_items"], "storage": st["storage"], "_origin": f"pol_t{st['temp']:.2f}"}
            if is_valid_layout_v3(b, cat):
                out.append(b)
        return out

    def repair_boards_batched(
        self,
        partial_tasks: Sequence[dict],
        rng: random.Random,
        *,
        rnd: float = 16.0,
        affinity_placer=None,
    ) -> List[dict]:
        """Lockstep GPU-batched neural Destroy-and-Repair across M partial boards simultaneously (~10x faster!).

        Each task dict has:
          base_state, placed_bags, bag_mask, kept_items, kept_item_mask, lifted_items, temp, origin
        """
        if not partial_tasks:
            return []
        cat, tbl = self.cat, self.tbl
        from backpack_v3.fast_ops import _p_i32, fast_step_into_buffers
        k2i = cat.key_to_idx
        c_lib = self._c_lib
        use_c_fast = (c_lib is not None) and (len(partial_tasks) <= self._max_b)

        states = []
        bag_cache_by_sig: Dict[Tuple, _BagCache] = {}
        for task in partial_tasks:
            pb = [strip_entry_v3(b, keep_placement=True) for b in task["placed_bags"]]
            bm = int(task["bag_mask"])
            bc = None
            if not use_c_fast:
                bsig = tuple((b["id"], b["at"][0], b["at"][1], b["r"]) for b in pb)
                bc = bag_cache_by_sig.get(bsig)
                if bc is None:
                    bc = _BagCache(pb, bm, cat)
                    bag_cache_by_sig[bsig] = bc
            lifted = list(task["lifted_items"])
            if not task.get("ordered_lifted", False):
                if affinity_placer is not None:
                    lifted.sort(
                        key=lambda e: -(cat.spec_of(e["id"]).n_cells * 2.2 + sum(cat.spec_of(e["id"]).star_counts) * 0.4 + affinity_placer.item_priority(cat.spec_of(e["id"]).idx) * 0.4) + rng.uniform(-1.0, 1.0),
                    )
                else:
                    lifted.sort(
                        key=lambda e: -(cat.spec_of(e["id"]).n_cells * 2.2 + sum(cat.spec_of(e["id"]).star_counts) * 0.4 + cat.spec_of(e["id"]).price * 0.15) + rng.uniform(-1.0, 1.0),
                    )
            kept_it = [strip_entry_v3(e, keep_placement=True) for e in task["kept_items"]]
            st_dict = {
                "base_state": task["base_state"],
                "origin": str(task.get("origin", "pol_repair")),
                "temp": float(task.get("temp", 0.30)),
                "placed_bags": pb,
                "bag_mask": bm,
                "bag_cache": bc,
                "placed_items": kept_it,
                "item_mask": int(task["kept_item_mask"]),
                "storage": [],
                "i_rem": lifted,
                "i_pos": 0,
            }
            if use_c_fast:
                ba = np.empty((4, 64), dtype=np.int32)
                ia = np.empty((4, 128), dtype=np.int32)
                nb = 0
                for bg in pb:
                    ba[0, nb] = k2i[bg["id"]]; ba[1, nb] = bg["at"][0]; ba[2, nb] = bg["at"][1]; ba[3, nb] = (bg["r"] // 90) % 4
                    nb += 1
                ni = 0
                for it in kept_it:
                    ia[0, ni] = k2i[it["id"]]; ia[1, ni] = it["at"][0]; ia[2, ni] = it["at"][1]; ia[3, ni] = (it["r"] // 90) % 4
                    ni += 1
                st_dict["ba"] = ba; st_dict["nb"] = nb
                st_dict["bp"] = (_p_i32(ba[0]), _p_i32(ba[1]), _p_i32(ba[2]), _p_i32(ba[3]))
                st_dict["ia"] = ia; st_dict["ni"] = ni
                st_dict["ip"] = (_p_i32(ia[0]), _p_i32(ia[1]), _p_i32(ia[2]), _p_i32(ia[3]))
            if self.use_v4:
                st_dict["rem_sum"] = (
                    cat.item_feats[[k2i[x["id"]] for x in lifted]].sum(axis=0).astype(np.float32)
                    if lifted
                    else np.zeros(D_ITEM_FEAT, dtype=np.float32)
                )
            states.append(st_dict)

        max_i = max((len(s["i_rem"]) for s in states), default=0)
        for _ in range(max_i):
            if use_c_fast:
                active_idx = []
                bi = 0
                ks = []
                k_max = 0
                for si, st in enumerate(states):
                    if st["i_pos"] >= len(st["i_rem"]):
                        continue
                    e = st["i_rem"][st["i_pos"]]
                    u_idx = k2i[e["id"]]
                    sp = cat.specs[u_idx]
                    free_mask = st["bag_mask"] & ~st["item_mask"]
                    if self.use_v4:
                        st["rem_sum"] = st["rem_sum"] - cat.item_feats[u_idx]
                    if free_mask.bit_count() < sp.n_cells:
                        st["storage"].append(strip_entry_v3(e, keep_placement=False))
                        st["i_pos"] += 1
                        continue
                    n_after = len(st["i_rem"]) - st["i_pos"] - 1
                    kk = fast_step_into_buffers(
                        c_lib, u_idx, st["bag_mask"], st["item_mask"],
                        st["nb"], *st["bp"], st["ni"], *st["ip"],
                        rnd, n_after + 1,
                        self._b_lidx[bi], self._b_sp[bi], self._b_cf[bi], self._b_ow[bi],
                        self._b_sw[bi], self._b_ctx[bi], self._b_ig[bi], self._b_bg[bi],
                    )
                    if kk <= 0:
                        st["storage"].append(strip_entry_v3(e, keep_placement=False))
                        st["i_pos"] += 1
                        continue
                    self._b_idx[bi] = u_idx
                    if self.use_v4:
                        if n_after > 0:
                            self._b_rm[bi] = st["rem_sum"] * (1.0 / float(n_after))
                        else:
                            self._b_rm[bi].fill(0.0)
                    ks.append(kk)
                    if kk > k_max:
                        k_max = kk
                    active_idx.append((si, e, u_idx, bi, kk))
                    bi += 1
                if bi == 0:
                    continue
                out_np = self._forward_preallocated(bi, k_max, ks)
                for si, e, u_idx, row_i, kk in active_idx:
                    st = states[si]
                    logits = out_np[row_i, :kk]
                    t = st["temp"]
                    if t > 1e-4:
                        s = logits / max(0.05, t)
                        s -= s.max()
                        pr = np.exp(s)
                        pr /= pr.sum()
                        pick = int(rng.choices(range(kk), weights=pr.tolist(), k=1)[0])
                    else:
                        pick = int(np.argmax(logits))
                    p = tbl.cands[u_idx][int(self._b_lidx[row_i, pick])]
                    st["placed_items"].append({**strip_entry_v3(e, keep_placement=False), "at": [p.r, p.c], "r": p.rot_deg})
                    ni_i = st["ni"]
                    ia = st["ia"]
                    ia[0, ni_i] = u_idx; ia[1, ni_i] = p.r; ia[2, ni_i] = p.c; ia[3, ni_i] = p.rot_idx
                    st["ni"] = ni_i + 1
                    st["item_mask"] |= p.occ_mask
                    st["i_pos"] += 1
            else:
                active_idx = []
                batch_in = []
                valid_lists = []
                for si, st in enumerate(states):
                    if st["i_pos"] >= len(st["i_rem"]):
                        continue
                    e = st["i_rem"][st["i_pos"]]
                    sp = cat.spec_of(e["id"])
                    free_mask = st["bag_mask"] & ~st["item_mask"]
                    if self.use_v4:
                        st["rem_sum"] = st["rem_sum"] - cat.item_feats[sp.idx]
                    if free_mask.bit_count() < sp.n_cells:
                        st["storage"].append(strip_entry_v3(e, keep_placement=False))
                        st["i_pos"] += 1
                        continue
                    valid = [p for p in tbl.get(sp.idx) if (p.occ_mask & ~free_mask) == 0]
                    if not valid:
                        st["storage"].append(strip_entry_v3(e, keep_placement=False))
                        st["i_pos"] += 1
                        continue
                    n_after = len(st["i_rem"]) - st["i_pos"] - 1
                    if self.use_v4:
                        tensors = build_step_tensors(
                            sp, valid, st["bag_mask"], st["item_mask"], st["placed_bags"], st["placed_items"], cat,
                            rnd=rnd, n_remaining=n_after + 1, bag_cache=st["bag_cache"], return_v4_extras=True,
                        )
                        rm_f = (st["rem_sum"] / float(n_after)) if n_after > 0 else np.zeros(D_ITEM_FEAT, dtype=np.float32)
                        batch_in.append((sp, *tensors, rm_f))
                    else:
                        tensors = build_step_tensors(
                            sp, valid, st["bag_mask"], st["item_mask"], st["placed_bags"], st["placed_items"], cat,
                            rnd=rnd, n_remaining=n_after + 1, bag_cache=st["bag_cache"],
                        )
                        batch_in.append((sp, *tensors))
                    active_idx.append((si, e))
                    valid_lists.append(valid)
                if not batch_in:
                    continue
                logits_list = self._forward_batch(batch_in)
                for (si, e), valid, logits in zip(active_idx, valid_lists, logits_list):
                    st = states[si]
                    t = st["temp"]
                    if t > 1e-4:
                        s = logits / max(0.05, t)
                        s -= s.max()
                        pr = np.exp(s)
                        pr /= pr.sum()
                        pick = int(rng.choices(range(len(valid)), weights=pr.tolist(), k=1)[0])
                    else:
                        pick = int(np.argmax(logits))
                    p = valid[pick]
                    st["placed_items"].append({**strip_entry_v3(e, keep_placement=False), "at": [p.r, p.c], "r": p.rot_deg})
                    st["item_mask"] |= p.occ_mask
                    st["i_pos"] += 1

        out: List[dict] = []
        for st in states:
            b = {
                **st["base_state"],
                "items": st["placed_bags"] + st["placed_items"],
                "storage": st["storage"],
                "_origin": st["origin"],
            }
            if is_valid_layout_v3(b, cat):
                out.append(b)
        return out

    def construct_board(
        self,
        state: dict,
        rng: random.Random,
        *,
        prepacked_bags: Optional[Tuple[List[dict], int]] = None,
        temperature: float = 0.35,
        affinity_placer=None,
    ) -> Optional[dict]:
        res = self.construct_boards_batched(
            state, rng, n_boards=1,
            bag_portfolio=[prepacked_bags] if prepacked_bags is not None else None,
            temperatures=(temperature,),
            affinity_placer=affinity_placer,
        )
        return res[0] if res else None


def save_spatial_policy(model: SpatialPolicyNetV3, path: Path, meta: Optional[dict] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arch = "SpatialPolicyNetV5" if getattr(model, "use_v5_attn", False) else ("SpatialPolicyNetV4" if model.use_v4_context else "SpatialPolicyNetV3")
    torch.save({
        "arch": arch,
        "model_state": model.state_dict(),
        "config": {
            "n_catalog_items": model.n_catalog_items,
            "cnn_ch": model.cnn_ch,
            "d_hidden": model.d_hidden,
            "use_v4_context": model.use_v4_context,
            "use_v5_attn": bool(getattr(model, "use_v5_attn", False)),
        },
        "meta": meta or {},
    }, path)


def load_spatial_policy(path: Path, device: Optional[torch.device] = None) -> Tuple[SpatialPolicyNetV3, torch.device, dict]:
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    payload = torch.load(path, map_location=dev, weights_only=False)
    cfg = payload["config"]
    model = SpatialPolicyNetV3(
        n_catalog_items=int(cfg["n_catalog_items"]),
        cnn_ch=int(cfg["cnn_ch"]),
        d_hidden=int(cfg["d_hidden"]),
        dropout=0.0,
        use_v4_context=bool(cfg.get("use_v4_context", False)),
        use_v5_attn=bool(cfg.get("use_v5_attn", False)),
    ).to(dev)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, dev, payload.get("meta", {})


# ─────────────────── Combat-WR Evaluation of Train Pool & ExIt Training ───────────────────

def score_train_boards_combat_wr(
    out_path: Path,
    *,
    n_fights: int = 32,
    n_threads: int = 20,
    seed: int = 20261212,
) -> Dict[str, float]:
    """Evaluate all 16,403 isolated train boards in v0.7.6 (~25s!) for Combat-Weighted Policy Training."""
    if out_path.exists():
        return json.loads(out_path.read_bytes())
    cat = get_catalog_v3()
    sim = get_v3_simulator()
    pool = load_train_pool()
    boards = pool["boards"]
    opp_by_round = pool["opp_by_round"]
    opp_cache = PackedOpponentCache(sim, cat.bag_keys)

    # Batch by round for maximum v0.7.6 throughput (~25,000 fights/s!)
    by_round: Dict[int, List[dict]] = defaultdict(list)
    for b in boards:
        by_round[int(b.get("round") or 1)].append(b)

    t0 = time.perf_counter()
    wr_map: Dict[str, float] = {}
    tot_f = 0
    for rnd in sorted(by_round.keys()):
        rb = by_round[rnd]
        r_opps = opp_by_round.get(rnd) or pool["opponents"]
        sched = build_crn_schedule(r_opps[:80], n_fights, seed=seed + rnd * 97)
        # Evaluate in chunks of 256 boards (= 8,192 fights/batch!)
        for off in range(0, len(rb), 256):
            sub = rb[off : off + 256]
            evals = evaluate_candidates_batch(
                {"round": rnd, "rating": 450.0}, sub, sched,
                bag_keys=cat.bag_keys, opp_cache=opp_cache, n_threads=n_threads, training=True,
            )
            tot_f += len(sub) * n_fights
            for b, ev in zip(sub, evals):
                wr_map[str(b.get("name"))] = round(float(ev["win_rate"]), 4)
        print(f"[score_train] Round {rnd:2d}: {len(rb):4d} boards | total={tot_f:,} fights | wall={time.perf_counter()-t0:.1f}s", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(wr_map), encoding="utf-8")
    return wr_map


def _sample_examples_from_boards(
    boards_with_w: Sequence[Tuple[dict, float]],
    cat: UniversalCatalogV3,
    tbl: PlacementTableV3,
    rng: random.Random,
    *,
    item_steps_per_board: int = 8,
    bag_steps_per_board: int = 2,
    use_v4_context: bool = False,
) -> List[tuple]:
    """Generate both sequential construction steps AND LNS masked-repair steps (bags + items)."""
    from backpack_v3.fast_ops import fast_build_step_tensors_c
    examples = []
    zero_rem = np.zeros(D_ITEM_FEAT, dtype=np.float32)
    for b, weight in boards_with_w:
        rnd = float(b.get("round") or 16)
        bags = [e for e in (b.get("items") or []) if "at" in e and not e.get("storage") and cat.spec_of(e["id"]).is_bag]
        items = [e for e in (b.get("items") or []) if "at" in e and not e.get("storage") and not cat.spec_of(e["id"]).is_bag]
        if not bags or len(items) < 2:
            continue

        bag_occs = [cat.item_occ_mask(cat.spec_of(bg["id"]), bg["at"][0], bg["at"][1], bg["r"]) for bg in bags]
        full_bag_mask = 0
        for bm in bag_occs:
            full_bag_mask |= bm

        # 1. Bag placement examples (teaches combat-optimal bag clustering & straddle strips!)
        if len(bags) >= 2 and bag_steps_per_board > 0:
            b_idxs = list(range(len(bags)))
            b_idxs.sort(key=lambda i: (-cat.spec_of(bags[i]["id"]).n_cells, rng.random()))
            for _ in range(bag_steps_per_board):
                step_pos = rng.randint(1, len(b_idxs) - 1)
                placed_b = [bags[i] for i in b_idxs[:step_pos]]
                cur_bmask = 0
                for i in b_idxs[:step_pos]:
                    cur_bmask |= bag_occs[i]
                ti = b_idxs[step_pos]
                tb = bags[ti]
                sp = cat.spec_of(tb["id"])
                c_res = fast_build_step_tensors_c(
                    cat, tbl, sp.idx, cur_bmask, 0, placed_b, [],
                    rnd=rnd, n_remaining=len(b_idxs) - step_pos, return_v4_extras=use_v4_context,
                )
                if c_res is None or len(c_res[0]) < 2:
                    continue
                lidx = c_res[0]
                t_mask = bag_occs[ti]
                t_aff, _ = cat.item_aff_masks(sp, tb["at"][0], tb["at"][1], tb["r"])
                cands_u = tbl.cands[sp.idx]
                tk = next((ci for ci, li in enumerate(lidx) if cands_u[li].occ_mask == t_mask and cands_u[li].aff_masks == t_aff), None)
                if tk is None:
                    continue
                if use_v4_context:
                    _, spatial, cf, ow, sw, ctx, ig, bg = c_res
                    rem_b = b_idxs[step_pos + 1 :]
                    rm_f = cat.item_feats[[cat.spec_of(bags[i]["id"]).idx for i in rem_b]].mean(axis=0) if rem_b else zero_rem
                    examples.append((spatial, sp.idx, ctx, cf, ow, sw, tk, weight, ig.astype(np.int16), bg.astype(np.int16), rm_f))
                else:
                    _, spatial, cf, ow, sw, ctx = c_res
                    examples.append((spatial, sp.idx, ctx, cf, ow, sw, tk, weight))

        # 2. Item placement examples (50% sequential prefix + 25% spatial window-hole repair + 25% random k-item repair!)
        item_occs = [cat.item_occ_mask(cat.spec_of(it["id"]), it["at"][0], it["at"][1], it["r"]) for it in items]
        item_sp_idxs = [cat.spec_of(it["id"]).idx for it in items]
        seq_order = sorted(range(len(items)), key=lambda i: (-cat.spec_of(items[i]["id"]).n_cells * 2.0 - sum(cat.spec_of(items[i]["id"]).star_counts) * 0.4, rng.random()))

        for s_i in range(item_steps_per_board):
            mode_i = s_i % 4
            if mode_i in (0, 2):
                pos = rng.randrange(len(seq_order))
                kept_idxs = seq_order[:pos]
                ti = seq_order[pos]
                rem_after = seq_order[pos + 1 :]
                n_rem = len(rem_after) + 1
            elif mode_i == 1:
                wh = rng.choice((3, 4, 4, 5))
                ww = rng.choice((3, 4, 5, 5))
                r0 = rng.randint(0, ROWS - wh)
                c0 = rng.randint(0, COLS - ww)
                wmask = 0
                for rr in range(r0, r0 + wh):
                    for cc in range(c0, c0 + ww):
                        wmask |= 1 << (rr * COLS + cc)
                lifted = [i for i in range(len(items)) if item_occs[i] & wmask]
                if not lifted:
                    k_lift = rng.randint(2, min(12, len(items)))
                    lifted = rng.sample(range(len(items)), k_lift)
                lifted.sort(key=lambda i: (-cat.spec_of(items[i]["id"]).n_cells * 2.0, rng.random()))
                pick_pos = rng.randrange(len(lifted))
                ti = lifted[pick_pos]
                rem_after = lifted[pick_pos + 1 :]
                rem_lifted = set(lifted[pick_pos:])
                kept_idxs = [i for i in range(len(items)) if i not in rem_lifted]
                n_rem = len(rem_lifted)
            else:
                k_lift = rng.randint(1, min(12, len(items)))
                lifted = rng.sample(range(len(items)), k_lift)
                ti = lifted[0]
                rem_after = lifted[1:]
                lifted_set = set(lifted)
                kept_idxs = [i for i in range(len(items)) if i not in lifted_set]
                n_rem = k_lift

            kept_items = [items[i] for i in kept_idxs]
            kept_mask = 0
            for i in kept_idxs:
                kept_mask |= item_occs[i]
            ti_e = items[ti]
            sp = cat.spec_of(ti_e["id"])
            c_res = fast_build_step_tensors_c(
                cat, tbl, sp.idx, full_bag_mask, kept_mask, bags, kept_items,
                rnd=rnd, n_remaining=n_rem, return_v4_extras=use_v4_context,
            )
            if c_res is None or len(c_res[0]) < 2:
                continue
            lidx = c_res[0]
            t_mask = item_occs[ti]
            t_aff, _ = cat.item_aff_masks(sp, ti_e["at"][0], ti_e["at"][1], ti_e["r"])
            cands_u = tbl.cands[sp.idx]
            tk = next((ci for ci, li in enumerate(lidx) if cands_u[li].occ_mask == t_mask and cands_u[li].aff_masks == t_aff), None)
            if tk is None:
                continue
            if use_v4_context:
                _, spatial, cf, ow, sw, ctx, ig, bg = c_res
                rm_f = cat.item_feats[[item_sp_idxs[i] for i in rem_after]].mean(axis=0) if rem_after else zero_rem
                examples.append((spatial, sp.idx, ctx, cf, ow, sw, tk, weight, ig.astype(np.int16), bg.astype(np.int16), rm_f))
            else:
                _, spatial, cf, ow, sw, ctx = c_res
                examples.append((spatial, sp.idx, ctx, cf, ow, sw, tk, weight))
    return examples


def train_spatial_policy(
    out_ckpt: Path,
    *,
    dagger_paths: Sequence[Path] = (),
    include_combat_weighted_train: bool = True,
    corpus: str = "v2",
    max_boards: int = 6000,
    item_steps_per_board: int = 8,
    bag_steps_per_board: int = 2,
    epochs: int = 16,
    batch_size: int = 128,
    lr: float = 1e-3,
    cnn_ch: int = 64,
    d_hidden: int = 256,
    label_smoothing: float = 0.08,
    use_v4_context: bool = False,
    use_v5_attn: bool = False,
    init_ckpt: Optional[Path] = None,
    seed: int = 20261212,
) -> dict:
    """Train SpatialPolicyNet (V3/V4/V5) with combat-WR weighting + AI-discovered elite distillation!"""
    use_v4_context = bool(use_v4_context or use_v5_attn)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    cat = get_catalog_v3()
    tbl = get_placement_table_v3()

    boards_with_w: List[Tuple[dict, float]] = []

    # 1. AI-discovered combat winners from R0/DAgger datasets (HIGHEST weight — genuine superhuman distillation!)
    n_ai_elites = 0
    for dp in dagger_paths:
        if not dp.exists():
            continue
        with dp.open("r", encoding="utf-8") as fin:
            for line in fin:
                row = json.loads(line)
                st = row["state"]
                cands = row["candidates"]
                if len(cands) < 2:
                    continue
                best_c = max(cands, key=lambda c: (c["win_rate"], c["hp_margin"]))
                h_wr = float(cands[0]["win_rate"]) if cands[0].get("origin") == "human_ref" else 0.0
                # Upweight boards discovered by AI search that BEAT humans!
                is_ai_win = (best_c.get("origin") != "human_ref") and (best_c["win_rate"] >= h_wr)
                w = (2.5 if is_ai_win else 1.0) * (0.4 + 1.6 * float(best_c["win_rate"]))
                if int(st.get("round") or 0) >= 13:
                    w *= 1.5
                boards_with_w.append(({**st, "items": best_c["items"], "storage": best_c.get("storage") or []}, w))
                if is_ai_win:
                    n_ai_elites += 1

    # 2. Combat-WR-weighted isolated train boards (strictly filtered/weighted by real v0.7.6 1.1.10 combat WR!)
    if include_combat_weighted_train:
        wr_map: Dict[str, float] = {}
        if corpus in ("v2", "merged"):
            wr_cache_v2 = OUTPUT_V3_DIR / "datasets" / "train_boards_combat_wr_32f.json"
            wr_map.update(score_train_boards_combat_wr(wr_cache_v2, n_fights=32, n_threads=20, seed=seed))
        if corpus in ("1110", "merged"):
            wr_cache_1110 = OUTPUT_V3_DIR / "corpus_1110" / "train_boards_wr_32f.json"
            if wr_cache_1110.exists():
                wr_map.update(json.loads(wr_cache_1110.read_bytes()))
        pool = load_train_pool(corpus=corpus)

        def _class_balanced_pick(rows: List[dict], cap: int) -> List[dict]:
            by_c: Dict[str, List[dict]] = defaultdict(list)
            for b in rows:
                by_c[str(b.get("character") or "Unknown")].append(b)
            for bl in by_c.values():
                # Prioritize Master+ high-WR boards first, randomized within tier
                bl.sort(key=lambda b: (int(float(b.get("rating") or 0) >= 400.0), rng.random()), reverse=True)
            out_p: List[dict] = []
            keys = sorted(by_c.keys())
            idx_c = {k: 0 for k in keys}
            while len(out_p) < cap:
                prog = False
                for k in keys:
                    if idx_c[k] < len(by_c[k]):
                        out_p.append(by_c[k][idx_c[k]])
                        idx_c[k] += 1
                        prog = True
                        if len(out_p) >= cap:
                            break
                if not prog:
                    break
            return out_p

        late_b = [b for b in pool["boards"] if int(b.get("round") or 0) >= 16 and wr_map.get(str(b.get("name")), 0.0) >= 0.45]
        mid_b = [b for b in pool["boards"] if 13 <= int(b.get("round") or 0) <= 15 and wr_map.get(str(b.get("name")), 0.0) >= 0.45]
        early_b = [b for b in pool["boards"] if int(b.get("round") or 0) <= 12 and wr_map.get(str(b.get("name")), 0.0) >= 0.50]
        picked = (
            _class_balanced_pick(late_b, int(max_boards * 0.52))
            + _class_balanced_pick(mid_b, int(max_boards * 0.30))
            + _class_balanced_pick(early_b, int(max_boards * 0.18))
        )
        for b in picked:
            wr = float(wr_map.get(str(b.get("name")), 0.5))
            # Exponential combat-WR weighting (AWR): 80%-WR layouts get ~5x weight of 45%-WR layouts!
            w = math.exp(3.5 * (wr - 0.55))
            if float(b.get("rating") or 0.0) >= 400.0:
                w *= 1.35
            boards_with_w.append((b, w))

    print(f"[spatial_policy] Training pool (corpus={corpus}): {len(boards_with_w)} boards (AI-discovered superhuman winners={n_ai_elites})", flush=True)
    t0 = time.perf_counter()
    examples = _sample_examples_from_boards(
        boards_with_w, cat, tbl, rng,
        item_steps_per_board=item_steps_per_board,
        bag_steps_per_board=bag_steps_per_board,
        use_v4_context=use_v4_context,
    )
    print(f"[spatial_policy] Generated {len(examples):,} training steps in {time.perf_counter()-t0:.1f}s (v4={use_v4_context}, v5={use_v5_attn})", flush=True)

    rng.shuffle(examples)
    n_val = min(20000, max(500, len(examples) // 14))
    val_ex = examples[:n_val]
    tr_ex = examples[n_val:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    if init_ckpt is not None and init_ckpt.exists():
        model, _, _ = load_spatial_policy(init_ckpt, device=device)
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.12
        model.emb_drop.p = 0.24
    else:
        model = SpatialPolicyNetV3(
            cat.n_items, cnn_ch=cnn_ch, d_hidden=d_hidden, dropout=0.14,
            use_v4_context=use_v4_context, use_v5_attn=use_v5_attn,
        ).to(device)

    arch_s = "V5" if use_v5_attn else ("V4" if use_v4_context else "V3")
    print(f"[spatial_policy] SpatialPolicyNet({arch_s}) params: {sum(p.numel() for p in model.parameters()):,} on {device}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)

    def _collate(sub):
        bsz = len(sub)
        k_max = max(x[3].shape[0] for x in sub)
        sp_arr = np.stack([x[0] for x in sub], axis=0)
        idx_arr = np.array([x[1] for x in sub], dtype=np.int64)
        if_arr = cat.item_feats[idx_arr]
        ctx_arr = np.stack([x[2] for x in sub], axis=0)
        cf_arr = np.zeros((bsz, k_max, D_POL_CAND), dtype=np.float32)
        ow_arr = np.zeros((bsz, k_max, 63), dtype=np.float32)
        sw_arr = np.zeros((bsz, k_max, 63), dtype=np.float32)
        cmask = np.zeros((bsz, k_max), dtype=bool)
        tgt = np.array([x[6] for x in sub], dtype=np.int64)
        wts = np.array([x[7] for x in sub], dtype=np.float32)
        for bi, x in enumerate(sub):
            kk = x[3].shape[0]
            cf_arr[bi, :kk] = x[3]
            ow_arr[bi, :kk] = x[4]
            sw_arr[bi, :kk] = x[5]
            cmask[bi, :kk] = True
        ig_t = bg_t = rm_t = None
        if use_v4_context:
            ig_arr = np.stack([x[8] for x in sub], axis=0).astype(np.int64) + 1
            bg_arr = np.stack([x[9] for x in sub], axis=0).astype(np.int64) + 1
            rm_arr = np.stack([x[10] for x in sub], axis=0).astype(np.float32)
            ig_t = torch.from_numpy(ig_arr).to(device, non_blocking=True)
            bg_t = torch.from_numpy(bg_arr).to(device, non_blocking=True)
            rm_t = torch.from_numpy(rm_arr).to(device, non_blocking=True)
        return (
            torch.from_numpy(sp_arr).to(device, non_blocking=True),
            torch.from_numpy(idx_arr).to(device, non_blocking=True),
            torch.from_numpy(if_arr).to(device, non_blocking=True),
            torch.from_numpy(ctx_arr).to(device, non_blocking=True),
            torch.from_numpy(cf_arr).to(device, non_blocking=True),
            torch.from_numpy(ow_arr).to(device, non_blocking=True),
            torch.from_numpy(sw_arr).to(device, non_blocking=True),
            torch.from_numpy(cmask).to(device, non_blocking=True),
            torch.from_numpy(tgt).to(device, non_blocking=True),
            torch.from_numpy(wts).to(device, non_blocking=True),
            ig_t, bg_t, rm_t,
        )

    best_vloss = 1e9
    best_m = {}
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(tr_ex)
        losses = []
        t_ep = time.perf_counter()
        for i in range(0, len(tr_ex), batch_size):
            sp_t, idx_t, if_t, ctx_t, cf_t, ow_t, sw_t, cm_t, tgt_t, w_t, ig_t, bg_t, rm_t = _collate(tr_ex[i : i + batch_size])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(sp_t, idx_t, if_t, ctx_t, cf_t, ow_t, sw_t, ig_t, bg_t, rm_t).float()
                logits = logits.masked_fill(~cm_t, -1e4)
                log_p = F.log_softmax(logits, dim=-1)
                nll = -log_p.gather(1, tgt_t.unsqueeze(1)).squeeze(1)
                if label_smoothing > 0.0:
                    valid_f = cm_t.float()
                    smooth = -(log_p.masked_fill(~cm_t, 0.0) * valid_f).sum(dim=-1) / valid_f.sum(dim=-1).clamp(min=1.0)
                    per_ex = (1.0 - label_smoothing) * nll + label_smoothing * smooth
                else:
                    per_ex = nll
                loss = (per_ex * w_t).sum() / w_t.sum().clamp(min=1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()

        model.eval()
        top1_ok, top3_ok, tot = 0, 0, 0
        vloss_sum = 0.0
        with torch.inference_mode():
            for i in range(0, len(val_ex), batch_size):
                sp_t, idx_t, if_t, ctx_t, cf_t, ow_t, sw_t, cm_t, tgt_t, _, ig_t, bg_t, rm_t = _collate(val_ex[i : i + batch_size])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = model(sp_t, idx_t, if_t, ctx_t, cf_t, ow_t, sw_t, ig_t, bg_t, rm_t).float()
                    logits = logits.masked_fill(~cm_t, -1e4)
                    vl = F.cross_entropy(logits, tgt_t, reduction="sum")
                vloss_sum += float(vl.item())
                top1_ok += int((logits.argmax(dim=-1) == tgt_t).sum().item())
                top3 = logits.topk(min(3, logits.shape[-1]), dim=-1).indices
                top3_ok += int((top3 == tgt_t.unsqueeze(-1)).any(dim=-1).sum().item())
                tot += len(tgt_t)
        acc1 = top1_ok / max(1, tot)
        acc3 = top3_ok / max(1, tot)
        vloss = vloss_sum / max(1, tot)
        mark = ""
        if vloss < best_vloss:
            best_vloss = vloss
            best_m = {"val_loss": round(vloss, 4), "val_top1": round(acc1, 4), "val_top3": round(acc3, 4), "epoch": ep, "n_examples": len(examples)}
            save_spatial_policy(model, out_ckpt, meta=best_m)
            mark = " *BEST*"
        print(f"[pol ep {ep:02d}/{epochs}] loss={np.mean(losses):.4f} ({time.perf_counter()-t_ep:.1f}s) | val_loss={vloss:.4f} val_top1={acc1*100:.2f}% val_top3={acc3*100:.2f}%{mark}", flush=True)

    print("BEST SPATIAL POLICY:", json.dumps(best_m, indent=2), flush=True)
    return best_m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=CKPT_V3_DIR / "spatial_policy_r0.pt")
    ap.add_argument("--dagger", type=str, default="")
    ap.add_argument("--no-train-pool", action="store_true")
    ap.add_argument("--max-boards", type=int, default=6000)
    ap.add_argument("--item-steps", type=int, default=8)
    ap.add_argument("--bag-steps", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--cnn-ch", type=int, default=64)
    ap.add_argument("--d-hidden", type=int, default=256)
    ap.add_argument("--label-smoothing", type=float, default=0.08)
    ap.add_argument("--v4", action="store_true", help="Enable V4 Placed-Item/Bag Identity Grids + Remaining-Inventory Context")
    ap.add_argument("--v5", action="store_true", help="Enable V5 Global 63-cell 2D Transformer Attention on top of V4")
    ap.add_argument("--corpus", choices=["v2", "1110", "merged"], default="v2")
    ap.add_argument("--init", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()

    dpaths = [Path(p.strip()) for p in args.dagger.split(",") if p.strip()]
    train_spatial_policy(
        args.out,
        dagger_paths=dpaths,
        include_combat_weighted_train=not args.no_train_pool,
        corpus=args.corpus,
        max_boards=args.max_boards,
        item_steps_per_board=args.item_steps,
        bag_steps_per_board=args.bag_steps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        cnn_ch=args.cnn_ch,
        d_hidden=args.d_hidden,
        label_smoothing=args.label_smoothing,
        use_v4_context=args.v4,
        use_v5_attn=args.v5,
        init_ckpt=args.init,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
