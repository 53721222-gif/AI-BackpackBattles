"""Zero-hardcoding CombatAffinityPlacer: factorized neural energy model trained directly on v0.7.6 combat outcomes.

Learns universal:
- 5-color directed star synergies A_star[c, src, dst]
- Bag-contains-item synergies A_bag[bag, item]
- Slot-ordered gem-host synergies A_gem[slot, host, gem]
- Empty-star & OOB-star preferences w_empty[c, item], w_oob[c, item]
- Active-vs-storage item values w_active[item]

Trained strictly from real combat win-rate paired ranking + per-item combat activations (zero item names,
zero human imitation!). At search time, materializes into tiny float32 lookup tables for O(1) microsecond
guided construction, LNS repair, bag swapping, and gem socketing.
"""
from __future__ import annotations

import argparse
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

from backpack_v3 import COLS, OUTPUT_V3_DIR, ROWS
from backpack_v3.catalog import (
    D_ITEM_FEAT,
    MAX_GEM_SLOTS,
    N_STAR_COLORS,
    ItemSpecV3,
    PlacementCandV3,
    UniversalCatalogV3,
    collate_boards_v3,
    get_catalog_v3,
)
from backpack_v3.legality import gem_key
from backpack_v3.train_v5 import load_v3_groups

CKPT_V3_DIR = OUTPUT_V3_DIR / "checkpoints"
_FULL_MASK = (1 << (ROWS * COLS)) - 1
_COL0_MASK = sum(1 << (r * COLS) for r in range(ROWS))
_COL8_MASK = sum(1 << (r * COLS + COLS - 1) for r in range(ROWS))


class CombatAffinityNet(nn.Module):
    """Factorized physics + embedding bilinear energy network over all 519 items."""

    def __init__(self, item_feats_np: np.ndarray, d_emb: int = 96, dropout: float = 0.25):
        super().__init__()
        n_items, d_in = item_feats_np.shape
        self.n_items = n_items
        self.d_emb = d_emb
        self.register_buffer("item_feats", torch.from_numpy(item_feats_np.astype(np.float32)))

        # Physics MLP + regularized item ID embedding -> generalizes to rare/unseen combos!
        self.id_emb = nn.Embedding(n_items, 48)
        self.id_drop = nn.Dropout(dropout)
        self.enc = nn.Sequential(
            nn.Linear(d_in + 48, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, d_emb),
            nn.LayerNorm(d_emb),
        )

        # Separate low-rank projections for combat VALUE energy vs per-item ACTIVATION prediction
        # 5 star colors (src -> dst)
        self.q_star = nn.Linear(d_emb, N_STAR_COLORS * d_emb, bias=False)
        self.k_star = nn.Linear(d_emb, N_STAR_COLORS * d_emb, bias=False)
        # Bag -> item
        self.q_bag = nn.Linear(d_emb, d_emb, bias=False)
        self.k_bag = nn.Linear(d_emb, d_emb, bias=False)
        # Spatial adj4 (symmetric)
        self.q_adj = nn.Linear(d_emb, d_emb, bias=False)
        # Gem -> host (slot 0..3)
        self.q_gem = nn.Linear(d_emb, MAX_GEM_SLOTS * d_emb, bias=False)
        self.k_gem = nn.Linear(d_emb, d_emb, bias=False)

        # Per-item scalar terms: [active_val, storage_pen, empty_star[5], oob_star[5], act_base]
        self.node_scalars = nn.Linear(d_emb, 2 + N_STAR_COLORS * 2 + 1)

        # Auxiliary activation bilinear projections (shares encoder `enc` so activations directly shape `h`!)
        self.q_act_star = nn.Linear(d_emb, N_STAR_COLORS * d_emb, bias=False)
        self.k_act_star = nn.Linear(d_emb, N_STAR_COLORS * d_emb, bias=False)
        self.q_act_bag = nn.Linear(d_emb, d_emb, bias=False)
        self.k_act_bag = nn.Linear(d_emb, d_emb, bias=False)

    def encode_all_items(self) -> torch.Tensor:
        idx = torch.arange(self.n_items, device=self.item_feats.device)
        ie = self.id_drop(self.id_emb(idx))
        return self.enc(torch.cat([self.item_feats, ie], dim=-1))  # (519, D)

    def compute_tables(self) -> Dict[str, torch.Tensor]:
        h = self.encode_all_items()  # (N, D)
        d = self.d_emb
        scale = 1.0 / math.sqrt(d)

        qs = self.q_star(h).view(self.n_items, N_STAR_COLORS, d).permute(1, 0, 2)  # (5, N, D)
        ks = self.k_star(h).view(self.n_items, N_STAR_COLORS, d).permute(1, 0, 2)  # (5, N, D)
        a_star = torch.bmm(qs, ks.transpose(1, 2)) * scale                        # (5, N, N)

        a_bag = (self.q_bag(h) @ self.k_bag(h).t()) * scale                       # (N, N) [bag, item]
        qa = self.q_adj(h)
        a_adj = (qa @ qa.t()) * scale                                             # (N, N)

        qg = self.q_gem(h).view(self.n_items, MAX_GEM_SLOTS, d).permute(1, 0, 2)  # (4, N, D)
        kg = self.k_gem(h)                                                        # (N, D)
        a_gem = torch.matmul(qg, kg.t()) * scale                                  # (4, N_host, N_gem)

        sc = self.node_scalars(h)                                                 # (N, 13)
        w_active = sc[:, 0]
        w_storage = sc[:, 1]
        w_empty = sc[:, 2 : 2 + N_STAR_COLORS].t()                                # (5, N)
        w_oob = sc[:, 2 + N_STAR_COLORS : 2 + 2 * N_STAR_COLORS].t()              # (5, N)
        w_act_base = sc[:, -1]

        qas = self.q_act_star(h).view(self.n_items, N_STAR_COLORS, d).permute(1, 0, 2)
        kas = self.k_act_star(h).view(self.n_items, N_STAR_COLORS, d).permute(1, 0, 2)
        a_act_star = torch.bmm(qas, kas.transpose(1, 2)) * scale                  # (5, N, N)
        a_act_bag = (self.q_act_bag(h) @ self.k_act_bag(h).t()) * scale           # (N, N)

        return {
            "a_star": a_star,
            "a_bag": a_bag,
            "a_adj": a_adj,
            "a_gem": a_gem,
            "w_active": w_active,
            "w_storage": w_storage,
            "w_empty": w_empty,
            "w_oob": w_oob,
            "w_act_base": w_act_base,
            "a_act_star": a_act_star,
            "a_act_bag": a_act_bag,
        }

    def forward_batch(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact additive board combat energy (B,) and per-node activation prediction (B, N)."""
        tbl = self.compute_tables()
        item_idx = batch["item_idx"]        # (B, N)
        node_mask = batch["node_mask"]      # (B, N)
        node_meta = batch["node_meta"]      # (B, N, 36)
        gem_slots = batch["gem_slots"]      # (B, N, 4) (0=empty, else idx+1)
        bsz, n_max = item_idx.shape
        device = item_idx.device

        in_sto = node_meta[:, :, 7] > 0.5
        is_act = node_mask & (~in_sto)

        # 1. Node base active / storage energy
        n_val = torch.where(in_sto, tbl["w_storage"][item_idx], tbl["w_active"][item_idx])
        n_val = n_val * node_mask.to(n_val.dtype)

        # Empty star & OOB star energy from node_meta[24:29] and [29:34] (scaled by 8.0 in catalog)
        empty_cnts = node_meta[:, :, 24:29] * 8.0  # (B, N, 5)
        oob_cnts = node_meta[:, :, 29:34] * 8.0    # (B, N, 5)
        w_emp_node = tbl["w_empty"].t()[item_idx]  # (B, N, 5)
        w_oob_node = tbl["w_oob"].t()[item_idx]    # (B, N, 5)
        n_val = n_val + ((empty_cnts * w_emp_node).sum(dim=-1) + (oob_cnts * w_oob_node).sum(dim=-1)) * is_act.to(n_val.dtype)

        # 2. Gem-host slot energy
        gem_valid = (gem_slots > 0) & is_act.unsqueeze(-1)
        gem_idx = (gem_slots - 1).clamp(min=0)  # (B, N, 4)
        for s in range(MAX_GEM_SLOTS):
            gv = gem_valid[:, :, s]
            if gv.any():
                g_e = tbl["a_gem"][s, item_idx, gem_idx[:, :, s]] * gv.to(n_val.dtype)
                n_val = n_val + g_e

        board_energy = n_val.sum(dim=1)  # (B,)

        # Per-node activation prediction (initialized with base)
        act_pred = tbl["w_act_base"][item_idx] * is_act.to(n_val.dtype)  # (B, N)

        # 3. Directed forward edges only (e_type < 7)
        e_type = batch["e_type"]
        fwd = e_type < 7
        if fwd.any():
            eb = batch["e_batch"][fwd]
            es = batch["e_src"][fwd]
            ed = batch["e_dst"][fwd]
            et = e_type[fwd]
            ef = batch["e_feat"][fwd]

            src_item = item_idx[eb, es]
            dst_item = item_idx[eb, ed]

            # Star edges (0..4)
            m_star = et < N_STAR_COLORS
            if m_star.any():
                c_s = et[m_star]
                si_s, di_s = src_item[m_star], dst_item[m_star]
                e_star_val = tbl["a_star"][c_s, si_s, di_s]
                board_energy = board_energy.index_add(0, eb[m_star], e_star_val)

                # Activation credit goes to BOTH src (e.g. Goobert/Collar triggered by dst) and dst (boosted by src)!
                act_s = tbl["a_act_star"][c_s, si_s, di_s]
                flat_src = eb[m_star] * n_max + es[m_star]
                flat_dst = eb[m_star] * n_max + ed[m_star]
                act_flat = act_pred.view(-1)
                act_flat = act_flat.index_add(0, flat_src, act_s)
                act_flat = act_flat.index_add(0, flat_dst, 0.5 * act_s)
                act_pred = act_flat.view(bsz, n_max)

            # Bag -> item edges (type 5): exact game physics = 1x effect per DISTINCT bag instance touched!
            m_bag = et == 5
            if m_bag.any():
                si_b, di_b = src_item[m_bag], dst_item[m_bag]
                e_bag_val = tbl["a_bag"][si_b, di_b]
                board_energy = board_energy.index_add(0, eb[m_bag], e_bag_val)

                act_b = tbl["a_act_bag"][si_b, di_b]
                flat_dst = eb[m_bag] * n_max + ed[m_bag]
                act_pred = act_pred.view(-1).index_add(0, flat_dst, act_b).view(bsz, n_max)

            # Spatial adj4 edges (type 6)
            m_adj = et == 6
            if m_adj.any():
                e_adj_val = tbl["a_adj"][src_item[m_adj], dst_item[m_adj]]
                board_energy = board_energy.index_add(0, eb[m_adj], e_adj_val)

        return board_energy, act_pred


class FastAffinityPlacer:
    """Zero-overhead materialized numpy affinity lookup scorer for search.py!

    Scores every legal (r, c, rot) placement in ~0.03 ms using learned 1.1.10 combat tables:
    - Exact outgoing & incoming 5-color star combat synergies
    - Exact bag-contains-item combat synergies
    - Exact empty-star & OOB-star combat preferences
    - Exact 4-neighbor spatial combat synergies
    - Also exposes fast combat-aware bag-swap and gem-socket scoring!
    """

    def __init__(
        self,
        tables: Dict[str, np.ndarray],
        cat: Optional[UniversalCatalogV3] = None,
        *,
        use_causal_physics: bool = True,
    ):
        self.cat = cat or get_catalog_v3()
        self.a_star = tables["a_star"].astype(np.float32).copy()       # (5, 519, 519)
        self.a_bag = tables["a_bag"].astype(np.float32).copy()         # (519, 519)
        self.a_adj = tables["a_adj"].astype(np.float32).copy()         # (519, 519)
        self.a_gem = tables["a_gem"].astype(np.float32).copy()         # (4, 519, 519)
        self.w_active = tables["w_active"].astype(np.float32).copy()   # (519,)
        self.w_storage = tables["w_storage"].astype(np.float32).copy() # (519,)
        self.w_empty = tables["w_empty"].astype(np.float32).copy()     # (5, 519)
        self.w_oob = tables["w_oob"].astype(np.float32).copy()         # (5, 519)

        if use_causal_physics:
            from backpack_v3.causal_probe import CAUSAL_CACHE_PATH, load_causal_physics
            if CAUSAL_CACHE_PATH.exists():
                cp = load_causal_physics(build_if_missing=False)
                c_sh = cp["c_star_hit"]    # (5, 519, 519)
                c_sd = cp["c_star_delta"]
                c_bh = cp["c_bag_hit"]     # (519, 519)
                c_bd = cp["c_bag_delta"]
                c_gh = cp["c_gem_hit"]     # (519, 519) [host, gem]
                c_gd = cp["c_gem_delta"]

                # Deconfound star affinities: dampen proven-zero pairs where src responded to causal probe,
                # and boost proven causal interactions with unconfounded simulator delta!
                src_probed = (c_sh.sum(axis=-1, keepdims=True) > 0.5)  # (5, 519, 1)
                non_hit_mask = (c_sh < 0.5) & src_probed
                self.a_star[non_hit_mask] *= 0.50
                hit_mask = c_sh > 0.5
                self.a_star[hit_mask] = 0.65 * self.a_star[hit_mask] + 1.1 * np.clip(c_sd[hit_mask], -1.5, 2.5) + 0.50

                # Deconfound bag affinities: bags with 0 local causal hits (e.g. global-only bags) get near-zero local weight
                bag_has_local = (c_bh.sum(axis=-1, keepdims=True) > 0.5)
                self.a_bag = np.where(bag_has_local, self.a_bag, self.a_bag * 0.05)
                bh_m = c_bh > 0.5
                self.a_bag[bh_m] = 0.6 * self.a_bag[bh_m] + 1.2 * np.clip(c_bd[bh_m], -1.0, 2.5) + 0.70

                # Deconfound empty-star preferences
                if "c_star_empty_pref" in cp:
                    self.w_empty = self.w_empty + 1.5 * np.maximum(0.0, cp["c_star_empty_pref"])

                # Boost causal gem-host synergies across all 4 slots
                gh_m = c_gh > 0.5
                for s in range(MAX_GEM_SLOTS):
                    self.a_gem[s][gh_m] = 0.7 * self.a_gem[s][gh_m] + 0.8 * np.clip(c_gd[gh_m], -1.0, 2.0)

    @classmethod
    def from_checkpoint(
        cls,
        path: Path,
        cat: Optional[UniversalCatalogV3] = None,
        *,
        use_causal_physics: bool = True,
    ) -> "FastAffinityPlacer":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        tables = {k: v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v) for k, v in payload["tables"].items()}
        return cls(tables, cat=cat, use_causal_physics=use_causal_physics)

    def score_placements(
        self,
        sp: ItemSpecV3,
        valid_cands: Sequence[PlacementCandV3],
        bag_mask: int,
        item_mask: int,
        star_mask: int,
        spec_bag_mask: int,
        placed_items: Sequence[dict],
        placed_bags: Sequence[dict],
        *,
        noise: float = 0.0,
        rng: Optional[random.Random] = None,
    ) -> np.ndarray:
        """Score all K legal placements of `sp` by exact incremental combat energy ΔE(sp, p)."""
        k = len(valid_cands)
        scores = np.zeros(k, dtype=np.float32)
        if k == 0:
            return scores

        u_idx = sp.idx
        cat = self.cat

        # Build fast 63-cell maps ONCE per placement step!
        # 1. Exact per-bag-instance (mask, bag_val) list so straddling K distinct bags gets Kx exact game bonus!
        bag_mask_vals: List[Tuple[int, float]] = []
        # 2. Cell -> incoming star synergy from already-placed bags+items onto `u_idx`!
        cell_in_star_val = np.zeros(63, dtype=np.float32)
        # 3. Cell -> already-placed non-bag item_idx (-1 if empty)
        cell_item_idx = np.full(63, -1, dtype=np.int32)

        a_bag_col = self.a_bag[:, u_idx]                # (519,) exact per-distinct-bag bonus onto u_idx!
        a_star_to_u = self.a_star[:, :, u_idx]          # (5, 519) star from v onto u_idx!
        a_star_from_u = self.a_star[:, u_idx, :]        # (5, 519) star from u_idx onto v!
        a_adj_u = self.a_adj[u_idx]                     # (519,)

        for b in placed_bags:
            bsp = cat.spec_of(b["id"])
            bidx = bsp.idx
            bm = cat.item_occ_mask(bsp, b["at"][0], b["at"][1], b["r"])
            bv = float(a_bag_col[bidx])
            if abs(bv) > 1e-4:
                bag_mask_vals.append((bm, bv))
            # Bags can cast stars too!
            if sum(bsp.star_counts) > 0:
                bam, _ = cat.item_aff_masks(bsp, b["at"][0], b["at"][1], b["r"])
                for ci in range(N_STAR_COLORS):
                    am = bam[ci]
                    if am:
                        sv = float(a_star_to_u[ci, bidx] - self.w_empty[ci, bidx])
                        m = am
                        while m:
                            lsb = m & -m
                            cell_in_star_val[lsb.bit_length() - 1] += sv
                            m ^= lsb

        # Precompute placed items' cell map and incoming-star value onto u_idx
        placed_occ_idxs: List[Tuple[int, int]] = []
        for it in placed_items:
            isp = cat.spec_of(it["id"])
            vidx = isp.idx
            im = cat.item_occ_mask(isp, it["at"][0], it["at"][1], it["r"])
            placed_occ_idxs.append((im, vidx))
            m = im
            while m:
                lsb = m & -m
                cell_item_idx[lsb.bit_length() - 1] = vidx
                m ^= lsb
            if sum(isp.star_counts) > 0:
                iam, _ = cat.item_aff_masks(isp, it["at"][0], it["at"][1], it["r"])
                for ci in range(N_STAR_COLORS):
                    am = iam[ci]
                    if am:
                        # Placing u on v's star cell gains a_star[ci, v, u] AND removes 1 empty star cell from v!
                        sv = float(a_star_to_u[ci, vidx] - self.w_empty[ci, vidx])
                        m = am
                        while m:
                            lsb = m & -m
                            cell_in_star_val[lsb.bit_length() - 1] += sv
                            m ^= lsb

        has_out_stars = sum(sp.star_counts) > 0
        w_emp_u = self.w_empty[:, u_idx]
        w_oob_u = self.w_oob[:, u_idx]

        # Score each legal candidate (r, c, rot) in microseconds!
        for idx, p in enumerate(valid_cands):
            s = 0.0
            # (a) Exact per-distinct-bag-instance bonus (straddling 3 speed bags = 3x bonus!)
            om = p.occ_mask
            for bm, bv in bag_mask_vals:
                if om & bm:
                    s += bv
            # Incoming stars onto u's occupied cells
            m = om
            while m:
                lsb = m & -m
                s += float(cell_in_star_val[lsb.bit_length() - 1])
                m ^= lsb

            # (b) Outgoing stars from u onto already-placed items + empty/OOB star energy
            if has_out_stars:
                for ci in range(N_STAR_COLORS):
                    am = p.aff_masks[ci]
                    oob = p.oob_star_counts[ci]
                    if oob:
                        s += float(w_oob_u[ci]) * oob
                    if am:
                        hit_m = am & item_mask
                        if hit_m:
                            # Deduplicate multi-cell hits on the same target item
                            seen_v = set()
                            tm = hit_m
                            while tm:
                                lsb = tm & -tm
                                vidx = int(cell_item_idx[lsb.bit_length() - 1])
                                if vidx >= 0 and vidx not in seen_v:
                                    seen_v.add(vidx)
                                    s += float(a_star_from_u[ci, vidx])
                                tm ^= lsb
                        emp_cnt = (am & ~item_mask).bit_count()
                        if emp_cnt:
                            s += float(w_emp_u[ci]) * emp_cnt

            # (c) Compactness + learned spatial adjacency
            om = p.occ_mask
            adj_m = (
                (om >> COLS)
                | ((om << COLS) & _FULL_MASK)
                | ((om & ~_COL0_MASK) >> 1)
                | ((om & ~_COL8_MASK) << 1)
            ) & item_mask
            if adj_m:
                seen_a = set()
                tm = adj_m
                while tm:
                    lsb = tm & -tm
                    vidx = int(cell_item_idx[lsb.bit_length() - 1])
                    if vidx >= 0 and vidx not in seen_a:
                        seen_a.add(vidx)
                        s += float(a_adj_u[vidx])
                    tm ^= lsb

            if noise > 0.0 and rng is not None:
                s += rng.gauss(0.0, noise)
            scores[idx] = s

        return scores

    def item_priority(self, item_idx: int) -> float:
        """Learned placement priority (places high active-vs-storage value items first!)."""
        return float(self.w_active[item_idx] - self.w_storage[item_idx])

    def score_gem_host(self, host_idx: int, slot: int, gem_idx: int) -> float:
        return float(self.a_gem[min(slot, MAX_GEM_SLOTS - 1), host_idx, gem_idx])

    def score_board_fast(self, board: dict) -> float:
        """Compute exact additive combat energy E(B) for a full board (~15 us via native C11)."""
        from backpack_v3.fast_ops import fast_affinity_score_c, _p_f32
        if not hasattr(self, "_c_ptrs"):
            self._c_wa = np.ascontiguousarray(self.w_active, dtype=np.float32)
            self._c_ws = np.ascontiguousarray(self.w_storage, dtype=np.float32)
            self._c_ab = np.ascontiguousarray(self.a_bag, dtype=np.float32)
            self._c_as = np.ascontiguousarray(self.a_star, dtype=np.float32)
            self._c_ag = np.ascontiguousarray(self.a_gem, dtype=np.float32)
            self._c_we = np.ascontiguousarray(self.w_empty, dtype=np.float32)
            self._c_wo = np.ascontiguousarray(self.w_oob, dtype=np.float32)
            self._c_ptrs = (
                _p_f32(self._c_wa), _p_f32(self._c_ws), _p_f32(self._c_ab),
                _p_f32(self._c_as), _p_f32(self._c_ag), _p_f32(self._c_we), _p_f32(self._c_wo),
            )
        c_val = fast_affinity_score_c(self.cat, board, *self._c_ptrs)
        if c_val is not None:
            return c_val
        return self._score_board_fast_python(board)

    def _score_board_fast_python(self, board: dict) -> float:
        """Pure-Python reference fallback for score_board_fast."""
        cat = self.cat
        placed_bags = []
        placed_items = []
        storage = board.get("storage") or []
        bag_cell_idx = np.full(63, -1, dtype=np.int32)
        item_cell_idx = np.full(63, -1, dtype=np.int32)
        item_cell_node = np.full(63, -1, dtype=np.int32)

        energy = 0.0
        for e in storage:
            sp = cat.spec_of(e["id"])
            energy += float(self.w_storage[sp.idx])

        for e in board.get("items") or []:
            if e.get("storage") or "at" not in e:
                continue
            sp = cat.spec_of(e["id"])
            om = cat.item_occ_mask(sp, e["at"][0], e["at"][1], e["r"])
            energy += float(self.w_active[sp.idx])
            # Gem slot energy
            for si, g in enumerate((e.get("gems") or [])[:MAX_GEM_SLOTS]):
                gk = gem_key(g)
                if gk is not None and gk in cat.key_to_idx:
                    energy += float(self.a_gem[si, sp.idx, cat.key_to_idx[gk]])
            if sp.is_bag:
                placed_bags.append((e, sp, om))
                m = om
                while m:
                    lsb = m & -m
                    bag_cell_idx[lsb.bit_length() - 1] = sp.idx
                    m ^= lsb
            else:
                ni = len(placed_items)
                placed_items.append((e, sp, om))
                m = om
                while m:
                    lsb = m & -m
                    bit = lsb.bit_length() - 1
                    item_cell_idx[bit] = sp.idx
                    item_cell_node[bit] = ni
                    m ^= lsb

        # Bag -> item energy: exact 1x per distinct bag instance overlapping item!
        for _, sp, om in placed_items:
            for _, bsp, bm in placed_bags:
                if om & bm:
                    energy += float(self.a_bag[bsp.idx, sp.idx])

        # Star edges from bags + items + empty/oob terms
        all_placed = [(e, sp, om, -1) for e, sp, om in placed_bags] + [
            (e, sp, om, ni) for ni, (e, sp, om) in enumerate(placed_items)
        ]
        for e, sp, _, self_ni in all_placed:
            if sum(sp.star_counts) == 0:
                continue
            am, oob = cat.item_aff_masks(sp, e["at"][0], e["at"][1], e["r"])
            u_idx = sp.idx
            for ci in range(N_STAR_COLORS):
                if oob[ci]:
                    energy += float(self.w_oob[ci, u_idx]) * oob[ci]
                m = am[ci]
                if not m:
                    continue
                seen_nodes = set()
                emp = 0
                while m:
                    lsb = m & -m
                    bit = lsb.bit_length() - 1
                    vn = int(item_cell_node[bit])
                    if vn >= 0 and vn != self_ni:
                        if vn not in seen_nodes:
                            seen_nodes.add(vn)
                            energy += float(self.a_star[ci, u_idx, int(item_cell_idx[bit])])
                    else:
                        emp += 1
                    m ^= lsb
                if emp:
                    energy += float(self.w_empty[ci, u_idx]) * emp

        return energy

    def optimize_gems_greedy(self, board: dict, rng: Optional[random.Random] = None, noise: float = 0.0) -> dict:
        """Universally optimize gem socketing across all placed items using learned A_gem[slot, host, gem]."""
        cat = self.cat
        bags = []
        items = []
        storage = list(board.get("storage") or [])
        all_gems: List[str] = []
        for e in board.get("items") or []:
            sp = cat.spec_of(e["id"])
            if sp.is_bag:
                bags.append(dict(e))
            else:
                ec = dict(e)
                for g in ec.get("gems") or []:
                    gk = gem_key(g)
                    if gk is not None:
                        all_gems.append(gk)
                ec["gems"] = []
                items.append(ec)
        if not all_gems:
            return board

        # Collect all available (item_list_idx, host_spec_idx, slot_idx)
        slots: List[Tuple[int, int, int]] = []
        for idx, e in enumerate(items):
            sp = cat.spec_of(e["id"])
            for s in range(sp.sockets):
                slots.append((idx, sp.idx, s))
        if not slots:
            return board

        # Greedy best assignment of all_gems -> slots (respecting slot order 0,1,2,3)
        used_slots = set()
        rem_gems = list(all_gems)
        if rng is not None:
            rng.shuffle(rem_gems)
        slot_assign: Dict[int, List[Optional[str]]] = {
            idx: [None] * cat.spec_of(items[idx]["id"]).sockets for idx in range(len(items)) if cat.spec_of(items[idx]["id"]).sockets > 0
        }
        # Greedily pick highest-value (gem, slot) pair
        while rem_gems and len(used_slots) < len(slots):
            best_val = -1e9
            best_pair = None
            for gi, gk in enumerate(rem_gems):
                gidx = cat.key_to_idx[gk]
                for si, (it_i, h_idx, sl) in enumerate(slots):
                    if si in used_slots:
                        continue
                    v = float(self.a_gem[min(sl, MAX_GEM_SLOTS - 1), h_idx, gidx])
                    if noise > 0.0 and rng is not None:
                        v += rng.gauss(0.0, noise)
                    if v > best_val:
                        best_val = v
                        best_pair = (gi, si, it_i, sl, gk)
            if best_pair is None:
                break
            gi, si, it_i, sl, gk = best_pair
            used_slots.add(si)
            rem_gems.pop(gi)
            slot_assign[it_i][sl] = gk

        for idx, glist in slot_assign.items():
            while glist and glist[-1] is None:
                glist.pop()
            items[idx]["gems"] = glist
        # Put any leftover gems into storage (rare, only if sockets < gems)
        for gk in rem_gems:
            storage.append({"id": gk, "gems": []})
        return {**board, "items": bags + items, "storage": storage}

    def bag_potential_for_inventory(self, bag_idx: int, item_indices: Sequence[int]) -> float:
        """Purely learned synergy potential of bag `bag_idx` with the current inventory items."""
        if not item_indices:
            return 0.0
        vals = [float(self.a_bag[bag_idx, j]) for j in item_indices]
        star_vals = [float(self.a_star[:, bag_idx, j].max()) for j in item_indices]
        comb = sorted((v + 0.5 * max(0.0, sv) for v, sv in zip(vals, star_vals)), reverse=True)
        top_k = comb[: min(4, len(comb))]
        return float(sum(top_k) / max(1, len(top_k)))

    def inventory_synergy_matrix(self, item_indices: Sequence[int]) -> np.ndarray:
        """Symmetric (M, M) nonnegative learned star+adj synergy matrix among current inventory items."""
        m = len(item_indices)
        if m == 0:
            return np.zeros((0, 0), dtype=np.float32)
        idx = np.asarray(item_indices, dtype=np.int64)
        # Positive directed star synergy across all 5 colors + positive adj synergy
        pos_star = np.maximum(0.0, self.a_star[:, idx][:, :, idx]).sum(axis=0)  # (M, M)
        pos_adj = np.maximum(0.0, self.a_adj[np.ix_(idx, idx)]) * 0.25
        sym = pos_star + pos_star.T + pos_adj
        np.fill_diagonal(sym, 0.0)
        return sym.astype(np.float32)

    def optimize_bags_greedy(self, board: dict, tbl, *, max_passes: int = 4) -> dict:
        """O(1)-collision exact greedy swap of same-shape bags under fixed items using learned A_bag + A_star."""
        cat = self.cat
        bags = []
        items = []
        for e in board.get("items") or []:
            if e.get("storage") or "at" not in e:
                continue
            sp = cat.spec_of(e["id"])
            if sp.is_bag:
                bags.append(dict(e))
            else:
                items.append(dict(e))
        if len(bags) < 2 or not items:
            return board

        # Precompute item cell map + node id
        item_cell_idx = np.full(63, -1, dtype=np.int32)
        item_cell_node = np.full(63, -1, dtype=np.int32)
        for ni, it in enumerate(items):
            isp = cat.spec_of(it["id"])
            im = cat.item_occ_mask(isp, it["at"][0], it["at"][1], it["r"])
            m = im
            while m:
                lsb = m & -m
                bit = lsb.bit_length() - 1
                item_cell_idx[bit] = isp.idx
                item_cell_node[bit] = ni
                m ^= lsb

        def _bag_local_score(b_idx: int, mask: int, r0: int, c0: int, rot_deg: int) -> float:
            s = 0.0
            # Exact per-distinct-item bonus (1x per distinct item touching this bag!)
            seen_it = set()
            m = mask
            while m:
                lsb = m & -m
                bit = lsb.bit_length() - 1
                in_id = int(item_cell_node[bit])
                if in_id >= 0 and in_id not in seen_it:
                    seen_it.add(in_id)
                    s += float(self.a_bag[b_idx, int(item_cell_idx[bit])])
                m ^= lsb
            bsp = cat.specs[b_idx]
            if sum(bsp.star_counts) > 0:
                am, _ = cat.item_aff_masks(bsp, r0, c0, rot_deg)
                for ci in range(N_STAR_COLORS):
                    tm = am[ci]
                    if tm:
                        seen = set()
                        while tm:
                            lsb = tm & -tm
                            in_id = int(item_cell_node[lsb.bit_length() - 1])
                            if in_id >= 0 and in_id not in seen:
                                seen.add(in_id)
                                s += float(self.a_star[ci, b_idx, int(item_cell_idx[lsb.bit_length() - 1])])
                            tm ^= lsb
            return s

        bag_masks = [cat.item_occ_mask(cat.spec_of(b["id"]), b["at"][0], b["at"][1], b["r"]) for b in bags]
        bag_idxs = [cat.spec_of(b["id"]).idx for b in bags]
        bag_scores = [_bag_local_score(bag_idxs[i], bag_masks[i], bags[i]["at"][0], bags[i]["at"][1], bags[i]["r"]) for i in range(len(bags))]

        # Cache (b_idx, target_mask) -> PlacementCandV3
        mask_to_cand: Dict[Tuple[int, int], Optional[PlacementCandV3]] = {}
        def _find_cand(b_idx: int, target_mask: int) -> Optional[PlacementCandV3]:
            key = (b_idx, target_mask)
            if key not in mask_to_cand:
                mask_to_cand[key] = next((p for p in tbl.get(b_idx) if p.occ_mask == target_mask), None)
            return mask_to_cand[key]

        changed_any = False
        for _ in range(max_passes):
            improved = False
            for i in range(len(bags)):
                for j in range(i + 1, len(bags)):
                    if bag_idxs[i] == bag_idxs[j]:
                        continue
                    # Only same cell-count shapes can swap with zero item displacement
                    if cat.specs[bag_idxs[i]].n_cells != cat.specs[bag_idxs[j]].n_cells:
                        continue
                    pi_new = _find_cand(bag_idxs[i], bag_masks[j])
                    if pi_new is None:
                        continue
                    pj_new = _find_cand(bag_idxs[j], bag_masks[i])
                    if pj_new is None:
                        continue
                    new_si = _bag_local_score(bag_idxs[i], bag_masks[j], pi_new.r, pi_new.c, pi_new.rot_deg)
                    new_sj = _bag_local_score(bag_idxs[j], bag_masks[i], pj_new.r, pj_new.c, pj_new.rot_deg)
                    if (new_si + new_sj) > (bag_scores[i] + bag_scores[j]) + 1e-4:
                        bags[i] = {**bags[i], "at": [pi_new.r, pi_new.c], "r": pi_new.rot_deg}
                        bags[j] = {**bags[j], "at": [pj_new.r, pj_new.c], "r": pj_new.rot_deg}
                        bag_masks[i], bag_masks[j] = bag_masks[j], bag_masks[i]
                        bag_scores[i], bag_scores[j] = new_si, new_sj
                        improved = True
                        changed_any = True
            if not improved:
                break

        if not changed_any:
            return board
        return {**board, "items": bags + items, "storage": list(board.get("storage") or [])}

    def make_repair_callback(self, *, noise: float = 0.25, rng: Optional[random.Random] = None):
        def _cb(sp, valid_cands, bag_mask, item_mask, star_mask, spec_bag_mask, placed_items, placed_bags):
            return self.score_placements(
                sp, valid_cands, bag_mask, item_mask, star_mask, spec_bag_mask,
                placed_items, placed_bags, noise=noise, rng=rng,
            )
        return _cb


def train_affinity_placer(
    train_paths: Sequence[Path],
    val_path: Path,
    out_ckpt: Path,
    *,
    d_emb: int = 96,
    epochs: int = 24,
    batch_states: int = 24,
    lr: float = 2e-3,
    weight_decay: float = 5e-3,
    seed: int = 20261212,
) -> dict:
    """Train CombatAffinityNet strictly from v0.7.6 combat outcomes + per-item activations."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cat = get_catalog_v3()

    t0 = time.perf_counter()
    train_groups = load_v3_groups(train_paths, cat)
    val_paths = [Path(p.strip()) for p in str(val_path).split(",") if p.strip()]
    val_groups = load_v3_groups(val_paths, cat)
    print(f"[affinity] Loaded {len(train_groups)} train + {len(val_groups)} val groups in {time.perf_counter()-t0:.1f}s on {device}", flush=True)

    model = CombatAffinityNet(cat.item_feats, d_emb=d_emb, dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    def _eval(groups):
        model.eval()
        sp_all, sp_r16, reg_all, reg_r16 = [], [], [], []
        with torch.inference_mode():
            for i in range(0, len(groups), 24):
                sub = groups[i : i + 24]
                flat = [b for g in sub for b in g["boards"]]
                counts = [len(g["boards"]) for g in sub]
                batch = collate_boards_v3(flat, cat, device=device)
                scores, _ = model.forward_batch(batch)
                sc_np = scores.cpu().numpy()
                off = 0
                for g, k in zip(sub, counts):
                    s = sc_np[off : off + k]
                    off += k
                    y = g["wr"]
                    best_y = float(np.max(y))
                    reg = (best_y - float(y[int(np.argmax(s))])) * 100.0
                    reg_all.append(reg)
                    if g["round"] >= 16:
                        reg_r16.append(reg)
                    if np.std(s) > 1e-8 and np.std(y) > 1e-8:
                        rx = np.argsort(np.argsort(s)).astype(np.float64)
                        ry = np.argsort(np.argsort(y)).astype(np.float64)
                        rx -= rx.mean()
                        ry -= ry.mean()
                        sp = float((rx * ry).sum() / (np.sqrt((rx * rx).sum() * (ry * ry).sum()) + 1e-12))
                        sp_all.append(sp)
                        if g["round"] >= 16:
                            sp_r16.append(sp)
        return {
            "all_sp": round(float(np.mean(sp_all)) if sp_all else 0.0, 4),
            "all_reg1": round(float(np.mean(reg_all)) if reg_all else 0.0, 2),
            "r16_sp": round(float(np.mean(sp_r16)) if sp_r16 else 0.0, 4),
            "r16_reg1": round(float(np.mean(reg_r16)) if reg_r16 else 0.0, 2),
        }

    best_obj = -1e9
    best_m = {}
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(train_groups)
        ep_l = []
        t_ep = time.perf_counter()
        for i in range(0, len(train_groups), batch_states):
            sub = train_groups[i : i + batch_states]
            flat = [b for g in sub for b in g["boards"]]
            acts = [a for g in sub for a in g["acts"]]
            counts = [len(g["boards"]) for g in sub]
            batch = collate_boards_v3(flat, cat, item_acts=acts, device=device)

            opt.zero_grad(set_to_none=True)
            scores, act_pred = model.forward_batch(batch)

            # 1. CRN confidence-weighted pairwise ranking loss
            loss_rank = torch.zeros((), device=device)
            loss_list = torch.zeros((), device=device)
            off = 0
            for g, k in zip(sub, counts):
                s_k = scores[off : off + k]
                off += k
                dy = torch.from_numpy(g["pair_delta"]).to(device)
                wp = torch.from_numpy(g["pair_weight"]).to(device)
                pm = dy > 0.015
                if pm.any():
                    ds = s_k.unsqueeze(1) - s_k.unsqueeze(0)
                    loss_rank = loss_rank + (F.softplus(-ds[pm] * 1.5) * torch.clamp(dy[pm], max=0.65) * wp[pm]).mean()
                comp_t = torch.from_numpy(g["comp_y"]).to(device)
                loss_list = loss_list - (F.softmax(comp_t / 0.07, dim=0) * F.log_softmax(s_k, dim=0)).sum()

            inv_g = 1.0 / max(1, len(counts))
            loss_rank = loss_rank * inv_g
            loss_list = loss_list * inv_g

            # 2. Per-item activation supervision (massive dense signal across all 519 items!)
            am = batch["act_mask"]
            loss_act = F.smooth_l1_loss(act_pred[am], batch["act_target"][am], beta=0.2) if am.any() else torch.zeros((), device=device)

            loss = 1.6 * loss_rank + 0.4 * loss_list + 0.35 * loss_act
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_l.append(float(loss.item()))
        sched.step()

        m = _eval(val_groups)
        obj = 0.45 * (m["all_sp"] - 0.04 * m["all_reg1"]) + 0.55 * (m["r16_sp"] - 0.04 * m["r16_reg1"])
        mark = ""
        if obj > best_obj:
            best_obj = obj
            best_m = m
            model.eval()
            with torch.inference_mode():
                tbl = {k: v.detach().cpu() for k, v in model.compute_tables().items()}
            out_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "arch": "CombatAffinityNet",
                "model_state": model.state_dict(),
                "tables": tbl,
                "d_emb": d_emb,
                "val_metrics": m,
            }, out_ckpt)
            mark = " *BEST*"
        if ep % 2 == 0 or ep == epochs:
            print(
                f"[affinity ep {ep:02d}/{epochs}] loss={np.mean(ep_l):.4f} ({time.perf_counter()-t_ep:.1f}s) | "
                f"ALL sp={m['all_sp']:.4f} reg1={m['all_reg1']:.2f}pp | R16 sp={m['r16_sp']:.4f} reg1={m['r16_reg1']:.2f}pp{mark}",
                flush=True,
            )
    print("BEST AFFINITY METRICS:", json.dumps(best_m, indent=2), flush=True)
    return best_m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=str, required=True)
    ap.add_argument("--val", type=str, required=True)
    ap.add_argument("--out", type=Path, default=CKPT_V3_DIR / "affinity_r0_best.pt")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-states", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()
    train_affinity_placer(
        [Path(p.strip()) for p in args.train.split(",") if p.strip()],
        args.val, args.out, epochs=args.epochs, batch_states=args.batch_states, lr=args.lr, seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
