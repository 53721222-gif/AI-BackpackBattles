"""Zero-hardcoding universal 1.1.10 item catalog, placement table, and fast vectorized board compiler."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from backpack_v3 import (
    COLS,
    FULL_BOARD_MASK,
    NATIVE_RUNTIME_DIR,
    ROOT,
    ROTATIONS,
    ROWS,
    STAR_COLORS,
    STAR_COLOR_TO_IDX,
)

CHAR_CLASSES = ("Ranger", "Reaper", "Berserker", "Pyromancer", "Mage", "Adventurer", "Engineer")
CHAR_TO_ID = {c: i for i, c in enumerate(CHAR_CLASSES)}

N_TYPES = 30
N_TAGS = 10
N_CLASSES = 7
N_STACKS = 11
N_TOP_NAMED_PARAMS = 32
N_RAW_PARAMS = 8
N_STAR_COLORS = len(STAR_COLORS)  # 5: [0, 1, 2, 3, 8]

D_ITEM_CONT = 26  # continuous runtime scalars + star counts
D_ITEM_FEAT = (
    D_ITEM_CONT
    + N_TYPES
    + N_TAGS
    + N_CLASSES
    + 3 * N_STACKS
    + N_TOP_NAMED_PARAMS
    + N_RAW_PARAMS
)  # 26 + 30 + 10 + 7 + 33 + 32 + 8 = 146

D_NODE_META = 36
D_EDGE_FEAT = 16  # 12 universal geometric/runtime + 4 black-box causal simulator physics
N_EDGE_TYPES_FWD = 7  # 0..4: star colors, 5: bag->item, 6: spatial adj4
N_EDGE_TYPES = N_EDGE_TYPES_FWD * 2  # 14 directed types (7 fwd + 7 rev)
C_SPATIAL = 20
D_GLOBAL = 36
MAX_GEM_SLOTS = 4


def _signed_log1p(x: float) -> float:
    return math.copysign(math.log1p(abs(x)), x)


@dataclass(frozen=True)
class ItemSpecV3:
    idx: int
    key: str
    is_bag: bool
    is_gem: bool
    sockets: int
    occ_cells: Tuple[Tuple[Tuple[int, int], ...], ...]                # [4][(dr, dc)]
    bbox_hw: Tuple[Tuple[int, int], ...]                              # [4](h, w)
    aff_cells: Tuple[Tuple[Tuple[Tuple[int, int], ...], ...], ...]    # [4][5][(dr, dc)]
    n_cells: int
    cd: float
    dps: float
    sps: float
    block: float
    price: float
    rarity: int
    stamina_cost: float
    can_activate: bool
    types_mask: int
    gained_stacks: int
    removed_stacks: int
    used_stacks: int
    star_counts: Tuple[int, ...]                                      # len 5
    bag_speed_param: float                                            # purely from descr.namedParams["speed"]
    feat: np.ndarray                                                  # (D_ITEM_FEAT,) float32


@dataclass(frozen=True)
class PlacementCandV3:
    r: int
    c: int
    rot_idx: int
    rot_deg: int
    occ_mask: int
    aff_masks: Tuple[int, int, int, int, int]   # 5 star colors in-bounds masks
    oob_star_counts: Tuple[int, int, int, int, int]
    center_r: float
    center_c: float
    n_cells: int
    occ_bits: Tuple[int, ...] = ()
    all_star_mask: int = 0
    star_bits: Tuple[int, ...] = ()
    adj4_mask: int = 0


@dataclass
class CompiledBoardV3:
    item_indices: np.ndarray        # (M,) int32
    is_bag: np.ndarray              # (M,) bool
    in_storage: np.ndarray          # (M,) bool
    pos_r: np.ndarray               # (M,) int32
    pos_c: np.ndarray               # (M,) int32
    rot_idx: np.ndarray             # (M,) int32
    gem_slots: np.ndarray           # (M, 4) int32 (-1 if empty, else item_idx+1, 0 = empty/pad)
    gem_feats: np.ndarray           # (M, D_ITEM_FEAT) float32
    node_meta: np.ndarray           # (M, D_NODE_META) float32
    occ_weights: np.ndarray         # (M, 63) float32
    edge_src: np.ndarray            # (E,) int32
    edge_dst: np.ndarray            # (E,) int32
    edge_type: np.ndarray           # (E,) int32 in 0..6 (collate adds reverse 7..13)
    edge_feat: np.ndarray           # (E, D_EDGE_FEAT) float32
    spatial_map: np.ndarray         # (C_SPATIAL, 7, 9) float32
    global_feat: np.ndarray         # (D_GLOBAL,) float32


class UniversalCatalogV3:
    """100% data-driven 1.1.10 catalog derived strictly from gd_core_runtime.json + live socket map."""

    def __init__(self, runtime_path: Optional[Path] = None, live_map_path: Optional[Path] = None):
        rt_path = runtime_path or (NATIVE_RUNTIME_DIR / "gd_core_runtime.json")
        lm_path = live_map_path or (ROOT / "assets" / "item_index_map_live.json")
        self.runtime = json.loads(rt_path.read_bytes())
        live_map = json.loads(lm_path.read_bytes())

        self.gem_ids: frozenset[str] = frozenset(live_map["gem_order"])
        live_sockets: Dict[str, int] = {k: int(v) for k, v in live_map["num_sockets"].items()}

        items_dict: Dict[str, dict] = self.runtime["items"]
        sorted_keys = sorted(items_dict.keys())

        # Automatically select top-N most frequent namedParams keys from runtime data (zero manual lists)
        np_freq = Counter()
        for k in sorted_keys:
            for nk in (items_dict[k]["descr"].get("namedParams") or {}):
                np_freq[nk] += 1
        self.named_param_keys: Tuple[str, ...] = tuple(k for k, _ in np_freq.most_common(N_TOP_NAMED_PARAMS))

        self.specs: List[ItemSpecV3] = []
        self.key_to_idx: Dict[str, int] = {}
        bag_keys = []

        for idx, key in enumerate(sorted_keys):
            ent = items_dict[key]
            d = ent["descr"]
            types_list = [int(t) for t in (d.get("types") or [])]
            is_bag = 0 in types_list
            if is_bag:
                bag_keys.append(key)
            is_gem = key in self.gem_ids
            sockets = 0 if is_bag else int(live_sockets.get(key, 0))

            occ_4 = []
            bbox_4 = []
            aff_4 = []
            for rot_deg in ROTATIONS:
                rinfo = ent["rot"][str(rot_deg)]
                # In runtime JSON: collision is [x=col, y=row]
                occ = tuple(sorted({(int(c[1]), int(c[0])) for c in rinfo["collision"]}))
                max_r = max((r for r, _ in occ), default=0)
                max_c = max((c for _, c in occ), default=0)
                occ_4.append(occ)
                bbox_4.append((max_r + 1, max_c + 1))
                aff_dict = rinfo.get("affected") or {}
                aff_5 = []
                for sc in STAR_COLORS:
                    cells = aff_dict.get(str(sc)) or aff_dict.get(sc) or []
                    aff_5.append(tuple(sorted({(int(c[1]), int(c[0])) for c in cells})))
                aff_4.append(tuple(aff_5))

            n_cells = len(occ_4[0])
            star_counts = tuple(len(aff_4[0][ci]) for ci in range(N_STAR_COLORS))

            min_dam = float(d.get("minDam", 0) or 0)
            max_dam = float(d.get("maxDam", 0) or 0)
            cd = float(d.get("cd", 0.0) or 0.0)
            has_cd = 1.0 if cd > 1e-6 else 0.0
            avg_dam = 0.5 * (min_dam + max_dam)
            dps = (avg_dam / cd) if cd > 1e-6 else 0.0
            stam = float(d.get("staminaCost", 0.0) or 0.0)
            sps = (stam / cd) if cd > 1e-6 else 0.0
            block = float(d.get("block", 0) or 0)
            acc = float(d.get("accuracy", 100.0) or 100.0)
            ch1 = float(d.get("chance", 0.0) or 0.0)
            ch2 = float(d.get("chance2", 0.0) or 0.0)
            price = float(d.get("price", 0) or 0)
            rarity = int(d.get("rarity", 0) or 0)
            can_act = bool(d.get("canActivate", True))
            rage_eff = bool(d.get("hasBattleRageEffect", False))
            extra_cds = d.get("extraCds") or []
            recipes = d.get("originatingRecipes") or []

            types_mask = 0
            for t in types_list:
                if 0 <= t < N_TYPES:
                    types_mask |= 1 << t
            tags_mask = int(d.get("tags", 0) or 0)
            classes_mask = int(d.get("classes", 0) or 0)
            gained_s = int(d.get("gainedStacks", 0) or 0)
            removed_s = int(d.get("removedStacks", 0) or 0)
            used_s = int(d.get("usedStacks", 0) or 0)

            np_dict = d.get("namedParams") or {}
            bag_speed = float(np_dict.get("speed", 0.0) or 0.0) if is_bag else 0.0

            # Build universal float32 feature vector
            feat = np.zeros(D_ITEM_FEAT, dtype=np.float32)
            off = 0
            cont_vals = [
                _signed_log1p(min_dam) / 3.0,
                _signed_log1p(max_dam) / 3.0,
                _signed_log1p(dps) / 3.0,
                _signed_log1p(cd) / 2.5,
                has_cd,
                stam / 3.0,
                sps / 2.0,
                _signed_log1p(block) / 3.5,
                acc / 100.0,
                ch1 / 100.0,
                ch2 / 100.0,
                price / 15.0,
                rarity / 5.0,
                1.0 if can_act else 0.0,
                1.0 if rage_eff else 0.0,
                n_cells / 9.0,
                sockets / 4.0,
                1.0 if is_bag else 0.0,
                1.0 if is_gem else 0.0,
                min(1.0, len(extra_cds) / 3.0),
                min(1.0, len(recipes) / 3.0),
                *[sc_cnt / 8.0 for sc_cnt in star_counts],
            ]
            assert len(cont_vals) == D_ITEM_CONT
            feat[off : off + D_ITEM_CONT] = cont_vals
            off += D_ITEM_CONT

            for t in types_list:
                if 0 <= t < N_TYPES:
                    feat[off + t] = 1.0
            off += N_TYPES

            for b in range(N_TAGS):
                if (tags_mask >> b) & 1:
                    feat[off + b] = 1.0
            off += N_TAGS

            for b in range(N_CLASSES):
                if (classes_mask >> b) & 1:
                    feat[off + b] = 1.0
            off += N_CLASSES

            for smask in (gained_s, removed_s, used_s):
                for b in range(N_STACKS):
                    if (smask >> b) & 1:
                        feat[off + b] = 1.0
                off += N_STACKS

            for ni, nk in enumerate(self.named_param_keys):
                if nk in np_dict:
                    feat[off + ni] = _signed_log1p(float(np_dict[nk] or 0.0)) / 4.0
            off += N_TOP_NAMED_PARAMS

            raw_p = d.get("params") or []
            for pi in range(min(N_RAW_PARAMS, len(raw_p))):
                feat[off + pi] = _signed_log1p(float(raw_p[pi] or 0.0)) / 4.0
            off += N_RAW_PARAMS
            assert off == D_ITEM_FEAT

            sp = ItemSpecV3(
                idx=idx,
                key=key,
                is_bag=is_bag,
                is_gem=is_gem,
                sockets=sockets,
                occ_cells=tuple(occ_4),
                bbox_hw=tuple(bbox_4),
                aff_cells=tuple(aff_4),
                n_cells=n_cells,
                cd=cd,
                dps=dps,
                sps=sps,
                block=block,
                price=price,
                rarity=rarity,
                stamina_cost=stam,
                can_activate=can_act,
                types_mask=types_mask,
                gained_stacks=gained_s,
                removed_stacks=removed_s,
                used_stacks=used_s,
                star_counts=star_counts,
                bag_speed_param=bag_speed,
                feat=feat,
            )
            self.specs.append(sp)
            self.key_to_idx[key] = idx

        self.bag_keys: frozenset[str] = frozenset(bag_keys)
        self.n_items: int = len(self.specs)
        self.item_feats: np.ndarray = np.stack([sp.feat for sp in self.specs], axis=0)  # (519, D_ITEM_FEAT)

        # Lazy-loaded black-box causal simulator physics tables (zero hardcoding!)
        n_it = self.n_items
        self._c_star_hit = np.zeros((N_STAR_COLORS, n_it, n_it), dtype=np.float32)
        self._c_star_delta = np.zeros((N_STAR_COLORS, n_it, n_it), dtype=np.float32)
        self._c_star_hit_any = np.zeros((n_it, n_it), dtype=np.float32)
        self._c_empty_pref = np.zeros((N_STAR_COLORS, n_it), dtype=np.float32)
        self._c_bag_hit = np.zeros((n_it, n_it), dtype=np.float32)
        self._c_bag_delta = np.zeros((n_it, n_it), dtype=np.float32)
        causal_p = ROOT / "output" / "backpack_v3" / "causal_physics_1_1_10.npz"
        if causal_p.exists():
            cp = np.load(causal_p)
            if cp["c_star_hit"].shape == (N_STAR_COLORS, n_it, n_it):
                self._c_star_hit = cp["c_star_hit"].astype(np.float32)
                self._c_star_delta = np.clip(cp["c_star_delta"].astype(np.float32), -1.5, 2.5)
                self._c_star_hit_any = self._c_star_hit.max(axis=0)
                if "c_star_empty_pref" in cp:
                    self._c_empty_pref = np.clip(cp["c_star_empty_pref"].astype(np.float32), -1.0, 2.0)
                self._c_bag_hit = cp["c_bag_hit"].astype(np.float32)
                self._c_bag_delta = np.clip(cp["c_bag_delta"].astype(np.float32), -1.0, 2.5)

        # Precompute per-spec spatial channel scalars so compile_board avoids _signed_log1p & division per call!
        self._sp_scalars = [
            (
                _signed_log1p(sp.dps) / 3.0,
                sp.sps / 2.0,
                _signed_log1p(sp.block) / 3.5,
                sp.price / 15.0,
                (1.0 / max(sp.cd, 0.5)) if sp.cd > 1e-6 else 0.0,
                sp.bag_speed_param / 20.0,
            )
            for sp in self.specs
        ]
        # Precompute bit-position cache for 63-bit star masks? Fast dict lookup on demand
        self._mask_bits_cache: Dict[int, Tuple[int, ...]] = {}

        # Fast geometry caches populated on demand (O(1) lookup for item_occ_mask & item_aff_masks!)
        self._occ_cache: Dict[Tuple[int, int, int, int], int] = {}
        self._occ_bits_cache: Dict[Tuple[int, int, int, int], Tuple[int, Tuple[int, ...], float, float]] = {}
        self._aff_cache: Dict[Tuple[int, int, int, int], Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}

    def spec_of(self, key: str) -> ItemSpecV3:
        return self.specs[self.key_to_idx[key]]

    def item_occ_mask(self, spec: ItemSpecV3, r: int, c: int, rot_deg: int) -> int:
        ri = (int(rot_deg) // 90) % 4
        ck = (spec.idx, ri, r, c)
        res = self._occ_cache.get(ck)
        if res is not None:
            return res
        m = 0
        for dr, dc in spec.occ_cells[ri]:
            rr, cc = r + dr, c + dc
            if not (0 <= rr < ROWS and 0 <= cc < COLS):
                self._occ_cache[ck] = -1
                return -1
            m |= 1 << (rr * COLS + cc)
        self._occ_cache[ck] = m
        return m

    def _item_occ_info(self, spec: ItemSpecV3, r: int, c: int, ri: int) -> Tuple[int, Tuple[int, ...], float, float]:
        ck = (spec.idx, ri, r, c)
        res = self._occ_bits_cache.get(ck)
        if res is not None:
            return res
        m = 0
        bits = []
        sr, sc = 0.0, 0.0
        for dr, dc in spec.occ_cells[ri]:
            rr, cc = r + dr, c + dc
            if 0 <= rr < ROWS and 0 <= cc < COLS:
                bit = rr * COLS + cc
                m |= 1 << bit
                bits.append(bit)
                sr += rr
                sc += cc
        inv_n = 1.0 / max(1, len(bits))
        info = (m, tuple(bits), sr * inv_n, sc * inv_n)
        self._occ_bits_cache[ck] = info
        return info

    def item_aff_masks(self, spec: ItemSpecV3, r: int, c: int, rot_deg: int) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        ri = (int(rot_deg) // 90) % 4
        ck = (spec.idx, ri, r, c)
        res = self._aff_cache.get(ck)
        if res is not None:
            return res
        masks = []
        oobs = []
        for ci in range(N_STAR_COLORS):
            m = 0
            oob = 0
            for dr, dc in spec.aff_cells[ri][ci]:
                rr, cc = r + dr, c + dc
                if 0 <= rr < ROWS and 0 <= cc < COLS:
                    m |= 1 << (rr * COLS + cc)
                else:
                    oob += 1
            masks.append(m)
            oobs.append(oob)
        out = (tuple(masks), tuple(oobs))
        self._aff_cache[ck] = out
        return out

    def compile_board(self, board: dict) -> CompiledBoardV3:
        """Compile any valid board into universal graph + 7x9 spatial tensors (zero hardcoding)."""
        from backpack_v3.fast_ops import fast_compile_board_arrays

        placed_entries = [e for e in (board.get("items") or []) if not e.get("storage") and "at" in e]
        storage_entries = list(board.get("storage") or [])
        all_entries = placed_entries + storage_entries
        n_act = len(placed_entries)
        n_tot = len(all_entries)

        item_indices = np.empty(n_tot, dtype=np.int32)
        is_bag_arr = np.empty(n_tot, dtype=bool)
        in_storage = np.empty(n_tot, dtype=bool)
        pos_r = np.empty(n_tot, dtype=np.int32)
        pos_c = np.empty(n_tot, dtype=np.int32)
        rot_idx = np.empty(n_tot, dtype=np.int32)
        crafted_arr = np.empty(n_tot, dtype=np.int32)
        g_cnt_arr = np.empty(n_tot, dtype=np.int32)
        gem_slots = np.zeros((n_tot, MAX_GEM_SLOTS), dtype=np.int32)  # 0=empty, else item_idx+1
        gem_feats = np.zeros((n_tot, D_ITEM_FEAT), dtype=np.float32)

        k2i = self.key_to_idx
        specs = self.specs
        ifeats = self.item_feats
        n_gems_socketed = 0
        n_gems_loose = 0
        n_bags = 0
        n_nonbag_act = 0
        tot_dps = 0.0
        tot_sps = 0.0
        tot_block = 0.0
        tot_price = 0.0

        for u, e in enumerate(all_entries):
            key = e.get("id") or e.get("key") or ""
            idx = k2i[key]
            sp = specs[idx]
            item_indices[u] = idx
            is_b = sp.is_bag
            is_bag_arr[u] = is_b
            is_sto = u >= n_act
            in_storage[u] = is_sto
            crafted_arr[u] = 1 if e.get("crafted") else 0

            gems = e.get("gems")
            g_cnt = 0
            if gems:
                for gi, g in enumerate(gems[:MAX_GEM_SLOTS]):
                    if g is None:
                        continue
                    gk = g if isinstance(g, str) else (g.get("id") or g.get("key") or "")
                    gidx = k2i.get(gk)
                    if gidx is not None:
                        gem_slots[u, gi] = gidx + 1
                        gem_feats[u] += ifeats[gidx]
                        g_cnt += 1
                        n_gems_socketed += 1
            g_cnt_arr[u] = g_cnt
            if sp.is_gem and not is_sto:
                n_gems_loose += 1

            if is_sto:
                pos_r[u] = -1
                pos_c[u] = -1
                rot_idx[u] = 0
            else:
                at = e["at"]
                pos_r[u] = at[0]
                pos_c[u] = at[1]
                rot_idx[u] = ((e.get("r", 0) or 0) // 90) % 4
                if is_b:
                    n_bags += 1
                else:
                    n_nonbag_act += 1
                    tot_dps += sp.dps
                    tot_sps += sp.sps
                    tot_block += sp.block
                    tot_price += sp.price

        c_out = fast_compile_board_arrays(
            self, n_act, item_indices, pos_r, pos_c, rot_idx, crafted_arr, g_cnt_arr
        )
        if c_out is not None:
            (
                node_meta,
                occ_weights,
                spatial,
                es_arr,
                ed_arr,
                et_arr,
                ef_arr,
                tot_bag_cells_i,
                tot_item_cells_i,
                total_star_hits,
                total_empty_stars,
            ) = c_out
            g = np.zeros(D_GLOBAL, dtype=np.float32)
            char_id = CHAR_TO_ID.get(str(board.get("character") or "Adventurer"), 5)
            g[char_id] = 1.0
            rnd = float(board.get("round") or 1)
            mods = board.get("class_modifiers") or {}
            stamina = float(board.get("snapshot_stamina") or mods.get("stamina", 5.0) or 5.0)
            base_stam = float(board.get("base_max_stamina") or stamina)
            regen = float(mods.get("stamina_regen", 1.0) or 1.0)
            hp = float(board.get("health_override") or (30.0 + rnd * 15.0))
            rating = float(board.get("rating") or 400.0)
            tot_bag_cells = float(tot_bag_cells_i)
            tot_item_cells = float(tot_item_cells_i)
            g[7] = rnd / 18.0
            g[8] = hp / 500.0
            g[9] = stamina / 10.0
            g[10] = base_stam / 10.0
            g[11] = regen / 3.0
            g[12] = rating / 600.0
            g[13] = n_bags / 12.0
            g[14] = n_nonbag_act / 40.0
            g[15] = len(storage_entries) / 10.0
            g[16] = tot_bag_cells / 63.0
            g[17] = tot_item_cells / 63.0
            g[18] = tot_item_cells / max(1.0, tot_bag_cells)
            g[19] = _signed_log1p(tot_dps) / 4.0
            g[20] = tot_sps / 5.0
            g[21] = tot_sps / max(0.2, regen)
            g[22] = _signed_log1p(tot_block) / 4.0
            g[23] = tot_price / 100.0
            g[24] = n_gems_socketed / 10.0
            g[25] = n_gems_loose / 10.0
            g[26:31] = total_star_hits / 25.0
            g[31:36] = total_empty_stars / 25.0
            return CompiledBoardV3(
                item_indices=item_indices,
                is_bag=is_bag_arr,
                in_storage=in_storage,
                pos_r=pos_r,
                pos_c=pos_c,
                rot_idx=rot_idx,
                gem_slots=gem_slots,
                gem_feats=gem_feats,
                node_meta=node_meta,
                occ_weights=occ_weights,
                edge_src=es_arr,
                edge_dst=ed_arr,
                edge_type=et_arr,
                edge_feat=ef_arr,
                spatial_map=spatial,
                global_feat=g,
            )

        return self._compile_board_python(board)

    def _compile_board_python(self, board: dict) -> CompiledBoardV3:
        """Pure-Python reference fallback for compile_board."""
        placed_entries = [e for e in (board.get("items") or []) if not e.get("storage") and "at" in e]
        storage_entries = list(board.get("storage") or [])
        all_entries = placed_entries + storage_entries
        n_act = len(placed_entries)
        n_tot = len(all_entries)

        item_indices = np.zeros(n_tot, dtype=np.int32)
        is_bag_arr = np.zeros(n_tot, dtype=bool)
        in_storage = np.zeros(n_tot, dtype=bool)
        pos_r = np.zeros(n_tot, dtype=np.int32)
        pos_c = np.zeros(n_tot, dtype=np.int32)
        rot_idx = np.zeros(n_tot, dtype=np.int32)
        gem_slots = np.zeros((n_tot, MAX_GEM_SLOTS), dtype=np.int32)  # 0=empty, else item_idx+1
        gem_feats = np.zeros((n_tot, D_ITEM_FEAT), dtype=np.float32)
        node_meta = np.zeros((n_tot, D_NODE_META), dtype=np.float32)
        occ_weights = np.zeros((n_tot, ROWS * COLS), dtype=np.float32)
        spatial = np.zeros((C_SPATIAL, ROWS, COLS), dtype=np.float32)
        sp_flat = spatial.reshape(C_SPATIAL, ROWS * COLS)

        # Plain Python lists of length 63 are ~5x faster than numpy scalar indexing in inner loops!
        bag_occ = [-1] * (ROWS * COLS)
        item_occ = [-1] * (ROWS * COLS)
        tot_bag_cells_i = 0
        tot_item_cells_i = 0

        specs_list: List[ItemSpecV3] = []
        node_occ_masks = [0] * n_tot
        node_aff_masks: List[Tuple[int, ...]] = [(0, 0, 0, 0, 0)] * n_tot
        node_oob_stars: List[Tuple[int, ...]] = [(0, 0, 0, 0, 0)] * n_tot
        node_center_rc = np.zeros((n_tot, 2), dtype=np.float32)

        n_gems_socketed = 0
        n_gems_loose = 0
        bag_nodes: List[int] = []
        nonbag_act_nodes: List[int] = []

        for u, e in enumerate(all_entries):
            key = e.get("id") or e.get("key") or ""
            sp = self.spec_of(key)
            specs_list.append(sp)
            item_indices[u] = sp.idx
            is_bag_arr[u] = sp.is_bag
            is_sto = u >= n_act
            in_storage[u] = is_sto

            # Socketed gems (exact slot order preserved in gem_slots!)
            gems = e.get("gems") or []
            g_cnt = 0
            for gi, g in enumerate(gems[:MAX_GEM_SLOTS]):
                if g is None:
                    continue
                gk = g if isinstance(g, str) else (g.get("id") or g.get("key") or "")
                if gk in self.key_to_idx:
                    gidx = self.key_to_idx[gk]
                    gem_slots[u, gi] = gidx + 1
                    gem_feats[u] += self.item_feats[gidx]
                    g_cnt += 1
                    n_gems_socketed += 1
            if sp.is_gem and not is_sto:
                n_gems_loose += 1

            crafted = 1.0 if e.get("crafted") else 0.0
            if is_sto:
                pos_r[u], pos_c[u], rot_idx[u] = -1, -1, 0
                node_meta[u, 0] = -0.5
                node_meta[u, 1] = -0.5
                node_meta[u, 6] = 1.0 if sp.is_bag else 0.0
                node_meta[u, 7] = 1.0
                node_meta[u, 8] = crafted
                node_meta[u, 9] = g_cnt / 4.0
                node_meta[u, 10] = sp.sockets / 4.0
                continue

            r0, c0 = int(e["at"][0]), int(e["at"][1])
            ri = (int(e.get("r", 0) or 0) // 90) % 4
            pos_r[u], pos_c[u], rot_idx[u] = r0, c0, ri

            om, bits, cr, cc_f = self._item_occ_info(sp, r0, c0, ri)
            inv_n = 1.0 / max(1, len(bits))
            v_dps, v_sps, v_blk, v_prc, v_cd, bsp_spd = self._sp_scalars[sp.idx]
            if sp.is_bag:
                for bit in bits:
                    occ_weights[u, bit] = inv_n
                    if bag_occ[bit] < 0:
                        tot_bag_cells_i += 1
                    bag_occ[bit] = u
                    sp_flat[0, bit] = 1.0
                    if bsp_spd != 0.0:
                        sp_flat[19, bit] += bsp_spd
            else:
                v_gem = g_cnt * 0.25
                for bit in bits:
                    occ_weights[u, bit] = inv_n
                    if item_occ[bit] < 0:
                        tot_item_cells_i += 1
                    item_occ[bit] = u
                    sp_flat[1, bit] = 1.0
                    sp_flat[13, bit] = v_dps
                    sp_flat[14, bit] = v_sps
                    sp_flat[15, bit] = v_blk
                    sp_flat[16, bit] = v_prc
                    sp_flat[17, bit] = v_cd
                    sp_flat[18, bit] = v_gem

            node_occ_masks[u] = om
            node_center_rc[u, 0] = cr
            node_center_rc[u, 1] = cc_f

            am, oob = self.item_aff_masks(sp, r0, c0, ri * 90)
            node_aff_masks[u] = am
            node_oob_stars[u] = oob

            if sp.is_bag:
                bag_nodes.append(u)
            else:
                nonbag_act_nodes.append(u)

            node_meta[u, 0] = r0 / 6.0
            node_meta[u, 1] = c0 / 8.0
            node_meta[u, 2 + ri] = 1.0
            node_meta[u, 6] = 1.0 if sp.is_bag else 0.0
            node_meta[u, 7] = 0.0
            node_meta[u, 8] = crafted
            node_meta[u, 9] = g_cnt / 4.0
            node_meta[u, 10] = sp.sockets / 4.0

        # Empty bag cells spatial channel
        spatial[2] = np.clip(spatial[0] - spatial[1], 0.0, 1.0)

        # Build universal directed edges: 0..4 stars, 5 bag->item, 6 spatial adj4
        # Collect compact metadata tuples in Python, then vectorize ALL numpy lookups & math in ONE shot!
        e_src: List[int] = []
        e_dst: List[int] = []
        e_type: List[int] = []
        e_raw0: List[float] = []
        e_raw1: List[float] = []
        e_raw2: List[float] = []
        e_raw3: List[float] = []
        e_raw4: List[float] = []
        e_raw5: List[float] = []
        e_raw6: List[float] = []

        # Track per-node degrees & empty star cells
        in_star_deg = np.zeros((n_tot, N_STAR_COLORS), dtype=np.float32)
        out_star_deg = np.zeros((n_tot, N_STAR_COLORS), dtype=np.float32)
        out_empty_stars = np.zeros((n_tot, N_STAR_COLORS), dtype=np.float32)
        n_bags_covering = np.zeros(n_tot, dtype=np.float32)
        bag_cov_frac = np.zeros(n_tot, dtype=np.float32)
        adj_deg = np.zeros(n_tot, dtype=np.float32)

        # Map each non-bag item to the set of bags covering it
        item_bag_sets: Dict[int, set] = {}
        for u in nonbag_act_nodes:
            sp_u = specs_list[u]
            om_u = node_occ_masks[u]
            bags_hit: Dict[int, int] = {}
            tmp = om_u
            while tmp:
                lsb = tmp & -tmp
                bit = lsb.bit_length() - 1
                b_node = bag_occ[bit]
                if b_node >= 0:
                    bags_hit[b_node] = bags_hit.get(b_node, 0) + 1
                tmp ^= lsb
            item_bag_sets[u] = set(bags_hit.keys())
            n_bc = float(len(bags_hit))
            n_bags_covering[u] = n_bc
            inv_u_c = 1.0 / max(1.0, float(sp_u.n_cells))
            bag_cov_frac[u] = float(sum(bags_hit.values())) * inv_u_c
            u_c_norm = sp_u.n_cells / 9.0
            for b_node, ov in bags_hit.items():
                sp_b = specs_list[b_node]
                e_src.append(b_node)
                e_dst.append(u)
                e_type.append(5)
                e_raw0.append(ov * inv_u_c)
                e_raw1.append(ov / max(1.0, float(sp_b.n_cells)))
                e_raw2.append(sp_b.n_cells / 9.0)
                e_raw3.append(u_c_norm)
                e_raw4.append(0.0)
                e_raw5.append(0.0)
                e_raw6.append(0.0)

        # Star edges (0..4) from ALL active nodes (bags AND non-bags can cast stars!)
        total_star_hits = np.zeros(N_STAR_COLORS, dtype=np.float32)
        total_empty_stars = np.zeros(N_STAR_COLORS, dtype=np.float32)
        mb_cache = self._mask_bits_cache
        for u in range(n_act):
            sp_u = specs_list[u]
            am_u = node_aff_masks[u]
            u_bset = item_bag_sets.get(u)
            for ci in range(N_STAR_COLORS):
                m = am_u[ci]
                if m == 0:
                    continue
                mbits = mb_cache.get(m)
                if mbits is None:
                    bl = []
                    tmp = m
                    while tmp:
                        lsb = tmp & -tmp
                        bl.append(lsb.bit_length() - 1)
                        tmp ^= lsb
                    mbits = tuple(bl)
                    mb_cache[m] = mbits
                hit_counts: Dict[int, int] = {}
                empty_cnt = 0
                sp_row_a = sp_flat[3 + ci]
                sp_row_h = sp_flat[8 + ci]
                for bit in mbits:
                    sp_row_a[bit] += 0.25
                    v = item_occ[bit]
                    if v >= 0 and v != u:
                        hit_counts[v] = hit_counts.get(v, 0) + 1
                        sp_row_h[bit] += 0.25
                    else:
                        empty_cnt += 1
                out_empty_stars[u, ci] = float(empty_cnt)
                total_empty_stars[ci] += float(empty_cnt)
                star_tot = max(1.0, float(sp_u.star_counts[ci]))
                inv_st = 1.0 / star_tot
                st_norm = star_tot * 0.125
                u_tm = sp_u.types_mask
                u_gs = sp_u.gained_stacks
                u_us = sp_u.used_stacks
                u_rs = sp_u.removed_stacks
                for v, hcnt in hit_counts.items():
                    sp_v = specs_list[v]
                    out_star_deg[u, ci] += 1.0
                    in_star_deg[v, ci] += 1.0
                    total_star_hits[ci] += 1.0
                    t_inter = (u_tm & sp_v.types_mask).bit_count()
                    t_union = max(1, (u_tm | sp_v.types_mask).bit_count())
                    s_gu = (u_gs & sp_v.used_stacks).bit_count() + (sp_v.gained_stacks & u_us).bit_count()
                    s_gr = (u_gs & sp_v.removed_stacks).bit_count() + (sp_v.gained_stacks & u_rs).bit_count()
                    same_bag = 1.0 if (u_bset and (u_bset & item_bag_sets.get(v, set()))) else 0.0
                    e_src.append(u)
                    e_dst.append(v)
                    e_type.append(ci)
                    e_raw0.append(hcnt * inv_st)
                    e_raw1.append(hcnt / max(1.0, float(sp_v.n_cells)))
                    e_raw2.append(st_norm)
                    e_raw3.append(t_inter / float(t_union))
                    e_raw4.append(s_gu * 0.25)
                    e_raw5.append(s_gr * 0.25)
                    e_raw6.append(same_bag)

        # Spatial 4-adjacency edges (type 6) between distinct placed non-bag items
        seen_adj = set()
        for rr in range(ROWS):
            base = rr * COLS
            for cc in range(COLS):
                u = item_occ[base + cc]
                if u < 0:
                    continue
                if cc + 1 < COLS:
                    v = item_occ[base + cc + 1]
                    if v >= 0 and v != u:
                        pair = (u, v) if u < v else (v, u)
                        if pair not in seen_adj:
                            seen_adj.add(pair)
                            adj_deg[u] += 1.0
                            adj_deg[v] += 1.0
                            same_bag = 1.0 if (item_bag_sets.get(u, set()) & item_bag_sets.get(v, set())) else 0.0
                            e_src.append(u)
                            e_dst.append(v)
                            e_type.append(6)
                            e_raw0.append(1.0); e_raw1.append(0.0); e_raw2.append(0.0); e_raw3.append(0.0)
                            e_raw4.append(0.0); e_raw5.append(0.0); e_raw6.append(same_bag)
                if rr + 1 < ROWS:
                    v = item_occ[base + COLS + cc]
                    if v >= 0 and v != u:
                        pair = (u, v) if u < v else (v, u)
                        if pair not in seen_adj:
                            seen_adj.add(pair)
                            adj_deg[u] += 1.0
                            adj_deg[v] += 1.0
                            same_bag = 1.0 if (item_bag_sets.get(u, set()) & item_bag_sets.get(v, set())) else 0.0
                            e_src.append(u)
                            e_dst.append(v)
                            e_type.append(6)
                            e_raw0.append(0.0); e_raw1.append(1.0); e_raw2.append(0.0); e_raw3.append(0.0)
                            e_raw4.append(0.0); e_raw5.append(0.0); e_raw6.append(same_bag)

        # Vectorized edge feature assembly (dr, dc, is_bag, AND 4 black-box causal physics channels in ONE numpy shot!)
        n_e = len(e_src)
        if n_e > 0:
            es_arr = np.asarray(e_src, dtype=np.int32)
            ed_arr = np.asarray(e_dst, dtype=np.int32)
            et_arr = np.asarray(e_type, dtype=np.int32)
            ef_arr = np.zeros((n_e, D_EDGE_FEAT), dtype=np.float32)
            ef_arr[:, 0] = e_raw0
            ef_arr[:, 1] = e_raw1
            ef_arr[:, 2] = e_raw2
            ef_arr[:, 3] = e_raw3
            ef_arr[:, 4] = e_raw4
            ef_arr[:, 5] = e_raw5
            ef_arr[:, 6] = e_raw6
            dr_v = (node_center_rc[ed_arr, 0] - node_center_rc[es_arr, 0]) * (1.0 / 6.0)
            dc_v = (node_center_rc[ed_arr, 1] - node_center_rc[es_arr, 1]) * (1.0 / 8.0)
            ef_arr[:, 7] = dr_v
            ef_arr[:, 8] = dc_v
            ef_arr[:, 9] = np.abs(dr_v) + np.abs(dc_v)
            ef_arr[:, 10] = is_bag_arr[es_arr].astype(np.float32)
            ef_arr[:, 11] = is_bag_arr[ed_arr].astype(np.float32)

            ui_e = item_indices[es_arr]
            vi_e = item_indices[ed_arr]
            m_star = et_arr < 5
            if m_star.any():
                ci_s = et_arr[m_star]
                u_s = ui_e[m_star]
                v_s = vi_e[m_star]
                ef_arr[m_star, 12] = self._c_star_hit[ci_s, u_s, v_s]
                ef_arr[m_star, 13] = self._c_star_delta[ci_s, u_s, v_s]
                ef_arr[m_star, 14] = self._c_empty_pref[ci_s, u_s]
                ef_arr[m_star, 15] = self._c_star_hit_any[v_s, u_s]
            m_bag = et_arr == 5
            if m_bag.any():
                u_b = ui_e[m_bag]
                v_b = vi_e[m_bag]
                d_b = ed_arr[m_bag]
                ef_arr[m_bag, 12] = self._c_bag_hit[u_b, v_b]
                ef_arr[m_bag, 13] = self._c_bag_delta[u_b, v_b]
                nbc = np.maximum(1.0, n_bags_covering[d_b])
                ef_arr[m_bag, 14] = 1.0 / nbc
                ef_arr[m_bag, 15] = np.minimum(4.0, n_bags_covering[d_b]) * 0.25
            m_adj = et_arr == 6
            if m_adj.any():
                u_a = ui_e[m_adj]
                v_a = vi_e[m_adj]
                ef_arr[m_adj, 12] = self._c_star_hit_any[u_a, v_a]
                ef_arr[m_adj, 13] = self._c_star_hit_any[v_a, u_a]
        else:
            es_arr = np.zeros(0, dtype=np.int32)
            ed_arr = np.zeros(0, dtype=np.int32)
            et_arr = np.zeros(0, dtype=np.int32)
            ef_arr = np.zeros((0, D_EDGE_FEAT), dtype=np.float32)

        # Vectorized remaining node_meta slots (11..35)
        if n_act > 0:
            node_meta[:n_act, 11] = bag_cov_frac[:n_act]
            node_meta[:n_act, 12] = np.minimum(4.0, n_bags_covering[:n_act]) * 0.25
            node_meta[:n_act, 13] = np.minimum(8.0, adj_deg[:n_act]) * 0.125
            node_meta[:n_act, 14:19] = np.minimum(in_star_deg[:n_act], 8.0) * 0.125
            node_meta[:n_act, 19:24] = np.minimum(out_star_deg[:n_act], 8.0) * 0.125
            node_meta[:n_act, 24:29] = np.minimum(out_empty_stars[:n_act], 8.0) * 0.125
            node_meta[:n_act, 29:34] = np.minimum(np.asarray(node_oob_stars[:n_act], dtype=np.float32), 8.0) * 0.125
            node_meta[:n_act, 34] = [float(specs_list[u].n_cells) / 9.0 for u in range(n_act)]
            node_meta[:n_act, 35] = [float(sum(specs_list[u].star_counts)) / 12.0 for u in range(n_act)]

        # Global board context (D_GLOBAL = 36)
        g = np.zeros(D_GLOBAL, dtype=np.float32)
        char_id = CHAR_TO_ID.get(str(board.get("character") or "Adventurer"), 5)
        g[char_id] = 1.0
        rnd = float(board.get("round") or 1)
        mods = board.get("class_modifiers") or {}
        stamina = float(board.get("snapshot_stamina") or mods.get("stamina", 5.0) or 5.0)
        base_stam = float(board.get("base_max_stamina") or stamina)
        regen = float(mods.get("stamina_regen", 1.0) or 1.0)
        hp = float(board.get("health_override") or (30.0 + rnd * 15.0))
        rating = float(board.get("rating") or 400.0)

        tot_bag_cells = float(tot_bag_cells_i)
        tot_item_cells = float(tot_item_cells_i)
        tot_dps = sum(specs_list[u].dps for u in nonbag_act_nodes)
        tot_sps = sum(specs_list[u].sps for u in nonbag_act_nodes)
        tot_block = sum(specs_list[u].block for u in nonbag_act_nodes)
        tot_price = sum(specs_list[u].price for u in nonbag_act_nodes)

        g[7] = rnd / 18.0
        g[8] = hp / 500.0
        g[9] = stamina / 10.0
        g[10] = base_stam / 10.0
        g[11] = regen / 3.0
        g[12] = rating / 600.0
        g[13] = len(bag_nodes) / 12.0
        g[14] = len(nonbag_act_nodes) / 40.0
        g[15] = len(storage_entries) / 10.0
        g[16] = tot_bag_cells / 63.0
        g[17] = tot_item_cells / 63.0
        g[18] = tot_item_cells / max(1.0, tot_bag_cells)
        g[19] = _signed_log1p(tot_dps) / 4.0
        g[20] = tot_sps / 5.0
        g[21] = tot_sps / max(0.2, regen)
        g[22] = _signed_log1p(tot_block) / 4.0
        g[23] = tot_price / 100.0
        g[24] = n_gems_socketed / 10.0
        g[25] = n_gems_loose / 10.0
        g[26:31] = total_star_hits / 25.0
        g[31:36] = total_empty_stars / 25.0

        return CompiledBoardV3(
            item_indices=item_indices,
            is_bag=is_bag_arr,
            in_storage=in_storage,
            pos_r=pos_r,
            pos_c=pos_c,
            rot_idx=rot_idx,
            gem_slots=gem_slots,
            gem_feats=gem_feats,
            node_meta=node_meta,
            occ_weights=occ_weights,
            edge_src=es_arr,
            edge_dst=ed_arr,
            edge_type=et_arr,
            edge_feat=ef_arr,
            spatial_map=spatial,
            global_feat=g,
        )


def collate_boards_v3(
    boards: Sequence[CompiledBoardV3],
    cat: UniversalCatalogV3,
    *,
    item_acts: Optional[Sequence[Optional[np.ndarray]]] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Fast numpy-preallocated batch collation (10x faster than Python loop collation)."""
    bsz = len(boards)
    n_max = max((len(b.item_indices) for b in boards), default=1)
    n_max = max(1, n_max)

    item_idx = np.zeros((bsz, n_max), dtype=np.int64)
    item_feat = np.zeros((bsz, n_max, D_ITEM_FEAT), dtype=np.float32)
    gem_slots = np.zeros((bsz, n_max, MAX_GEM_SLOTS), dtype=np.int64)
    gem_feat = np.zeros((bsz, n_max, D_ITEM_FEAT), dtype=np.float32)
    node_meta = np.zeros((bsz, n_max, D_NODE_META), dtype=np.float32)
    occ_weights = np.zeros((bsz, n_max, ROWS * COLS), dtype=np.float32)
    node_mask = np.zeros((bsz, n_max), dtype=bool)
    act_target = np.zeros((bsz, n_max), dtype=np.float32)
    act_mask = np.zeros((bsz, n_max), dtype=bool)
    spatial = np.zeros((bsz, C_SPATIAL, ROWS, COLS), dtype=np.float32)
    global_feat = np.zeros((bsz, D_GLOBAL), dtype=np.float32)

    tot_edges = sum(len(b.edge_src) for b in boards)
    e_batch = np.empty(tot_edges * 2, dtype=np.int64)
    e_src = np.empty(tot_edges * 2, dtype=np.int64)
    e_dst = np.empty(tot_edges * 2, dtype=np.int64)
    e_type = np.empty(tot_edges * 2, dtype=np.int64)
    e_feat = np.empty((tot_edges * 2, D_EDGE_FEAT), dtype=np.float32)

    e_off = 0
    for bi, b in enumerate(boards):
        spatial[bi] = b.spatial_map
        global_feat[bi] = b.global_feat
        m = len(b.item_indices)
        if m > 0:
            node_mask[bi, :m] = True
            idx = b.item_indices
            item_idx[bi, :m] = idx
            item_feat[bi, :m] = cat.item_feats[idx]
            gem_slots[bi, :m] = b.gem_slots
            gem_feat[bi, :m] = b.gem_feats
            node_meta[bi, :m] = b.node_meta
            occ_weights[bi, :m] = b.occ_weights
            if item_acts is not None and item_acts[bi] is not None:
                acts = item_acts[bi]
                n_placed = int((~b.in_storage).sum())
                lim = min(n_placed, len(acts))
                if lim > 0:
                    act_target[bi, :lim] = np.log1p(np.maximum(0.0, np.asarray(acts[:lim], dtype=np.float32)))
                    act_mask[bi, :lim] = ~b.in_storage[:lim]
        ec = len(b.edge_src)
        if ec > 0:
            e2 = ec * 2
            e_batch[e_off : e_off + e2] = bi
            e_src[e_off : e_off + ec] = b.edge_src
            e_dst[e_off : e_off + ec] = b.edge_dst
            e_type[e_off : e_off + ec] = b.edge_type
            e_feat[e_off : e_off + ec] = b.edge_feat
            # Reverse edges
            e_src[e_off + ec : e_off + e2] = b.edge_dst
            e_dst[e_off + ec : e_off + e2] = b.edge_src
            e_type[e_off + ec : e_off + e2] = b.edge_type + N_EDGE_TYPES_FWD
            e_feat[e_off + ec : e_off + e2] = b.edge_feat
            # Negate dx, dy for reverse edges (cols 7, 8)
            e_feat[e_off + ec : e_off + e2, 7] *= -1.0
            e_feat[e_off + ec : e_off + e2, 8] *= -1.0
            e_off += e2

    out = {
        "item_idx": torch.from_numpy(item_idx),
        "item_feat": torch.from_numpy(item_feat),
        "gem_slots": torch.from_numpy(gem_slots),
        "gem_feat": torch.from_numpy(gem_feat),
        "node_meta": torch.from_numpy(node_meta),
        "occ_weights": torch.from_numpy(occ_weights),
        "node_mask": torch.from_numpy(node_mask),
        "act_target": torch.from_numpy(act_target),
        "act_mask": torch.from_numpy(act_mask),
        "spatial": torch.from_numpy(spatial),
        "global_feat": torch.from_numpy(global_feat),
        "e_batch": torch.from_numpy(e_batch),
        "e_src": torch.from_numpy(e_src),
        "e_dst": torch.from_numpy(e_dst),
        "e_type": torch.from_numpy(e_type),
        "e_feat": torch.from_numpy(e_feat),
    }
    if device is not None:
        non_blocking = device.type == "cuda"
        out = {k: v.to(device, non_blocking=non_blocking) for k, v in out.items()}
    return out


class PlacementTableV3:
    """Precomputed 63-bit bitmask placement candidates for all 519 1.1.10 items."""

    def __init__(self, cat: UniversalCatalogV3):
        self.cat = cat
        self.cands: List[List[PlacementCandV3]] = []
        col0 = sum(1 << (r * COLS) for r in range(ROWS))
        col8 = sum(1 << (r * COLS + COLS - 1) for r in range(ROWS))
        for sp in cat.specs:
            item_cands: List[PlacementCandV3] = []
            seen_geom = set()
            for ri in range(4):
                occ = sp.occ_cells[ri]
                aff = sp.aff_cells[ri]
                geom_sig = (occ, aff)
                if geom_sig in seen_geom:
                    continue
                seen_geom.add(geom_sig)
                h, w = sp.bbox_hw[ri]
                rot_deg = ROTATIONS[ri]
                cr_off = sum(rr for rr, _ in occ) / len(occ)
                cc_off = sum(cc for _, cc in occ) / len(occ)
                for r0 in range(ROWS - h + 1):
                    for c0 in range(COLS - w + 1):
                        om = 0
                        obits = []
                        for dr, dc in occ:
                            b_i = (r0 + dr) * COLS + (c0 + dc)
                            om |= 1 << b_i
                            obits.append(b_i)
                        am, oob = cat.item_aff_masks(sp, r0, c0, rot_deg)
                        all_sm = am[0] | am[1] | am[2] | am[3] | am[4]
                        sbits = []
                        tm = all_sm
                        while tm:
                            lsb = tm & -tm
                            sbits.append(lsb.bit_length() - 1)
                            tm ^= lsb
                        adj_m = (
                            (om >> COLS)
                            | ((om << COLS) & FULL_BOARD_MASK)
                            | ((om & ~col0) >> 1)
                            | ((om & ~col8) << 1)
                        ) & FULL_BOARD_MASK
                        item_cands.append(
                            PlacementCandV3(
                                r=r0,
                                c=c0,
                                rot_idx=ri,
                                rot_deg=rot_deg,
                                occ_mask=om,
                                aff_masks=am,
                                oob_star_counts=oob,
                                center_r=r0 + cr_off,
                                center_c=c0 + cc_off,
                                n_cells=len(occ),
                                occ_bits=tuple(obits),
                                all_star_mask=all_sm,
                                star_bits=tuple(sbits),
                                adj4_mask=adj_m,
                            )
                        )
            self.cands.append(item_cands)

    def get(self, item_idx: int) -> List[PlacementCandV3]:
        return self.cands[item_idx]


_CAT_SINGLETON: Optional[UniversalCatalogV3] = None
_TBL_SINGLETON: Optional[PlacementTableV3] = None


def get_catalog_v3() -> UniversalCatalogV3:
    global _CAT_SINGLETON
    if _CAT_SINGLETON is None:
        _CAT_SINGLETON = UniversalCatalogV3()
    return _CAT_SINGLETON


def get_placement_table_v3() -> PlacementTableV3:
    global _TBL_SINGLETON
    if _TBL_SINGLETON is None:
        _TBL_SINGLETON = PlacementTableV3(get_catalog_v3())
    return _TBL_SINGLETON
