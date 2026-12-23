"""Cross-environment GPU-batched Fast-Direct Placement Engine with strict Crafting & Shop-Mod constraints.

Zero-hardcoding guarantees:
- Crafting geometry strictly mirrors Godot Item.gd::getCraftableNeighbors():
  1) 4-adjacent touching items on the 7x9 grid, OR
  2) gems socketed inside the item (or inside a 4-adjacent neighbor), OR
  3) bags overlapped by the item.
- Supports BOTH:
  * Single-board Fast-Direct v2 (`M=1, k_per_state=16, lns_waves=2`, ~0.45s R16-18, 0 simulator!)
  * Cross-env Buy-AI PPO Batch Mode (`M=32..64, k_per_state=6, lns_waves=1`, ~15-25ms/board amortized!)
- Preserves `_shop_uid` / `instance_id` / `fusion_locked` / `pd` / `effects` metadata cleanly through placement.
"""
from __future__ import annotations

import random
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from backpack_v3 import COLS, ROWS
from backpack_v3.catalog import D_ITEM_FEAT, UniversalCatalogV3, get_catalog_v3, get_placement_table_v3
from backpack_v3.fast_ops import _p_i32, fast_step_into_buffers
from backpack_v3.legality import is_valid_layout_v3, layout_signature_v3
from backpack_v3.search import (
    _adj4,
    _bag_is_special,
    _extract_inventory,
    enumerate_all_gem_moves,
    generate_bag_portfolio,
    pack_items_into_board,
    v5_bag_polish,
)
from backpack_v3.splits import strip_positions_to_inventory


def _uid_of(entry: dict) -> str:
    return str(entry.get("_shop_uid") or entry.get("instance_id") or "")


def _keep_entry(entry: dict, *, keep_placement: bool = False) -> dict:
    """Copy an item entry preserving shop/crafting metadata (`_shop_uid`, `instance_id`, `fusion_locked`, `pd`, `effects`)."""
    out = {k: v for k, v in entry.items() if keep_placement or k not in ("at", "r", "storage")}
    if "gems" in out and out["gems"] is not None:
        out["gems"] = list(out["gems"])
    return out


def count_satisfied_fusions(
    board: dict,
    active_fusions: Sequence[dict],
    cat: UniversalCatalogV3,
) -> Tuple[int, Set[str]]:
    """Return (n_satisfied_groups, set_of_member_uids_in_satisfied_groups) matching Godot getCraftableNeighbors."""
    if not active_fusions:
        return 0, set()
    # Map uid -> (occ_mask, is_bag, host_occ_mask_if_socketed)
    uid_info: Dict[str, Tuple[int, bool]] = {}
    for e in board.get("items") or ():
        if e.get("storage") or "at" not in e:
            continue
        sp = cat.spec_of(e["id"])
        om = cat.item_occ_mask(sp, int(e["at"][0]), int(e["at"][1]), int(e.get("r", 0) or 0))
        u = _uid_of(e)
        if u:
            uid_info[u] = (om, sp.is_bag)
        # Also register socketed gems if they carry dict metadata with _shop_uid
        for g in (e.get("gems") or ()):
            if isinstance(g, dict):
                gu = _uid_of(g)
                if gu:
                    uid_info[gu] = (om, False)

    sat = 0
    sat_uids: Set[str] = set()
    for grp in active_fusions:
        cu = str(grp.get("center_uid") or "")
        ings = [str(x) for x in (grp.get("ingredient_uids") or ())]
        if not cu or not ings or cu not in uid_info:
            continue
        c_om, c_is_bag = uid_info[cu]
        c_adj = _adj4(c_om)
        ok_all = True
        for iu in ings:
            if iu not in uid_info:
                ok_all = False
                break
            i_om, i_is_bag = uid_info[iu]
            # Godot getCraftableNeighbors: bag overlap OR 4-adjacent OR same host (socketed)
            if c_is_bag or i_is_bag:
                linked = bool(c_om & i_om)
            else:
                linked = bool((c_om & i_om) or (c_adj & i_om))
            if not linked:
                ok_all = False
                break
        if ok_all:
            sat += 1
            sat_uids.add(cu)
            sat_uids.update(ings)
    return sat, sat_uids


class BatchDirectPlacer:
    """High-throughput cross-environment GPU-batched Fast-Direct placement engine."""

    def __init__(
        self,
        spatial_policy,
        surrogate_fn,
        affinity_placer=None,
        *,
        cat: Optional[UniversalCatalogV3] = None,
        chunk_b: int = 64,
    ):
        self.pol = spatial_policy
        self.surr = surrogate_fn
        self.aff = affinity_placer
        self.cat = cat or get_catalog_v3()
        self.tbl = get_placement_table_v3()
        self.chunk_b = min(int(chunk_b), int(getattr(spatial_policy, "_max_b", 64)))

    def _build_craft_and_order(
        self,
        bags: List[dict],
        items: List[dict],
        active_fusions: Sequence[dict],
        keep_storage_uids: Set[str],
        require_active_uids: Set[str],
        mode_i: int,
        rng: random.Random,
    ) -> Tuple[List[dict], List[dict], List[dict], Dict[str, Tuple[str, bool]]]:
        """Partition items into (bags_to_place, items_to_place, forced_storage, craft_parent_map).

        craft_parent_map[ing_uid] = (center_uid, is_bag_link)
        ensures center_uid is placed immediately before its ingredients so hard-masking applies cleanly!
        """
        cat = self.cat
        forced_storage: List[dict] = []
        avail_items: List[dict] = []
        for e in items:
            u = _uid_of(e)
            if u and u in keep_storage_uids:
                forced_storage.append(_keep_entry(e, keep_placement=False))
            else:
                avail_items.append(_keep_entry(e, keep_placement=False))

        avail_bags = [_keep_entry(b, keep_placement=False) for b in bags]
        bag_uids = {_uid_of(b) for b in avail_bags if _uid_of(b)}
        item_by_uid = {_uid_of(e): e for e in avail_items if _uid_of(e)}

        # Order bags: largest & special bags first (randomized)
        b_rem = sorted(
            avail_bags,
            key=lambda b: (-cat.spec_of(b["id"]).n_cells, -int(_bag_is_special(cat.spec_of(b["id"]))), rng.random()),
        )

        # Extract active_fusion priority prefix
        craft_parent: Dict[str, Tuple[str, bool]] = {}
        craft_prefix: List[dict] = []
        used_in_prefix: Set[str] = set()

        for grp in active_fusions or ():
            cu = str(grp.get("center_uid") or "")
            ings = [str(x) for x in (grp.get("ingredient_uids") or ())]
            if not cu or not ings:
                continue
            if cu in bag_uids:
                # Bag is center -> place non-bag ingredients overlapping this bag
                for iu in ings:
                    if iu in item_by_uid and iu not in used_in_prefix:
                        craft_parent[iu] = (cu, True)
                        craft_prefix.append(item_by_uid[iu])
                        used_in_prefix.add(iu)
            elif cu in item_by_uid and cu not in used_in_prefix:
                # Item is center -> place center first, then all non-bag ingredients adjacent to center!
                bag_ing = next((iu for iu in ings if iu in bag_uids), None)
                if bag_ing is not None:
                    craft_parent[cu] = (bag_ing, True)
                craft_prefix.append(item_by_uid[cu])
                used_in_prefix.add(cu)
                for iu in ings:
                    if iu in item_by_uid and iu not in used_in_prefix:
                        craft_parent[iu] = (cu, False)
                        craft_prefix.append(item_by_uid[iu])
                        used_in_prefix.add(iu)

        # Also prioritize require_active_uids (e.g. active shop modifiers toggled ON) right after crafts
        req_prefix: List[dict] = []
        rest_items: List[dict] = []
        for e in avail_items:
            u = _uid_of(e)
            if u and u in used_in_prefix:
                continue
            if u and u in require_active_uids:
                req_prefix.append(e)
            else:
                rest_items.append(e)

        # Remaining items ordered by 3 complementary zero-hardcoding schedules (size / Prim BFS / DFS chain)
        if self.aff is not None and (mode_i % 3 == 1) and len(rest_items) >= 4:
            m_it = len(rest_items)
            specs_it = [cat.spec_of(e["id"]) for e in rest_items]
            idxs_it = [sp.idx for sp in specs_it]
            syn = self.aff.inventory_synergy_matrix(idxs_it)
            hub_deg = syn.sum(axis=1)
            prios_it = np.array([self.aff.item_priority(ix) for ix in idxs_it], dtype=np.float32)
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
            rest_ordered = [rest_items[u_i] for u_i in seq_u]
        elif self.aff is not None and (mode_i % 3 == 2) and len(rest_items) >= 4:
            m_it = len(rest_items)
            specs_it = [cat.spec_of(e["id"]) for e in rest_items]
            idxs_it = [sp.idx for sp in specs_it]
            syn = self.aff.inventory_synergy_matrix(idxs_it)
            a_st = self.aff.a_star
            dir_syn = np.zeros((m_it, m_it), dtype=np.float32)
            for a_i in range(m_it):
                ui = idxs_it[a_i]
                for b_i in range(m_it):
                    if a_i != b_i:
                        vi = idxs_it[b_i]
                        dir_syn[a_i, b_i] = float(max(0.0, a_st[:, ui, vi].max()))
            cells_it = np.array([sp.n_cells for sp in specs_it], dtype=np.float32)
            out_deg = dir_syn.sum(axis=1)
            in_deg = dir_syn.sum(axis=0)
            rem_set = set(range(m_it))
            start_sc = cells_it * 1.1 + (out_deg - 0.3 * in_deg) * 0.9 + np.array([rng.uniform(-1.5, 1.5) for _ in range(m_it)], dtype=np.float32)
            cur_u = int(np.argmax(start_sc))
            seq_u = [cur_u]
            rem_set.remove(cur_u)
            while rem_set:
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
            rest_ordered = [rest_items[u_i] for u_i in seq_u]
        else:
            if self.aff is not None:
                rest_ordered = sorted(
                    rest_items,
                    key=lambda e: -(cat.spec_of(e["id"]).n_cells * 2.2 + sum(cat.spec_of(e["id"]).star_counts) * 0.4 + self.aff.item_priority(cat.spec_of(e["id"]).idx) * 0.4) + rng.uniform(-1.0, 1.0),
                )
            else:
                rest_ordered = sorted(
                    rest_items,
                    key=lambda e: -(cat.spec_of(e["id"]).n_cells * 2.2 + sum(cat.spec_of(e["id"]).star_counts) * 0.4 + cat.spec_of(e["id"]).price * 0.15) + rng.uniform(-1.0, 1.0),
                )

        i_rem = craft_prefix + req_prefix + rest_ordered
        return b_rem, i_rem, forced_storage, craft_parent

    def _run_lockstep_chunk(self, states_chunk: List[dict], rng: random.Random) -> List[dict]:
        """Run lockstep construction/repair within the spatial runner's batch capacity."""
        pol = self.pol
        cat = self.cat
        tbl = self.tbl
        k2i = cat.key_to_idx
        c_lib = pol._c_lib
        assert c_lib is not None, "BatchDirectPlacer requires native C11 libbpb_fast.dll"

        # Init C state arrays per board
        for st in states_chunk:
            ba = np.empty((4, 64), dtype=np.int32)
            ia = np.empty((4, 128), dtype=np.int32)
            nb = 0
            uid_om: Dict[str, int] = {}
            for bg in st["placed_bags"]:
                u_idx = k2i[bg["id"]]
                ba[0, nb] = u_idx; ba[1, nb] = bg["at"][0]; ba[2, nb] = bg["at"][1]; ba[3, nb] = (bg["r"] // 90) % 4
                nb += 1
                bu = _uid_of(bg)
                if bu:
                    uid_om[bu] = cat.item_occ_mask(cat.specs[u_idx], bg["at"][0], bg["at"][1], bg["r"])
            ni = 0
            for it in st["placed_items"]:
                u_idx = k2i[it["id"]]
                ia[0, ni] = u_idx; ia[1, ni] = it["at"][0]; ia[2, ni] = it["at"][1]; ia[3, ni] = (it["r"] // 90) % 4
                ni += 1
                iu = _uid_of(it)
                if iu:
                    uid_om[iu] = cat.item_occ_mask(cat.specs[u_idx], it["at"][0], it["at"][1], it["r"])
            st["ba"] = ba; st["nb"] = nb
            st["bp"] = (_p_i32(ba[0]), _p_i32(ba[1]), _p_i32(ba[2]), _p_i32(ba[3]))
            st["ia"] = ia; st["ni"] = ni
            st["ip"] = (_p_i32(ia[0]), _p_i32(ia[1]), _p_i32(ia[2]), _p_i32(ia[3]))
            st["uid_om"] = uid_om

        # Phase 1: Lockstep bag placement
        max_b = max((len(s["b_rem"]) for s in states_chunk), default=0)
        for _ in range(max_b):
            active = []
            bi = 0
            ks = []
            k_max = 0
            for si, st in enumerate(states_chunk):
                if not st["alive"] or st["b_pos"] >= len(st["b_rem"]):
                    continue
                b = st["b_rem"][st["b_pos"]]
                u_idx = k2i[b["id"]]
                kk = fast_step_into_buffers(
                    c_lib, u_idx, st["bag_mask"], 0,
                    st["nb"], *st["bp"], 0, *st["ip"],
                    st["rnd"], len(st["b_rem"]) - st["b_pos"],
                    pol._b_lidx[bi], pol._b_sp[bi], pol._b_cf[bi], pol._b_ow[bi],
                    pol._b_sw[bi], pol._b_ctx[bi], pol._b_ig[bi], pol._b_bg[bi],
                )
                if kk <= 0:
                    # Bag physically cannot fit anywhere on remaining 7x9 grid -> overflow to storage instead of dying!
                    st["storage"].append(_keep_entry(b, keep_placement=False))
                    st["b_pos"] += 1
                    continue
                pol._b_idx[bi] = u_idx
                if pol.use_v4:
                    rem_b = st["b_rem"][st["b_pos"] + 1 :]
                    if rem_b:
                        pol._b_rm[bi] = cat.item_feats[[k2i[x["id"]] for x in rem_b]].mean(axis=0)
                    else:
                        pol._b_rm[bi].fill(0.0)
                ks.append(kk)
                if kk > k_max:
                    k_max = kk
                active.append((si, b, u_idx, bi, kk))
                bi += 1
            if bi == 0:
                # Every current bag overflowed. Later bags still need a placement
                # attempt or a storage entry, even if the whole chunk is full.
                continue
            out_np = pol._forward_preallocated(bi, k_max, ks)
            for si, b, u_idx, row_i, kk in active:
                st = states_chunk[si]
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
                p = tbl.cands[u_idx][int(pol._b_lidx[row_i, pick])]
                placed_e = {**_keep_entry(b, keep_placement=False), "at": [p.r, p.c], "r": p.rot_deg}
                st["placed_bags"].append(placed_e)
                nb_i = st["nb"]
                ba = st["ba"]
                ba[0, nb_i] = u_idx; ba[1, nb_i] = p.r; ba[2, nb_i] = p.c; ba[3, nb_i] = p.rot_idx
                st["nb"] = nb_i + 1
                st["bag_mask"] |= p.occ_mask
                bu = _uid_of(placed_e)
                if bu:
                    st["uid_om"][bu] = p.occ_mask
                st["b_pos"] += 1

        # Precompute O(1) incremental remaining-inventory feature sum
        if pol.use_v4:
            for st in states_chunk:
                if st["alive"]:
                    st["rem_sum"] = (
                        cat.item_feats[[k2i[x["id"]] for x in st["i_rem"]]].sum(axis=0).astype(np.float32)
                        if st["i_rem"]
                        else np.zeros(D_ITEM_FEAT, dtype=np.float32)
                    )

        # Phase 2: Lockstep item placement with EXACT active_fusions hard mask!
        max_i = max((len(s["i_rem"]) for s in states_chunk), default=0)
        for _ in range(max_i):
            active = []
            bi = 0
            ks = []
            k_max = 0
            for si, st in enumerate(states_chunk):
                if not st["alive"] or st["i_pos"] >= len(st["i_rem"]):
                    continue
                e = st["i_rem"][st["i_pos"]]
                u_idx = k2i[e["id"]]
                sp = cat.specs[u_idx]
                free_mask = st["bag_mask"] & ~st["item_mask"]
                if pol.use_v4:
                    st["rem_sum"] = st["rem_sum"] - cat.item_feats[u_idx]
                if free_mask.bit_count() < sp.n_cells:
                    st["storage"].append(_keep_entry(e, keep_placement=False))
                    st["i_pos"] += 1
                    continue

                # Check if this item has an active_fusions parent constraint!
                c_lidx_in = None
                eu = _uid_of(e)
                cp_info = st["craft_parent"].get(eu) if eu else None
                if cp_info is not None:
                    parent_uid, is_bag_link = cp_info
                    p_om = st["uid_om"].get(parent_uid)
                    if p_om is not None:
                        req_mask = p_om if is_bag_link else _adj4(p_om)
                        # Filter strictly to candidates touching req_mask (hard crafting bond!)
                        cands_u = tbl.cands[u_idx]
                        filt = [
                            ci for ci, pc in enumerate(cands_u)
                            if (pc.occ_mask & ~free_mask) == 0 and (pc.occ_mask & req_mask) != 0
                        ]
                        if filt:
                            c_lidx_in = np.array(filt, dtype=np.int32)
                        # If filt is empty (physically impossible), fall back gracefully to unconstrained legal placement

                n_after = len(st["i_rem"]) - st["i_pos"] - 1
                kk = fast_step_into_buffers(
                    c_lib, u_idx, st["bag_mask"], st["item_mask"],
                    st["nb"], *st["bp"], st["ni"], *st["ip"],
                    st["rnd"], n_after + 1,
                    pol._b_lidx[bi], pol._b_sp[bi], pol._b_cf[bi], pol._b_ow[bi],
                    pol._b_sw[bi], pol._b_ctx[bi], pol._b_ig[bi], pol._b_bg[bi],
                    cand_local_indices=c_lidx_in,
                )
                if kk <= 0:
                    st["storage"].append(_keep_entry(e, keep_placement=False))
                    st["i_pos"] += 1
                    continue
                pol._b_idx[bi] = u_idx
                if pol.use_v4:
                    if n_after > 0:
                        pol._b_rm[bi] = st["rem_sum"] * (1.0 / float(n_after))
                    else:
                        pol._b_rm[bi].fill(0.0)
                ks.append(kk)
                if kk > k_max:
                    k_max = kk
                active.append((si, e, u_idx, bi, kk))
                bi += 1
            if bi == 0:
                continue
            out_np = pol._forward_preallocated(bi, k_max, ks)
            for si, e, u_idx, row_i, kk in active:
                st = states_chunk[si]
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
                p = tbl.cands[u_idx][int(pol._b_lidx[row_i, pick])]
                placed_e = {**_keep_entry(e, keep_placement=False), "at": [p.r, p.c], "r": p.rot_deg}
                st["placed_items"].append(placed_e)
                ni_i = st["ni"]
                ia = st["ia"]
                ia[0, ni_i] = u_idx; ia[1, ni_i] = p.r; ia[2, ni_i] = p.c; ia[3, ni_i] = p.rot_idx
                st["ni"] = ni_i + 1
                st["item_mask"] |= p.occ_mask
                iu = _uid_of(placed_e)
                if iu:
                    st["uid_om"][iu] = p.occ_mask
                st["i_pos"] += 1

        out = []
        for st in states_chunk:
            if not st["alive"]:
                continue
            b = {
                **st["base_state"],
                "items": st["placed_bags"] + st["placed_items"],
                "storage": st["forced_storage"] + st["storage"],
                "_origin": st["origin"],
                "_env_idx": st["env_idx"],
            }
            if is_valid_layout_v3({"items": b["items"], "storage": []}, cat):
                out.append(b)
        return out

    def place_batch(
        self,
        states: Sequence[dict],
        *,
        k_per_state: int = 8,
        lns_waves: int = 1,
        repairs_per_wave: int = 4,
        do_swap_polish: bool = False,
        do_bag_polish: bool = True,
        do_gem_polish: bool = True,
        active_fusions_list: Optional[Sequence[Sequence[dict]]] = None,
        keep_storage_uids_list: Optional[Sequence[Set[str]]] = None,
        require_active_uids_list: Optional[Sequence[Set[str]]] = None,
        seed: int = 42,
    ) -> List[dict]:
        """Place M independent inventories simultaneously in lockstep GPU batches!

        Returns a list of M result dicts:
          {"board", "surr_score", "item_blame", "satisfied_fusions", "total_fusions", "elapsed_s", "origin"}
        """
        t0 = time.perf_counter()
        m_envs = len(states)
        if m_envs == 0:
            return []
        rng = random.Random(seed)
        cat, tbl = self.cat, self.tbl
        temps = (0.0, 0.14, 0.22, 0.30, 0.38, 0.48, 0.60, 0.72)

        # 1. Build initial M * K state descriptors across all M environments
        all_init_states: List[dict] = []
        env_meta = []
        for ei, st in enumerate(states):
            cold = strip_positions_to_inventory(st)
            bags, items = [], []
            for e in list(cold.get("items") or []) + list(cold.get("storage") or []):
                key = e.get("id") or e.get("key") or ""
                if not key:
                    continue
                ce = _keep_entry(e, keep_placement=False)
                if cat.spec_of(key).is_bag:
                    bags.append(ce)
                else:
                    items.append(ce)
            af = list(active_fusions_list[ei]) if (active_fusions_list is not None and active_fusions_list[ei]) else []
            ks_u = set(keep_storage_uids_list[ei]) if (keep_storage_uids_list is not None and keep_storage_uids_list[ei]) else set()
            ra_u = set(require_active_uids_list[ei]) if (require_active_uids_list is not None and require_active_uids_list[ei]) else set()
            has_gems = any(cat.spec_of(e["id"]).is_gem for e in items) or any(e.get("gems") for e in items)
            env_meta.append({"cold": cold, "bags": bags, "items": items, "af": af, "ks_u": ks_u, "ra_u": ra_u, "has_gems": has_gems, "rnd": float(st.get("round") or 16)})

            for ki in range(k_per_state):
                b_rem, i_rem, f_sto, cp_map = self._build_craft_and_order(bags, items, af, ks_u, ra_u, ki, rng)
                all_init_states.append({
                    "alive": True,
                    "env_idx": ei,
                    "base_state": cold,
                    "rnd": float(st.get("round") or 16),
                    "temp": temps[ki % len(temps)],
                    "origin": f"bd_t{temps[ki % len(temps)]:.2f}",
                    "placed_bags": [],
                    "bag_mask": 0,
                    "b_rem": b_rem,
                    "b_pos": 0,
                    "placed_items": [],
                    "item_mask": 0,
                    "i_rem": i_rem,
                    "i_pos": 0,
                    "storage": [],
                    "forced_storage": list(f_sto),
                    "craft_parent": cp_map,
                })

        # Run lockstep construction in chunks of `self.chunk_b` (64 boards/GPU batch!)
        built_by_env: List[List[dict]] = [[] for _ in range(m_envs)]
        seen_by_env: List[Set[str]] = [set() for _ in range(m_envs)]
        for off in range(0, len(all_init_states), self.chunk_b):
            chunk = all_init_states[off : off + self.chunk_b]
            res_chunk = self._run_lockstep_chunk(chunk, rng)
            for b in res_chunk:
                ei = int(b.pop("_env_idx"))
                em = env_meta[ei]
                # Fast greedy gem polish ONLY when no fusion involves gems (never breaks gem crafting bonds!)
                if self.aff is not None and em["has_gems"] and not em["af"]:
                    b = self.aff.optimize_gems_greedy(b, rng=rng, noise=0.0)
                sig = layout_signature_v3(b)
                if sig not in seen_by_env[ei]:
                    seen_by_env[ei].add(sig)
                    built_by_env[ei].append(b)

        # Fallback for any env where all K attempts failed (rare dense bag edge case)
        for ei in range(m_envs):
            if not built_by_env[ei]:
                em = env_meta[ei]
                bag_port = generate_bag_portfolio(em["bags"], cat, tbl, rng, n_target=4, max_time_s=0.04)
                prio_fn = self.aff.item_priority if self.aff is not None else None
                rep_cb = self.aff.make_repair_callback(noise=0.2, rng=rng) if self.aff is not None else None
                avail_it = [e for e in em["items"] if _uid_of(e) not in em["ks_u"]]
                f_sto = [_keep_entry(e, keep_placement=False) for e in em["items"] if _uid_of(e) in em["ks_u"]]
                for pb, bm in bag_port[:2]:
                    b = pack_items_into_board(em["cold"], pb, bm, [], 0, avail_it, cat, tbl, rng, item_priority_fn=prio_fn, repair_scorer=rep_cb)
                    if b is not None and is_valid_layout_v3({"items": b["items"], "storage": []}, cat):
                        if f_sto:
                            b["storage"] = f_sto + list(b.get("storage") or [])
                        built_by_env[ei].append(b)
                        seen_by_env[ei].add(layout_signature_v3(b))
                        break
                # Guaranteed-legal greedy fallback (handles >63 bag cells / extreme inventories without ever crashing!)
                if not built_by_env[ei]:
                    placed_b, sto_b, bm = [], [], 0
                    for bg in sorted(em["bags"], key=lambda x: -cat.spec_of(x["id"]).n_cells):
                        sp = cat.spec_of(bg["id"])
                        ok_p = None
                        for p in tbl.cands[sp.idx]:
                            if (p.occ_mask & bm) == 0:
                                ok_p = p
                                break
                        if ok_p is not None:
                            placed_b.append({**_keep_entry(bg, keep_placement=False), "at": [ok_p.r, ok_p.c], "r": ok_p.rot_deg})
                            bm |= ok_p.occ_mask
                        else:
                            sto_b.append(_keep_entry(bg, keep_placement=False))
                    placed_i, sto_i, im = [], [], 0
                    for it in sorted(avail_it, key=lambda x: -cat.spec_of(x["id"]).n_cells):
                        sp = cat.spec_of(it["id"])
                        free_m = bm & ~im
                        ok_p = None
                        if free_m.bit_count() >= sp.n_cells:
                            for p in tbl.cands[sp.idx]:
                                if (p.occ_mask & ~free_m) == 0:
                                    ok_p = p
                                    break
                        if ok_p is not None:
                            placed_i.append({**_keep_entry(it, keep_placement=False), "at": [ok_p.r, ok_p.c], "r": ok_p.rot_deg})
                            im |= ok_p.occ_mask
                        else:
                            sto_i.append(_keep_entry(it, keep_placement=False))
                    b_fb = {**em["cold"], "items": placed_b + placed_i, "storage": f_sto + sto_b + sto_i, "_origin": "greedy_fb"}
                    built_by_env[ei].append(b_fb)
                    seen_by_env[ei].add(layout_signature_v3(b_fb))

        # 2. Score ALL candidates across ALL M environments in ONE batched V5 GPU pass (with item_blame!)
        flat_cands: List[dict] = []
        flat_owner: List[int] = []
        for ei in range(m_envs):
            for b in built_by_env[ei]:
                flat_cands.append(b)
                flat_owner.append(ei)

        all_scores, all_blames = self.surr(flat_cands) if flat_cands else (np.zeros(0, dtype=np.float32), [])
        # Per-env ranked pool: List[(n_sat, v5_score, board, blame_or_None)]
        pool_by_env: List[List[Tuple[int, float, dict, Optional[np.ndarray]]]] = [[] for _ in range(m_envs)]
        for idx_c, b in enumerate(flat_cands):
            ei = flat_owner[idx_c]
            sc = float(all_scores[idx_c])
            bl = all_blames[idx_c] if all_blames is not None else None
            nsat, _ = count_satisfied_fusions(b, env_meta[ei]["af"], cat)
            pool_by_env[ei].append((nsat, sc, b, bl))
        for ei in range(m_envs):
            pool_by_env[ei].sort(key=lambda x: (x[0], x[1]), reverse=True)

        # 3. Multi-wave Blame-Guided Neural LNS Repair across all M environments in lockstep!
        for wave in range(lns_waves):
            repair_states: List[dict] = []
            for ei in range(m_envs):
                pool_e = pool_by_env[ei]
                em = env_meta[ei]
                if not pool_e or len(em["items"]) < 6:
                    continue
                top_parents = pool_e[: min(3, len(pool_e))]
                for ri in range(repairs_per_wave):
                    nsat_p, _, parent, blame = top_parents[ri % len(top_parents)]
                    _, locked_craft_uids = count_satisfied_fusions(parent, em["af"], cat)
                    p_bags = [_keep_entry(e, keep_placement=True) for e in parent["items"] if cat.spec_of(e["id"]).is_bag]
                    p_items = [_keep_entry(e, keep_placement=True) for e in parent["items"] if not cat.spec_of(e["id"]).is_bag]
                    if len(p_items) < 4:
                        continue
                    bm = 0
                    for bg in p_bags:
                        bm |= cat.item_occ_mask(cat.spec_of(bg["id"]), bg["at"][0], bg["at"][1], bg["r"])

                    # Alternate: 50% neural-blame-centered cluster destroy + 50% spatial 4x4 window hole destroy!
                    use_blame = (ri % 2 == 0) and (blame is not None) and (len(blame) >= len(p_bags) + len(p_items))
                    if use_blame:
                        # Map item blame from parent["items"] order -> pick worst-scoring non-locked item as epicenter!
                        nb_p = len(p_bags)
                        cand_pivots = []
                        for pi_j, it in enumerate(p_items):
                            if _uid_of(it) in locked_craft_uids:
                                continue
                            # parent["items"] = placed_bags + placed_items
                            bval = float(blame[nb_p + pi_j])
                            cand_pivots.append((bval, pi_j, it))
                        if cand_pivots:
                            cand_pivots.sort(key=lambda x: x[0], reverse=True)
                            piv = cand_pivots[rng.randrange(min(3, len(cand_pivots)))][2]
                            pr, pc = int(piv["at"][0]), int(piv["at"][1])
                            r0 = max(0, min(ROWS - 4, pr - 1))
                            c0 = max(0, min(COLS - 4, pc - 1))
                            wh, ww = 4, 4
                        else:
                            wh, ww = rng.choice(((3, 4), (4, 4), (4, 5)))
                            r0 = rng.randint(0, ROWS - wh)
                            c0 = rng.randint(0, COLS - ww)
                    else:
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
                        iu = _uid_of(it)
                        # NEVER break an already-satisfied active_fusions group!
                        if (im & wmask) and (iu not in locked_craft_uids):
                            lifted.append(_keep_entry(it, keep_placement=False))
                        else:
                            kept.append(it)
                            kmask |= im
                    # Repair fixes the bag layer. Never pass a stored bag to the
                    # item-layer placement kernel.
                    f_sto = []
                    for se in (parent.get("storage") or ()):
                        if _uid_of(se) in em["ks_u"] or cat.spec_of(se["id"]).is_bag:
                            f_sto.append(_keep_entry(se, keep_placement=False))
                        else:
                            lifted.append(_keep_entry(se, keep_placement=False))
                    if not lifted:
                        continue
                    # Sort lifted items: largest/highest-priority first
                    if self.aff is not None:
                        lifted.sort(
                            key=lambda e: -(cat.spec_of(e["id"]).n_cells * 2.2 + sum(cat.spec_of(e["id"]).star_counts) * 0.4 + self.aff.item_priority(cat.spec_of(e["id"]).idx) * 0.4) + rng.uniform(-0.8, 0.8)
                        )
                    else:
                        lifted.sort(key=lambda e: -(cat.spec_of(e["id"]).n_cells * 2.2) + rng.uniform(-0.8, 0.8))

                    repair_states.append({
                        "alive": True,
                        "env_idx": ei,
                        "base_state": em["cold"],
                        "rnd": em["rnd"],
                        "temp": 0.08 + 0.12 * (ri % 4),
                        "origin": f"bd_lns{wave+1}_{'blame' if use_blame else 'win'}",
                        "placed_bags": p_bags,
                        "bag_mask": bm,
                        "b_rem": [],
                        "b_pos": 0,
                        "placed_items": kept,
                        "item_mask": kmask,
                        "i_rem": lifted,
                        "i_pos": 0,
                        "storage": [],
                        "forced_storage": f_sto,
                        "craft_parent": {},
                    })

            if not repair_states:
                break
            new_flat: List[dict] = []
            new_owner: List[int] = []
            for off in range(0, len(repair_states), self.chunk_b):
                chunk = repair_states[off : off + self.chunk_b]
                repaired = self._run_lockstep_chunk(chunk, rng)
                for rb in repaired:
                    ei = int(rb.pop("_env_idx"))
                    em = env_meta[ei]
                    if self.aff is not None and em["has_gems"] and not em["af"]:
                        rb = self.aff.optimize_gems_greedy(rb, rng=rng, noise=0.0)
                    sig = layout_signature_v3(rb)
                    if sig not in seen_by_env[ei]:
                        seen_by_env[ei].add(sig)
                        new_flat.append(rb)
                        new_owner.append(ei)
            if new_flat:
                r_scores, r_blames = self.surr(new_flat)
                for idx_r, rb in enumerate(new_flat):
                    ei = new_owner[idx_r]
                    nsat, _ = count_satisfied_fusions(rb, env_meta[ei]["af"], cat)
                    bl = r_blames[idx_r] if r_blames is not None else None
                    pool_by_env[ei].append((nsat, float(r_scores[idx_r]), rb, bl))
                for ei in range(m_envs):
                    pool_by_env[ei].sort(key=lambda x: (x[0], x[1]), reverse=True)

        # 3B. Optional Blame-Guided Local Swap/Rotate Polish (opt-in; preserves craft bonds!)
        if do_swap_polish and lns_waves >= 1:
            from backpack_v3.search import op_local_swap_rotate
            swap_flat: List[dict] = []
            swap_owner: List[int] = []
            n_swaps = 16 if lns_waves >= 2 else 8
            for ei in range(m_envs):
                em = env_meta[ei]
                pool_e = pool_by_env[ei]
                if not pool_e or len(em["items"]) < 4 or em["af"] or em["ks_u"]:
                    continue
                rep_cb = self.aff.make_repair_callback(noise=0.25, rng=rng) if self.aff is not None else None
                for si_k in range(n_swaps):
                    _, _, parent, bl = pool_e[si_k % min(2, len(pool_e))]
                    cand_sw = op_local_swap_rotate(parent, cat, tbl, rng, item_blame=bl, repair_scorer=rep_cb)
                    if cand_sw is not None and is_valid_layout_v3(cand_sw, cat):
                        if self.aff is not None and em["has_gems"]:
                            cand_sw = self.aff.optimize_gems_greedy(cand_sw, rng=rng, noise=0.0)
                        sig = layout_signature_v3(cand_sw)
                        if sig not in seen_by_env[ei]:
                            seen_by_env[ei].add(sig)
                            cand_sw["_origin"] = "bd_swap"
                            swap_flat.append(cand_sw)
                            swap_owner.append(ei)
            if swap_flat:
                s_scores, s_blames = self.surr(swap_flat)
                for idx_s, sb in enumerate(swap_flat):
                    ei = swap_owner[idx_s]
                    nsat, _ = count_satisfied_fusions(sb, env_meta[ei]["af"], cat)
                    bl = s_blames[idx_s] if s_blames is not None else None
                    pool_by_env[ei].append((nsat, float(s_scores[idx_s]), sb, bl))
                for ei in range(m_envs):
                    pool_by_env[ei].sort(key=lambda x: (x[0], x[1]), reverse=True)

        # 4. Optional zero-collision V5 bag polish & gem polish on Top-1 (single-board / high-quality mode)
        results: List[dict] = []
        for ei in range(m_envs):
            em = env_meta[ei]
            nsat, best_sc, best_b, best_bl = pool_by_env[ei][0]
            best_origin = str(best_b.get("_origin", "batch_direct"))

            if do_bag_polish and not em["af"]:
                bp_b, bp_sc = v5_bag_polish(best_b, self.surr, cat, tbl, rng, max_passes=1, limit=24)
                if bp_sc > best_sc + 1e-5:
                    best_b, best_sc, best_origin = bp_b, bp_sc, best_origin + "+bag"

            if do_gem_polish and em["has_gems"] and not em["af"]:
                gem_props = enumerate_all_gem_moves(best_b, cat, rng, limit=16)
                if gem_props:
                    g_scores, g_bl = self.surr(gem_props)
                    gi = int(np.argmax(g_scores))
                    if float(g_scores[gi]) > best_sc + 1e-5:
                        best_b, best_sc = gem_props[gi], float(g_scores[gi])
                        best_bl = g_bl[gi] if g_bl is not None else best_bl
                        best_origin = best_origin + "+gem"

            results.append({
                "board": best_b,
                "win_rate": 0.0,
                "mean_margin": 0.0,
                "eval_count": 0,
                "surr_score": best_sc,
                "item_blame": best_bl,
                "satisfied_fusions": nsat,
                "total_fusions": len(em["af"]),
                "origin": best_origin,
                "lns_rounds": lns_waves,
                "unique_seen": len(seen_by_env[ei]),
                "total_sims": 0,
                "elapsed_s": (time.perf_counter() - t0) / max(1, m_envs),
            })
        return results
