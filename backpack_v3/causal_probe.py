"""Black-box Autonomous Causal Simulator Prober (Zero Hardcoding, Zero Human Data).

Discovers exact causal mechanics of all 519 items directly by running controlled
2-item paired experiments inside the v0.7.6 combat simulator (touching vs separated,
same RNG seed):
1. Causal Bag Matrix:     C_bag[bag_idx, item_idx]  (bag content synergy, 27 x 492)
2. Causal Star Matrix:    C_star[color, src, dst]   (exact 5-color star interaction, ~350 x 519)
3. Causal Gem Matrix:     C_gem[gem_idx, host_idx]  (exact gem-in-host vs loose synergy)

Outputs a compact cached `.npz` tensor usable both as zero-hardcoding edge/node features
for BoardTransformerV5 and as an exact causal placement prior for search.py!
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from backpack_v3 import COLS, OUTPUT_V3_DIR, ROWS, STAR_COLORS
from backpack_v3.catalog import N_STAR_COLORS, UniversalCatalogV3, get_catalog_v3
from backpack_v3.sim_backend import assemble_for_sim_v3, get_v3_simulator

CAUSAL_CACHE_PATH = OUTPUT_V3_DIR / "causal_physics_1_1_10.npz"


def _full_grid_bags(cat: UniversalCatalogV3, base_bag_key: str) -> List[dict]:
    """Tile 7x9 cleanly with neutral 2x2/1x1 bags so any 2 items can be placed anywhere."""
    # Find any 1x1 bag with 0 stars & 0 bag_speed_param, else tile with smallest neutral bag
    # Using purely generic runtime properties (zero hardcoded bag names!)
    neutral_1x1 = None
    neutral_2x2 = None
    for sp in cat.specs:
        if not sp.is_bag:
            continue
        if sum(sp.star_counts) == 0 and sp.bag_speed_param == 0.0 and sp.block == 0.0:
            if sp.n_cells == 1 and neutral_1x1 is None:
                neutral_1x1 = sp.key
            elif sp.n_cells == 4 and sp.bbox_hw[0] == (2, 2) and neutral_2x2 is None:
                neutral_2x2 = sp.key
    # Fallback to base_bag_key
    bags = []
    if neutral_2x2 is not None:
        for r in (0, 2, 4):
            for c in (0, 2, 4, 6):
                bags.append({"id": neutral_2x2, "at": [r, c], "r": 0, "gems": []})
    elif neutral_1x1 is not None:
        for r in range(ROWS):
            for c in range(COLS):
                bags.append({"id": neutral_1x1, "at": [r, c], "r": 0, "gems": []})
    else:
        for r in (0, 2, 4):
            for c in (0, 2, 4, 6):
                bags.append({"id": base_bag_key, "at": [r, c], "r": 0, "gems": []})
    return bags


def _make_sparring_opponents(cat: UniversalCatalogV3, base_bags: Sequence[dict]) -> List[dict]:
    """Create 2 complementary neutral sparring opponents purely by runtime stats (zero names!):
    1) Steady tanky bruiser (triggers long scaling, mana, vampiric, charge, card, buff engines)
    2) Fast debuff/damage aggressor (drops player HP <50% and inflicts debuffs so potions/heals/cleanses fire!)
    """
    weap = min(
        (sp for sp in cat.specs if not sp.is_bag and sp.dps > 1.0 and sp.stamina_cost > 0 and sp.n_cells <= 3 and sum(sp.star_counts) == 0),
        key=lambda sp: abs(sp.dps - 2.5),
    )
    armor = min(
        (sp for sp in cat.specs if not sp.is_bag and sp.block >= 15 and sp.n_cells <= 6 and sum(sp.star_counts) == 0),
        key=lambda sp: abs(sp.block - 30),
    )
    # Pick a high-DPS weapon + debuff-inflicting item purely by runtime stats (gainedStacks or removedStacks or poison/blind/cold namedParams)
    fast_weap = max(
        (sp for sp in cat.specs if not sp.is_bag and sp.dps > 2.0 and sp.cd > 0 and sp.cd <= 2.2 and sp.n_cells <= 4),
        key=lambda sp: sp.dps,
    )
    # Pick an item with high debuff activity (e.g. has poison/cold/blind param > 0 and cd > 0)
    debuff_items = [
        sp for sp in cat.specs
        if not sp.is_bag and sp.cd > 0 and sp.n_cells <= 2
        and (cat.runtime["items"][sp.key]["descr"].get("namedParams") or {}).get("poison", 0) > 0
    ]
    debuff_it = debuff_items[0] if debuff_items else fast_weap

    opp_tank = {
        "character": "Adventurer", "round": 12, "rating": 500,
        "health_override": 380.0, "base_max_stamina": 6.0, "snapshot_stamina": 6.0,
        "class_modifiers": {"health": 380.0, "stamina": 6.0, "stamina_regen": 1.2},
        "items": list(base_bags) + [
            {"id": weap.key, "at": [0, 0], "r": 0, "gems": []},
            {"id": armor.key, "at": [0, 2], "r": 0, "gems": []},
        ],
        "storage": [],
    }
    opp_aggro = {
        "character": "Reaper", "round": 12, "rating": 500,
        "health_override": 260.0, "base_max_stamina": 8.0, "snapshot_stamina": 8.0,
        "class_modifiers": {"health": 260.0, "stamina": 8.0, "stamina_regen": 2.0},
        "items": list(base_bags) + [
            {"id": fast_weap.key, "at": [0, 0], "r": 0, "gems": []},
            {"id": debuff_it.key, "at": [0, 3], "r": 0, "gems": []},
            {"id": debuff_it.key, "at": [0, 5], "r": 0, "gems": []},
        ],
        "storage": [],
    }
    return [opp_tank, opp_aggro]


def _find_touching_and_separated_placements(
    cat: UniversalCatalogV3,
    src_sp,
    dst_sp,
    ci: int,
    bag_mask: int,
) -> Optional[Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]]:
    """Find (src_pos, dst_touch_pos, dst_sep_pos) inside bag_mask where:
    - dst_touch overlaps src's color-ci star mask (and doesn't overlap src)
    - dst_sep does NOT overlap ANY of src's stars AND src does NOT overlap ANY of dst_sep's stars!
    """
    # Place src near center (r=2, c=3) or any valid spot with in-bounds color-ci stars
    for s_rot in (0, 90, 180, 270):
        sh, sw = src_sp.bbox_hw[(s_rot // 90) % 4]
        for sr in (2, 1, 3, 0, 4):
            for sc in (3, 2, 4, 1, 5, 0):
                if sr + sh > ROWS or sc + sw > COLS:
                    continue
                sm = cat.item_occ_mask(src_sp, sr, sc, s_rot)
                if sm < 0 or (sm & ~bag_mask):
                    continue
                sam, _ = cat.item_aff_masks(src_sp, sr, sc, s_rot)
                target_star = sam[ci] & bag_mask & ~sm
                if not target_star:
                    continue
                all_src_stars = 0
                for m in sam:
                    all_src_stars |= m

                # Find dst_touch overlapping target_star and dst_sep disjoint from all stars
                touch_pos = None
                sep_pos = None
                for d_rot in (0, 90):
                    dh, dw = dst_sp.bbox_hw[(d_rot // 90) % 4]
                    for dr in range(ROWS - dh + 1):
                        for dc in range(COLS - dw + 1):
                            dm = cat.item_occ_mask(dst_sp, dr, dc, d_rot)
                            if dm < 0 or (dm & ~bag_mask) or (dm & sm):
                                continue
                            if touch_pos is None and (dm & target_star):
                                touch_pos = (dr, dc, d_rot)
                            if sep_pos is None and (dm & all_src_stars) == 0:
                                dam, _ = cat.item_aff_masks(dst_sp, dr, dc, d_rot)
                                all_d_stars = 0
                                for m in dam:
                                    all_d_stars |= m
                                if (sm & all_d_stars) == 0:
                                    sep_pos = (dr, dc, d_rot)
                            if touch_pos is not None and sep_pos is not None:
                                return (sr, sc, s_rot), touch_pos, sep_pos
    return None


def _run_causal_probe_full(n_threads: int = 12) -> dict:
    """Measure exact causal bag, star, and gem matrices across all 519 1.1.10 items."""
    t0 = time.perf_counter()
    cat = get_catalog_v3()
    sim = get_v3_simulator()
    n_items = cat.n_items

    # Identify a neutral baseline bag purely by runtime stats (0 stars, 0 speed, 0 block, 2x2)
    neutral_bag = next(
        sp for sp in cat.specs
        if sp.is_bag and sum(sp.star_counts) == 0 and sp.bag_speed_param == 0.0 and sp.block == 0.0 and sp.n_cells == 4
    )
    base_bags = _full_grid_bags(cat, neutral_bag.key)
    bag_mask = 0
    for b in base_bags:
        bag_mask |= cat.item_occ_mask(cat.spec_of(b["id"]), b["at"][0], b["at"][1], b["r"])

    # Create 2 complementary sparring opponents: tanky scaling + fast debuff/damage aggressor
    opps = _make_sparring_opponents(cat, base_bags)
    opp_handles = [sim.pack_side(assemble_for_sim_v3(ob, cat.bag_keys), strict=True) for ob in opps]
    opp_handle = opp_handles[1]  # aggressive poison/debuff opponent triggers potions, heals, cleanses, block, AND long scaling!

    # Pick a neutral 1x1 passive item (0 stars, 0 cd, 0 dps, 0 block, 0 tags) for empty-star causal probing
    neutral_1x1_blocker = next(
        (sp for sp in cat.specs if not sp.is_bag and not sp.is_gem and sp.n_cells == 1 and sum(sp.star_counts) == 0 and sp.cd == 0.0 and sp.dps == 0.0),
        next(sp for sp in cat.specs if not sp.is_bag and sp.n_cells == 1 and sum(sp.star_counts) == 0),
    )

    def _make_player(bags, items, hp: float = 220.0):
        return {
            "character": "Adventurer",
            "round": 12,
            "rating": 500,
            "health_override": hp,
            "base_max_stamina": 6.0,
            "snapshot_stamina": 6.0,
            "class_modifiers": {"health": hp, "stamina": 6.0, "stamina_regen": 1.5},
            "items": list(bags) + list(items),
            "storage": [],
        }

    # Note: for potions/shields/cards, also check BOTH opp_handles[0] (tank) and opp_handles[1] (aggro/debuff)
    # when checking bag & gem & empty-star probes, and use opp_handles[1] (aggro+debuff) for full 327x492 star sweep!
    opt_seed1 = sim.make_options(seed=7771, round_id=12, formal_ev_gate=200000, max_time=45.0, record_per_item=True)

    def _combat_signature(r, n_bags: int, idx_a: int, idx_b: int = -1) -> Tuple[float, float, float, float]:
        """Extract causal observable tuple: (acts_a, acts_b, net_advantage, event_activity)."""
        a_act = float(r.item_activations[n_bags + idx_a]) if (n_bags + idx_a) < r.n_placed_items else 0.0
        b_act = float(r.item_activations[n_bags + idx_b]) if (idx_b >= 0 and (n_bags + idx_b) < r.n_placed_items) else 0.0
        # Net combat advantage: player dmg + heal + hp_diff - opp_dmg
        adv = (
            (r.player_hp - r.opponent_hp) / 300.0
            + (r.player_damage_dealt - r.opponent_damage_dealt) / 300.0
            + (r.player_healing_done - r.opponent_healing_done) / 300.0
            + 0.5 * float(r.player_wins)
        )
        return a_act, b_act, adv, float(r.event_count)

    # ────────────────── 1. CAUSAL BAG MATRIX (27 bags x 492 items) ──────────────────
    # Compare placing item v INSIDE bag b vs placing item v INSIDE neutral bag (with bag b placed empty elsewhere!)
    # Putting bag b on BOTH boards cancels global bag effects (like Stamina Sack +1 stamina or Protective Purse +block)
    # so ONLY true LOCAL containment effects (like Fanny Pack speed, Potion Belt, Scholar Bag, etc.) remain!!
    bag_specs = [sp for sp in cat.specs if sp.is_bag]
    item_specs = [sp for sp in cat.specs if not sp.is_bag]

    c_bag_hit = np.zeros((n_items, n_items), dtype=np.float32)      # binary causal interaction
    c_bag_delta = np.zeros((n_items, n_items), dtype=np.float32)    # signed advantage + activation delta

    bag_jobs = []
    bag_meta = []
    for bsp in bag_specs:
        if bsp.idx == neutral_bag.idx:
            continue
        # Place test bag at (0,0) and neutral 2x2 bags at (0,4),(2,4),(4,4) (guaranteed disjoint from (0,0)!)
        bh, bw = bsp.bbox_hw[0]
        bm = cat.item_occ_mask(bsp, 0, 0, 0)
        # Fill remaining cells around (0,4)..(5,7) with neutral 2x2 bags
        nb_list = [{"id": bsp.key, "at": [0, 0], "r": 0, "gems": []}]
        nb_mask = bm
        for rr in (0, 2, 4):
            for cc in (0, 2, 4, 6):
                nm = cat.item_occ_mask(neutral_bag, rr, cc, 0)
                if (nm & nb_mask) == 0:
                    nb_list.append({"id": neutral_bag.key, "at": [rr, cc], "r": 0, "gems": []})
                    nb_mask |= nm
        other_mask = nb_mask & ~bm
        n_b = len(nb_list)

        for isp in item_specs:
            # Find one placement overlapping test bag `bm`, and one placement completely inside `other_mask`
            in_pos = None
            out_pos = None
            for rot in (0, 90):
                ih, iw = isp.bbox_hw[(rot // 90) % 4]
                for r0 in range(ROWS - ih + 1):
                    for c0 in range(COLS - iw + 1):
                        im = cat.item_occ_mask(isp, r0, c0, rot)
                        if im < 0 or (im & ~nb_mask):
                            continue
                        if in_pos is None and (im & bm):
                            in_pos = (r0, c0, rot)
                        if out_pos is None and (im & ~other_mask) == 0:
                            # Also ensure not hit by test bag's stars if test bag has stars
                            bam, _ = cat.item_aff_masks(bsp, 0, 0, 0)
                            bs_union = bam[0] | bam[1] | bam[2] | bam[3] | bam[4]
                            if (im & bs_union) == 0:
                                out_pos = (r0, c0, rot)
                        if in_pos and out_pos:
                            break
                    if in_pos and out_pos:
                        break
                if in_pos and out_pos:
                    break
            if in_pos is None or out_pos is None:
                continue
            p_in = _make_player(nb_list, [{"id": isp.key, "at": [in_pos[0], in_pos[1]], "r": in_pos[2], "gems": []}])
            p_out = _make_player(nb_list, [{"id": isp.key, "at": [out_pos[0], out_pos[1]], "r": out_pos[2], "gems": []}])
            h_in = sim.pack_side(assemble_for_sim_v3(p_in, cat.bag_keys), strict=True)
            h_out = sim.pack_side(assemble_for_sim_v3(p_out, cat.bag_keys), strict=True)
            bag_jobs.append((h_in, opp_handle, opt_seed1))
            bag_jobs.append((h_out, opp_handle, opt_seed1))
            bag_meta.append((bsp.idx, isp.idx, n_b))

    t_b0 = time.perf_counter()
    bag_res = []
    for off in range(0, len(bag_jobs), 32768):
        bag_res.extend(sim.run_batch(bag_jobs[off : off + 32768], n_threads=n_threads, training=True))
    for k_i, (bidx, iidx, n_b) in enumerate(bag_meta):
        r_in, r_out = bag_res[2 * k_i], bag_res[2 * k_i + 1]
        a_in, _, adv_in, ev_in = _combat_signature(r_in, n_b, 0)
        a_out, _, adv_out, ev_out = _combat_signature(r_out, n_b, 0)
        d_act = a_in - a_out
        d_adv = adv_in - adv_out
        d_ev = ev_in - ev_out
        if abs(d_act) > 1e-6 or abs(d_adv) > 1e-4 or abs(d_ev) > 0.5:
            c_bag_hit[bidx, iidx] = 1.0
            c_bag_delta[bidx, iidx] = float(d_adv + 0.15 * np.sign(d_act) * math.log1p(abs(d_act)) + 0.02 * np.sign(d_ev) * math.log1p(abs(d_ev)))
    print(f"[causal_probe] Bag matrix: {len(bag_jobs)} fights in {time.perf_counter()-t_b0:.2f}s | causal bag-item hits={int(c_bag_hit.sum())}", flush=True)

    # ────────────────── 2. CAUSAL STAR MATRIX (all star items x universal 48-item cover + full 519!) ──────────────────
    # Wait: let's measure ALL star-casting items x ALL 492 non-bag items directly!
    # First find all (src_idx, color_idx) pairs that have stars
    star_sources = [
        (sp, ci) for sp in cat.specs
        for ci in range(N_STAR_COLORS)
        if sp.star_counts[ci] > 0
    ]
    print(f"[causal_probe] Probing {len(star_sources)} (item, star_color) sources x {len(item_specs)} targets...", flush=True)

    c_star_hit = np.zeros((N_STAR_COLORS, n_items, n_items), dtype=np.float32)
    c_star_delta = np.zeros((N_STAR_COLORS, n_items, n_items), dtype=np.float32)
    c_star_act_src = np.zeros((N_STAR_COLORS, n_items, n_items), dtype=np.float32)
    c_star_act_dst = np.zeros((N_STAR_COLORS, n_items, n_items), dtype=np.float32)

    n_base_bags = len(base_bags)
    t_s0 = time.perf_counter()
    tot_star_fights = 0

    # Process in chunks of 25 sources to keep RAM tiny and C++ batch size ~25k (peak throughput!)
    for s_off in range(0, len(star_sources), 25):
        chunk = star_sources[s_off : s_off + 25]
        jobs = []
        meta = []
        for src_sp, ci in chunk:
            if src_sp.is_bag:
                # Bag star test: place test bag at (2,3) and tile remaining space with neutral bags
                sm = cat.item_occ_mask(src_sp, 2, 3, 0)
                if sm < 0:
                    continue
                b_list = [{"id": src_sp.key, "at": [2, 3], "r": 0, "gems": []}]
                b_mask_cur = sm
                for rr in (0, 2, 4):
                    for cc in (0, 2, 4, 6):
                        nm = cat.item_occ_mask(neutral_bag, rr, cc, 0)
                        if (nm & b_mask_cur) == 0:
                            b_list.append({"id": neutral_bag.key, "at": [rr, cc], "r": 0, "gems": []})
                            b_mask_cur |= nm
                sam, _ = cat.item_aff_masks(src_sp, 2, 3, 0)
                target_star = sam[ci] & b_mask_cur & ~sm
                if not target_star:
                    continue
                all_s = sam[0] | sam[1] | sam[2] | sam[3] | sam[4] | sm
                n_b = len(b_list)
                for dst_sp in item_specs:
                    t_pos = s_pos = None
                    for rot in (0, 90):
                        dh, dw = dst_sp.bbox_hw[(rot // 90) % 4]
                        for dr in range(ROWS - dh + 1):
                            for dc in range(COLS - dw + 1):
                                dm = cat.item_occ_mask(dst_sp, dr, dc, rot)
                                if dm < 0 or (dm & ~b_mask_cur):
                                    continue
                                if t_pos is None and (dm & target_star) and (dm & sm) == 0:
                                    t_pos = (dr, dc, rot)
                                if s_pos is None and (dm & all_s) == 0:
                                    s_pos = (dr, dc, rot)
                                if t_pos and s_pos:
                                    break
                            if t_pos and s_pos:
                                break
                        if t_pos and s_pos:
                            break
                    if t_pos is None or s_pos is None:
                        continue
                    pt = _make_player(b_list, [{"id": dst_sp.key, "at": [t_pos[0], t_pos[1]], "r": t_pos[2], "gems": []}])
                    ps = _make_player(b_list, [{"id": dst_sp.key, "at": [s_pos[0], s_pos[1]], "r": s_pos[2], "gems": []}])
                    jobs.append((sim.pack_side(assemble_for_sim_v3(pt, cat.bag_keys), strict=True), opp_handle, opt_seed1))
                    jobs.append((sim.pack_side(assemble_for_sim_v3(ps, cat.bag_keys), strict=True), opp_handle, opt_seed1))
                    meta.append((ci, src_sp.idx, dst_sp.idx, n_b, True))
                continue

            # Non-bag star item: place src near center ONCE, precompute valid touch & sep positions per dst shape!
            src_pos = None
            src_sm = 0
            target_star = 0
            all_src_stars = 0
            for s_rot in (0, 90, 180, 270):
                sh, sw = src_sp.bbox_hw[(s_rot // 90) % 4]
                for sr in (2, 1, 3, 0, 4):
                    for sc in (3, 2, 4, 1, 5, 0):
                        if sr + sh > ROWS or sc + sw > COLS:
                            continue
                        sm = cat.item_occ_mask(src_sp, sr, sc, s_rot)
                        if sm < 0 or (sm & ~bag_mask):
                            continue
                        sam, _ = cat.item_aff_masks(src_sp, sr, sc, s_rot)
                        ts = sam[ci] & bag_mask & ~sm
                        if ts:
                            src_pos = (sr, sc, s_rot)
                            src_sm = sm
                            target_star = ts
                            all_src_stars = sam[0] | sam[1] | sam[2] | sam[3] | sam[4]
                            break
                    if src_pos:
                        break
                if src_pos:
                    break
            if src_pos is None:
                continue

            src_entry = {"id": src_sp.key, "at": [src_pos[0], src_pos[1]], "r": src_pos[2], "gems": []}
            for dst_sp in item_specs:
                t_pos = s_pos = None
                for d_rot in (0, 90):
                    dh, dw = dst_sp.bbox_hw[(d_rot // 90) % 4]
                    for dr in range(ROWS - dh + 1):
                        for dc in range(COLS - dw + 1):
                            dm = cat.item_occ_mask(dst_sp, dr, dc, d_rot)
                            if dm < 0 or (dm & ~bag_mask) or (dm & src_sm):
                                continue
                            if t_pos is None and (dm & target_star):
                                # Prefer dst not casting stars back onto src to isolate src->dst direction!
                                dam, _ = cat.item_aff_masks(dst_sp, dr, dc, d_rot)
                                if (src_sm & (dam[0] | dam[1] | dam[2] | dam[3] | dam[4])) == 0:
                                    t_pos = (dr, dc, d_rot)
                            if s_pos is None and (dm & all_src_stars) == 0:
                                dam, _ = cat.item_aff_masks(dst_sp, dr, dc, d_rot)
                                if (src_sm & (dam[0] | dam[1] | dam[2] | dam[3] | dam[4])) == 0:
                                    s_pos = (dr, dc, d_rot)
                            if t_pos and s_pos:
                                break
                        if t_pos and s_pos:
                            break
                    if t_pos and s_pos:
                        break
                # Fallback if mutual star overlap unavoidable (e.g. symmetric 3x3 stars)
                if t_pos is None:
                    for d_rot in (0, 90):
                        dh, dw = dst_sp.bbox_hw[(d_rot // 90) % 4]
                        for dr in range(ROWS - dh + 1):
                            for dc in range(COLS - dw + 1):
                                dm = cat.item_occ_mask(dst_sp, dr, dc, d_rot)
                                if dm >= 0 and (dm & ~bag_mask) == 0 and (dm & src_sm) == 0 and (dm & target_star):
                                    t_pos = (dr, dc, d_rot)
                                    break
                            if t_pos:
                                break
                        if t_pos:
                            break
                if t_pos is None or s_pos is None:
                    continue

                pt = _make_player(base_bags, [src_entry, {"id": dst_sp.key, "at": [t_pos[0], t_pos[1]], "r": t_pos[2], "gems": []}])
                ps = _make_player(base_bags, [src_entry, {"id": dst_sp.key, "at": [s_pos[0], s_pos[1]], "r": s_pos[2], "gems": []}])
                jobs.append((sim.pack_side(assemble_for_sim_v3(pt, cat.bag_keys), strict=True), opp_handle, opt_seed1))
                jobs.append((sim.pack_side(assemble_for_sim_v3(ps, cat.bag_keys), strict=True), opp_handle, opt_seed1))
                meta.append((ci, src_sp.idx, dst_sp.idx, n_base_bags, False))

        if not jobs:
            continue
        res = []
        for off in range(0, len(jobs), 32768):
            res.extend(sim.run_batch(jobs[off : off + 32768], n_threads=n_threads, training=True))
        tot_star_fights += len(jobs)
        for k_i, (ci, sidx, didx, n_b, src_is_bag) in enumerate(meta):
            rt, rs = res[2 * k_i], res[2 * k_i + 1]
            if src_is_bag:
                at_s, at_d, adv_t, ev_t = 0.0, *_combat_signature(rt, n_b, 0)[0:1], *_combat_signature(rt, n_b, 0)[2:4]
                as_s, as_d, adv_s, ev_s = 0.0, *_combat_signature(rs, n_b, 0)[0:1], *_combat_signature(rs, n_b, 0)[2:4]
            else:
                at_s, at_d, adv_t, ev_t = _combat_signature(rt, n_b, 0, 1)
                as_s, as_d, adv_s, ev_s = _combat_signature(rs, n_b, 0, 1)
            da_s = at_s - as_s
            da_d = at_d - as_d
            d_adv = adv_t - adv_s
            d_ev = ev_t - ev_s
            if abs(da_s) > 1e-6 or abs(da_d) > 1e-6 or abs(d_adv) > 1e-4 or abs(d_ev) > 0.5:
                c_star_hit[ci, sidx, didx] = 1.0
                c_star_act_src[ci, sidx, didx] = float(da_s)
                c_star_act_dst[ci, sidx, didx] = float(da_d)
                # Signed causal combat delta (negative when filling an empty-star hurts combat!)
                score = d_adv + 0.12 * (math.copysign(math.log1p(abs(da_s)), da_s) + math.copysign(math.log1p(abs(da_d)), da_d))
                if abs(score) < 1e-4:
                    score = 0.05 * math.copysign(math.log1p(abs(d_ev)), d_ev)
                c_star_delta[ci, sidx, didx] = float(score)

        if ((s_off // 25) + 1) % 4 == 0 or s_off + 25 >= len(star_sources):
            dt = time.perf_counter() - t_s0
            print(f"[causal_probe] Stars {min(s_off+25, len(star_sources))}/{len(star_sources)} | {tot_star_fights:,} fights ({tot_star_fights/max(dt,1e-6):.0f} f/s) | hits={int(c_star_hit.sum()):,}", flush=True)

    # ────────────────── 3. CAUSAL GEM-HOST MATRIX (34 gems x socketable hosts) ──────────────────
    gem_specs = [sp for sp in cat.specs if sp.is_gem]
    host_specs = [sp for sp in cat.specs if sp.sockets > 0 and not sp.is_bag]
    c_gem_hit = np.zeros((n_items, n_items), dtype=np.float32)     # [host, gem]
    c_gem_delta = np.zeros((n_items, n_items), dtype=np.float32)

    gem_jobs = []
    gem_meta = []
    for hsp in host_specs:
        # Place host at (0,0), loose gem at (4,6) far away vs socketed in host
        hm = cat.item_occ_mask(hsp, 0, 0, 0)
        if hm < 0 or (hm & ~bag_mask):
            continue
        for gsp in gem_specs:
            p_sock = _make_player(base_bags, [{"id": hsp.key, "at": [0, 0], "r": 0, "gems": [gsp.key]}])
            p_loose = _make_player(base_bags, [
                {"id": hsp.key, "at": [0, 0], "r": 0, "gems": []},
                {"id": gsp.key, "at": [4, 6], "r": 0, "gems": []},
            ])
            gem_jobs.append((sim.pack_side(assemble_for_sim_v3(p_sock, cat.bag_keys), strict=True), opp_handle, opt_seed1))
            gem_jobs.append((sim.pack_side(assemble_for_sim_v3(p_loose, cat.bag_keys), strict=True), opp_handle, opt_seed1))
            gem_meta.append((hsp.idx, gsp.idx))

    t_g0 = time.perf_counter()
    gem_res = []
    for off in range(0, len(gem_jobs), 32768):
        gem_res.extend(sim.run_batch(gem_jobs[off : off + 32768], n_threads=n_threads, training=True))
    for k_i, (hidx, gidx) in enumerate(gem_meta):
        rs, rl = gem_res[2 * k_i], gem_res[2 * k_i + 1]
        _, _, adv_s, ev_s = _combat_signature(rs, n_base_bags, 0)
        _, _, adv_l, ev_l = _combat_signature(rl, n_base_bags, 0, 1)
        d_adv = adv_s - adv_l
        if abs(d_adv) > 1e-4 or abs(ev_s - ev_l) > 0.5:
            c_gem_hit[hidx, gidx] = 1.0
            c_gem_delta[hidx, gidx] = float(d_adv)
    print(f"[causal_probe] Gem matrix: {len(gem_jobs)} fights in {time.perf_counter()-t_g0:.2f}s | hits={int(c_gem_hit.sum())}", flush=True)

    # ────────────────── 4. EMPTY-STAR PREFERENCE PROBE (327 sources x 2) ──────────────────
    # Compare src alone with empty stars vs src with neutral 1x1 blocker occupying 1 star cell!
    # If filling the star HURTS combat (d_adv < 0 or d_acts < 0), the item rewards EMPTY stars!
    c_star_empty_pref = np.zeros((N_STAR_COLORS, n_items), dtype=np.float32)
    emp_jobs = []
    emp_meta = []
    for src_sp, ci in star_sources:
        if src_sp.is_bag:
            continue
        pos = _find_touching_and_separated_placements(cat, src_sp, neutral_1x1_blocker, ci, bag_mask)
        if pos is None:
            continue
        sp_p, tp_p, sp_sep = pos
        pt = _make_player(base_bags, [
            {"id": src_sp.key, "at": [sp_p[0], sp_p[1]], "r": sp_p[2], "gems": []},
            {"id": neutral_1x1_blocker.key, "at": [tp_p[0], tp_p[1]], "r": tp_p[2], "gems": []},
        ])
        ps = _make_player(base_bags, [
            {"id": src_sp.key, "at": [sp_p[0], sp_p[1]], "r": sp_p[2], "gems": []},
            {"id": neutral_1x1_blocker.key, "at": [sp_sep[0], sp_sep[1]], "r": sp_sep[2], "gems": []},
        ])
        emp_jobs.append((sim.pack_side(assemble_for_sim_v3(pt, cat.bag_keys), strict=True), opp_handle, opt_seed1))
        emp_jobs.append((sim.pack_side(assemble_for_sim_v3(ps, cat.bag_keys), strict=True), opp_handle, opt_seed1))
        emp_meta.append((ci, src_sp.idx))
    if emp_jobs:
        emp_res = sim.run_batch(emp_jobs, n_threads=n_threads, training=True)
        for k_i, (ci, sidx) in enumerate(emp_meta):
            rt, rs = emp_res[2 * k_i], emp_res[2 * k_i + 1]
            at_s, _, adv_t, ev_t = _combat_signature(rt, n_base_bags, 0, 1)
            as_s, _, adv_s, ev_s = _combat_signature(rs, n_base_bags, 0, 1)
            # Positive empty_pref means separated (EMPTY star) performed BETTER than occupied star!
            if (adv_s - adv_t) > 1e-4 or (as_s - at_s) > 0.5 or (ev_s - ev_t) > 1.0:
                c_star_empty_pref[ci, sidx] = float((adv_s - adv_t) + 0.1 * max(0.0, as_s - at_s))
    print(f"[causal_probe] Empty-star preference probe: {int((c_star_empty_pref > 0).sum())} items reward empty stars", flush=True)

    CAUSAL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CAUSAL_CACHE_PATH,
        c_bag_hit=c_bag_hit,
        c_bag_delta=c_bag_delta,
        c_star_hit=c_star_hit,
        c_star_delta=c_star_delta,
        c_star_act_src=c_star_act_src,
        c_star_act_dst=c_star_act_dst,
        c_star_empty_pref=c_star_empty_pref,
        c_gem_hit=c_gem_hit,
        c_gem_delta=c_gem_delta,
    )
    print(f"[causal_probe] DONE in {time.perf_counter()-t0:.1f}s -> saved {CAUSAL_CACHE_PATH}", flush=True)
    return {
        "c_bag_hit": c_bag_hit,
        "c_bag_delta": c_bag_delta,
        "c_star_hit": c_star_hit,
        "c_star_delta": c_star_delta,
        "c_star_act_src": c_star_act_src,
        "c_star_act_dst": c_star_act_dst,
        "c_star_empty_pref": c_star_empty_pref,
        "c_gem_hit": c_gem_hit,
        "c_gem_delta": c_gem_delta,
    }


def load_causal_physics(build_if_missing: bool = True, n_threads: int = 12) -> Dict[str, np.ndarray]:
    if CAUSAL_CACHE_PATH.exists():
        data = np.load(CAUSAL_CACHE_PATH)
        return {k: data[k] for k in data.files}
    if not build_if_missing:
        raise FileNotFoundError(CAUSAL_CACHE_PATH)
    return _run_causal_probe_full(n_threads=n_threads)


if __name__ == "__main__":
    import math
    res = _run_causal_probe_full(n_threads=10)
    cat = get_catalog_v3()
    print("\n=== Verification of Zero-Hardcoding Autonomous Causal Discoveries ===")
    for name in ["Divine Potion", "Cheese Goobert", "Vampiric Collar", "Amulet of Feasting", "Deck of Cards", "Battery", "Lightsaber"]:
        if name not in cat.key_to_idx:
            continue
        idx = cat.key_to_idx[name]
        for ci, sc in enumerate(STAR_COLORS):
            hits = np.nonzero(res["c_star_hit"][ci, idx] > 0.5)[0]
            if len(hits) > 0:
                top = hits[np.argsort(-res["c_star_delta"][ci, idx, hits])[:6]]
                bot = hits[np.argsort(res["c_star_delta"][ci, idx, hits])[:3]]
                print(f"  {name:20s} star_color={sc} (n_causal_hits={len(hits):3d}): top={[(cat.specs[j].key, round(float(res['c_star_delta'][ci, idx, j]), 2)) for j in top[:4]]}")
    for bname in ["Fanny Pack", "Potion Belt", "Stamina Sack", "Protective Purse", "Box of Prosperity"]:
        if bname not in cat.key_to_idx:
            continue
        bidx = cat.key_to_idx[bname]
        hits = np.nonzero(res["c_bag_hit"][bidx] > 0.5)[0]
        top = hits[np.argsort(-res["c_bag_delta"][bidx, hits])[:5]] if len(hits) else []
        print(f"  BAG {bname:18s} (n_causal_hits={len(hits):3d}): top={[(cat.specs[j].key, round(float(res['c_bag_delta'][bidx, j]), 2)) for j in top]}")
