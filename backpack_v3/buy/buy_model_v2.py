"""BuyTransformerV2: Long-Horizon Goal-Conditioned Entity Transformer + X-Ray Observation + Liquidate-Buy.

Zero-hardcoding generational upgrade over BuyTransformerV1:
1. Observation X-Ray:
   - Per-item leave-one-out marginal surrogate value ΔV_surr (computed via GPU node-ablation in <4ms/batch).
   - Storage idle age (`storage_age`), item tenure (`owned_age`), and liquidation priority rank.
   - Per-offer affordability-via-liquidation reachability (`gold_deficit`, `can_afford_with_storage`, `can_afford_with_liq`).
   - Official round-by-round ShopCatalog rarity odds (current & next round) + storage gold liquidity + free bag cells.
2. Atomic `LIQUIDATE_BUY[0..4]` macro actions (`N_ACTIONS_V2 = 121`):
   - Collapses 4-step "sell 3 deadweight items -> buy expensive core" into 1 atomic intent using a strictly
     zero-hardcoding liquidation priority (idle storage oldest-first -> lowest ΔV_surr/sell_price on-board non-bag).
3. Unsupervised Latent Build Intent `z` ("Read-the-Shop -> Lock Direction -> Pivot"):
   - Per-subclass unsupervised endgame prototypes (K_per_sub=6 x 5 subclasses = 30 prototypes) discovered purely
     from train-only Diamond+/Master+ R14-18 human boards (zero item-name/archetype hardcoding).
   - Two-stage forward: Perception trunk (2 layers) -> Intent predictor q(z|s_t) -> [INTENT_Z] token +
     FiLM(subclass, z) modulation across Planning trunk (4 layers) -> 121 pointer logits + Critic + Aux heads.
   - Fully differentiable end-to-end during PPO so RL can freely reshape q(z|s_t) and discover superior lines!
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backpack_v3.buy.buy_model import (
    ACT_BUY_START,
    ACT_CRAFT_START,
    ACT_END_SHOP,
    ACT_LOCK_START,
    ACT_REROLL,
    ACT_SELL_START,
    ACT_SHOPMOD_START,
    D_CRAFT_META,
    MAX_CRAFT,
    MAX_OFFERS,
    MAX_OWNED,
    SEQ_LEN,
    get_class_subclasses,
    get_recipe_index,
    recipe_offer_signals,
)
from backpack_v3.buy.fast_shop import _patch_v2_shop_scripts_for_windows, get_shop_modifier_keys
from backpack_v3.catalog import D_ITEM_FEAT, UniversalCatalogV3, get_catalog_v3

ACT_LIQ_BUY_START = 116  # 116..120 (5 slots: liquidate deadweight -> buy slot s)
N_ACTIONS_V2 = 121

D_GLOBAL_V2 = 68         # 56 base + 5 cur_odds + 5 next_odds + storage_sell_val + free_bag_cells
D_OFFER_META_V2 = 20     # 16 base + gold_deficit + afford_sto + afford_liq + offer_rarity_odds
D_OWNED_META_V2 = 19     # 14 base + delta_v + has_delta_v + storage_age + owned_age + liq_rank

N_PROTOS_PER_SUB = 6     # 6 unsupervised endgame prototypes per subclass -> 30 total for 5 subclasses
MAX_LIQ_ITEMS = 4        # cap atomic liquidation at 4 items per macro-buy


def compute_liquidation_candidates(
    owned_raw: Sequence[Tuple[dict, bool]],
    *,
    delta_v_map: Optional[Dict[str, float]],
    storage_age_map: Optional[Dict[str, int]],
    active_fusion_uids: set,
    subclass_item_keys: set,
    sell_prices: Dict[str, int],
    cat: UniversalCatalogV3,
    exclude_uids: Optional[set] = None,
) -> List[Tuple[str, int, bool, float]]:
    """Return sorted list of liquidatable items: [(uid, sell_price, on_board, priority_key), ...] ascending.

    Strictly zero-hardcoding:
    - Excludes bags, subclass items (0-gold/core class lock), items locked in active_fusions, and items just bought this round.
    - Order: (1) storage items longest-idle first, (2) on-board items lowest (ΔV_surr / max(sell_price,1)) first.
    """
    dv_m = delta_v_map or {}
    sa_m = storage_age_map or {}
    ex_u = exclude_uids or set()
    cands: List[Tuple[Tuple[int, float, int, int], str, int, bool]] = []
    for idx, (e, on_b) in enumerate(owned_raw):
        k = e["id"]
        uid = str(e.get("_shop_uid") or "")
        if not uid or k not in cat.key_to_idx or uid in ex_u:
            continue
        sp = cat.spec_of(k)
        if sp.is_bag or k in subclass_item_keys or uid in active_fusion_uids:
            continue
        sell_p = int(sell_prices.get(k, max(0, int(round(sp.price * 0.5)))))
        if sell_p <= 0:
            continue
        if not on_b:
            age = int(sa_m.get(uid, 0))
            sort_k = (0, -float(age), int(sp.price), idx)
        else:
            dv = float(dv_m.get(uid, 0.015))
            sort_k = (1, dv / float(max(sell_p, 1)), int(sp.price), idx)
        cands.append((sort_k, uid, sell_p, on_b))
    cands.sort(key=lambda x: x[0])
    return [(uid, sell_p, on_b, float(rank) / float(max(len(cands) - 1, 1))) for rank, (_, uid, sell_p, on_b) in enumerate(cands)]


def plan_liquidation_for_deficit(
    liq_cands: Sequence[Tuple[str, int, bool, float]],
    deficit: int,
    *,
    max_items: int = MAX_LIQ_ITEMS,
) -> Optional[List[str]]:
    """Greedily pick up to `max_items` lowest-priority items whose sell prices cover `deficit`."""
    if deficit <= 0:
        return []
    acc = 0
    chosen: List[str] = []
    for uid, sell_p, _on_b, _rank in liq_cands:
        chosen.append(uid)
        acc += sell_p
        if acc >= deficit:
            return chosen
        if len(chosen) >= max_items:
            break
    return None


class ShopEncoderV2:
    """Zero-hardcoding long-horizon ShopEncoderV2 with X-Ray ΔV_surr, odds, age, and LIQUIDATE_BUY."""

    def __init__(self, character: str = "Reaper", cat: Optional[UniversalCatalogV3] = None):
        self.character = character
        self.cat = cat or get_catalog_v3()
        self.pad_item_idx = self.cat.n_items
        self.subclasses = get_class_subclasses(character)
        self.sub_to_idx = {s: i for i, s in enumerate(self.subclasses)}
        self.shop_mod_keys = get_shop_modifier_keys()
        _, base_prices = get_recipe_index()
        self.sell_prices = base_prices.copy()

        _patch_v2_shop_scripts_for_windows()
        from backpack_v2.shop_catalog import shop_catalog
        sc = shop_catalog()
        # Descriptor prices can be overridden by original item scripts.
        from backpack_v2.shop_runtime import ScriptItem, compiled_scripts
        from backpack_v3.buy.fast_shop import FastShopEnv
        registry, _, _ = compiled_scripts()
        price_env = None
        for key, info in sc.items.items():
            script = info.script.replace("res://gd_core_items/", "res://Items/")
            cls = registry.classes.get(script, ScriptItem)
            if getattr(cls, "getSellPrice", None) is ScriptItem.getSellPrice:
                continue
            if price_env is None:
                price_env = FastShopEnv(character)
            with price_env._rt.active():
                item = price_env._rt.item(price_env._entry(key))
                self.sell_prices[key] = int(item.getSellPrice())
        self.subclass_item_keys = {
            k for k, row in sc.raw.items() if str(row.get("shop", "")).startswith(character + ">")
        }
        self.skill_item_keys = {k for k, info in sc.items.items() if "skill" in info.types}
        self.rarity_odds: List[List[float]] = [
            [float(x) / 100.0 if float(x) > 1.0 else float(x) for x in row[:5]]
            for row in sc.odds
        ]
        # Normalize each round's rarity odds row to sum to 1.0
        for r_i, row in enumerate(self.rarity_odds):
            s = sum(row)
            if s > 1e-6:
                self.rarity_odds[r_i] = [v / s for v in row]

        # Precompute item_feat_table: [n_items + 1, D_ITEM_FEAT]
        ft = np.zeros((self.cat.n_items + 1, D_ITEM_FEAT), dtype=np.float32)
        for sp in self.cat.specs:
            ft[sp.idx] = sp.feat
        self.feat_table = ft

    def _odds_for_round(self, rnd: int) -> List[float]:
        idx = min(max(int(rnd) - 1, 0), len(self.rarity_odds) - 1)
        return self.rarity_odds[idx]

    def encode(
        self,
        *,
        round_num: int,
        hearts: int,
        wins: int,
        gold: int,
        reroll_cost: int,
        rerolls: int,
        survival: bool,
        special_shop: Optional[str],
        subclass: str,
        offers: Sequence[Optional[dict]],
        board_items: Sequence[dict],
        storage_items: Sequence[dict],
        craftables: Sequence[dict],
        active_fusions: Sequence[dict],
        actions_this_round: int = 0,
        last_won: float = 0.5,
        board_wr_est: float = 0.5,
        locked_toggled_slots: Optional[set] = None,
        shop_mod_toggled_uids: Optional[set] = None,
        craft_toggled_count: int = 0,
        delta_v_map: Optional[Dict[str, float]] = None,
        storage_age_map: Optional[Dict[str, int]] = None,
        owned_age_map: Optional[Dict[str, int]] = None,
        bought_this_round_uids: Optional[set] = None,
        liq_buys_this_round: int = 0,
        trade_want: Optional[str] = None,
    ) -> Tuple[Dict[str, np.ndarray], List[dict], List[dict], List[Optional[List[str]]]]:
        """Encode full shop decision state into BuyTransformerV2 tensors + deterministic liquidation plans."""
        cat = self.cat
        locked_toggled_slots = locked_toggled_slots or set()
        shop_mod_toggled_uids = shop_mod_toggled_uids or set()
        dv_m = delta_v_map or {}
        sa_m = storage_age_map or {}
        oa_m = owned_age_map or {}

        # Assemble owned list: board items first, then storage items (capped at MAX_OWNED)
        owned_raw: List[Tuple[dict, bool]] = []
        board_uid_set = set()
        owned_counts: Counter = Counter()
        n_bags = 0
        bag_cells = 0
        item_cells = 0
        n_shop_mods_active = 0
        storage_sell_total = 0

        for e in board_items:
            k = e["id"]
            if k not in cat.key_to_idx:
                continue
            sp = cat.spec_of(k)
            owned_counts[k] += 1
            if sp.is_bag:
                n_bags += 1
                bag_cells += sp.n_cells
            else:
                item_cells += sp.n_cells
            if k in self.shop_mod_keys:
                n_shop_mods_active += 1
            uid = e.get("_shop_uid", "")
            if uid:
                board_uid_set.add(uid)
            owned_raw.append((e, True))

        for e in storage_items:
            k = e["id"]
            if k not in cat.key_to_idx:
                continue
            sp = cat.spec_of(k)
            owned_counts[k] += 1
            if sp.is_bag:
                n_bags += 1
            else:
                if k != trade_want:
                    storage_sell_total += int(self.sell_prices.get(k, max(0, int(round(sp.price * 0.5)))))
            owned_raw.append((e, False))

        owned_raw = owned_raw[:MAX_OWNED]
        owned_list = [e for e, _ in owned_raw]

        active_fusion_uids = set()
        for g in active_fusions:
            active_fusion_uids.add(g["center_uid"])
            for u in g.get("ingredient_uids", ()):
                active_fusion_uids.add(u)

        craft_list = list(craftables)[:MAX_CRAFT]
        craftable_uids = set()
        for g in craft_list:
            craftable_uids.add(g["center_uid"])
            for u in g.get("ingredient_uids", ()):
                craftable_uids.add(u)

        # Compute zero-hardcoding liquidation priority across owned items (exclude items just bought this round!)
        liq_cands = compute_liquidation_candidates(
            owned_raw,
            delta_v_map=dv_m,
            storage_age_map=sa_m,
            active_fusion_uids=active_fusion_uids,
            subclass_item_keys=self.subclass_item_keys,
            sell_prices=self.sell_prices,
            cat=cat,
            # The active merchant takes this item in exchange for another item, not gold.
            exclude_uids=(bought_this_round_uids or set()) | {
                e["_shop_uid"] for e, _ in owned_raw if e["id"] == trade_want
            },
        )
        liq_rank_by_uid: Dict[str, float] = {uid: rk for uid, _sp, _ob, rk in liq_cands}

        # ── 1. Global vector [D_GLOBAL_V2 = 68] ──
        gx = np.zeros(D_GLOBAL_V2, dtype=np.float32)
        r_idx = min(max(int(round_num), 1), 18) - 1
        gx[r_idx] = 1.0                                             # 0..17
        gx[18] = float(round_num) / 18.0
        gx[19] = float(hearts) / 5.0
        h_idx = min(max(int(hearts), 0), 5)
        gx[20 + h_idx] = 1.0                                        # 20..25
        gx[26] = float(wins) / 18.0
        gx[27] = 1.0 if survival else 0.0
        gx[28] = float(min(gold, 40)) / 20.0
        gx[29] = np.log1p(max(gold, 0)) / 4.0
        gx[30] = 1.0 if gold == 0 else 0.0
        gx[31] = 1.0 if gold >= reroll_cost else 0.0
        gx[32] = float(reroll_cost) / 3.0
        rc_idx = 0 if reroll_cost <= 1 else (1 if reroll_cost == 2 else 2)
        gx[33 + rc_idx] = 1.0                                       # 33..35
        gx[36] = float(min(rerolls, 10)) / 10.0
        gx[37] = 1.0 if special_shop is None else 0.0
        gx[38] = 1.0 if special_shop == "subclass" else 0.0
        gx[39] = 1.0 if special_shop == "skill" else 0.0
        sub_idx_int = -1
        if subclass and subclass in self.sub_to_idx:
            si = self.sub_to_idx[subclass]
            if si < 5:
                gx[40 + si] = 1.0                                   # 40..44
                sub_idx_int = si
        gx[45] = float(n_bags) / 10.0
        gx[46] = float(bag_cells) / 63.0
        gx[47] = float(item_cells) / 63.0
        gx[48] = float(item_cells) / float(max(bag_cells, 1))
        gx[49] = float(len(owned_list)) / float(MAX_OWNED)
        gx[50] = float(len(storage_items)) / 15.0
        gx[51] = float(len(active_fusions)) / 4.0
        gx[52] = float(len(craft_list)) / float(MAX_CRAFT)
        gx[53] = float(n_shop_mods_active) / 4.0
        gx[54] = float(last_won)
        gx[55] = float(board_wr_est)

        # New V2 global horizon features (56..67)
        cur_odds = self._odds_for_round(round_num)
        nxt_odds = self._odds_for_round(min(round_num + 1, 18))
        gx[56:61] = cur_odds
        gx[61:66] = nxt_odds
        gx[66] = float(min(storage_sell_total, 40)) / 20.0
        gx[67] = float(max(0, bag_cells - item_cells)) / 20.0

        # ── 2. Offer tokens [5] ──
        offer_ids = np.full(MAX_OFFERS, self.pad_item_idx, dtype=np.int64)
        offer_meta = np.zeros((MAX_OFFERS, D_OFFER_META_V2), dtype=np.float32)
        pad_mask = np.ones(SEQ_LEN, dtype=np.bool_)
        pad_mask[0] = False

        action_mask = np.zeros(N_ACTIONS_V2, dtype=np.bool_)
        liq_plans: List[Optional[List[str]]] = [None] * MAX_OFFERS
        any_affordable_special = False

        for s in range(MAX_OFFERS):
            o = offers[s] if s < len(offers) else None
            if o is None:
                continue
            oid = o["id"]
            if oid not in cat.key_to_idx:
                continue
            sp = cat.spec_of(oid)
            price = int(o["price"])
            affordable = gold >= price
            if special_shop is not None and affordable:
                any_affordable_special = True
            offer_ids[s] = sp.idx
            pad_mask[1 + s] = False
            comp_now, part_m, max_rar = recipe_offer_signals(oid, owned_counts)

            deficit = max(0, price - gold)
            can_sto = (not affordable) and (gold + storage_sell_total >= price)
            l_plan = (
                plan_liquidation_for_deficit(liq_cands, deficit, max_items=MAX_LIQ_ITEMS)
                if (special_shop is None and not affordable and deficit > 0)
                else None
            )
            liq_plans[s] = l_plan
            rar_clamped = min(max(int(sp.rarity), 0), 4)

            offer_meta[s, 0] = 1.0
            offer_meta[s, 1] = float(price) / 20.0
            offer_meta[s, 2] = float(price) / float(max(gold, 1))
            offer_meta[s, 3] = 1.0 if affordable else 0.0
            offer_meta[s, 4] = 1.0 if o.get("sale") else 0.0
            offer_meta[s, 5] = 1.0 if o.get("locked") else 0.0
            offer_meta[s, 6] = 1.0 if sp.is_bag else 0.0
            offer_meta[s, 7] = 1.0 if oid in self.subclass_item_keys else 0.0
            offer_meta[s, 8] = 1.0 if oid in self.skill_item_keys else 0.0
            offer_meta[s, 9] = 1.0 if oid in self.shop_mod_keys else 0.0
            offer_meta[s, 10] = float(min(owned_counts.get(oid, 0), 4)) / 4.0
            offer_meta[s, 11] = comp_now
            offer_meta[s, 12] = part_m
            offer_meta[s, 13] = max_rar
            offer_meta[s, 14] = float(sp.n_cells) / 9.0
            offer_meta[s, 15] = float(sp.rarity) / 5.0
            # New V2 offer reachability & rarity-odds features (16..19)
            offer_meta[s, 16] = float(min(deficit, 20)) / 15.0
            offer_meta[s, 17] = 1.0 if can_sto else 0.0
            offer_meta[s, 18] = 1.0 if (l_plan is not None) else 0.0
            offer_meta[s, 19] = float(cur_odds[rar_clamped])

            if affordable:
                action_mask[ACT_BUY_START + s] = True
            elif l_plan is not None and actions_this_round < 26 and liq_buys_this_round < 2:
                action_mask[ACT_LIQ_BUY_START + s] = True
            if special_shop is None and s not in locked_toggled_slots:
                action_mask[ACT_LOCK_START + s] = True

        # ── 3. Owned item & bag tokens [48] ──
        owned_ids = np.full(MAX_OWNED, self.pad_item_idx, dtype=np.int64)
        owned_meta = np.zeros((MAX_OWNED, D_OWNED_META_V2), dtype=np.float32)
        btr_uids = bought_this_round_uids or set()
        for i, (e, on_b) in enumerate(owned_raw):
            k = e["id"]
            sp = cat.spec_of(k)
            uid = str(e.get("_shop_uid") or "")
            just_bought = (uid in btr_uids)
            # Items bought during the current shop await placement at END_SHOP; only prior-round storage items are truly stuck!
            eff_on_b = on_b or just_bought
            sell_p = self.sell_prices.get(k, max(0, int(round(sp.price * 0.5))))
            is_mod = k in self.shop_mod_keys
            owned_ids[i] = sp.idx
            pad_mask[1 + MAX_OFFERS + i] = False

            has_dv = (uid in dv_m) and on_b and (not sp.is_bag)
            dv_val = float(np.clip(dv_m[uid] * 1.5, -3.0, 3.0)) if has_dv else 0.0
            s_age = float(min(int(sa_m.get(uid, 0)), 8)) / 6.0 if (not eff_on_b) else 0.0
            o_age = float(min(int(oa_m.get(uid, 0)), 18)) / 12.0
            liq_rk = float(1.0 - liq_rank_by_uid[uid]) if uid in liq_rank_by_uid else 0.0  # 1.0 = first to liquidate

            owned_meta[i, 0] = 1.0
            owned_meta[i, 1] = 1.0 if sp.is_bag else 0.0
            owned_meta[i, 2] = 1.0 if eff_on_b else 0.0
            owned_meta[i, 3] = 0.0 if eff_on_b else 1.0
            owned_meta[i, 4] = float(sell_p) / 15.0
            owned_meta[i, 5] = 1.0 if is_mod else 0.0
            owned_meta[i, 6] = 1.0 if uid in active_fusion_uids else 0.0
            owned_meta[i, 7] = 1.0 if uid in craftable_uids else 0.0
            owned_meta[i, 8] = float(len(e.get("gems") or ())) / 3.0
            owned_meta[i, 9] = float(sp.n_cells) / 9.0
            owned_meta[i, 10] = 1.0 if k in self.subclass_item_keys else 0.0
            owned_meta[i, 11] = 1.0 if k in self.skill_item_keys else 0.0
            owned_meta[i, 12] = float(sp.rarity) / 5.0
            owned_meta[i, 13] = float(sp.price) / 20.0
            # New V2 X-ray marginal contribution & aging features (14..18)
            owned_meta[i, 14] = dv_val
            owned_meta[i, 15] = 1.0 if has_dv else 0.0
            owned_meta[i, 16] = s_age
            owned_meta[i, 17] = o_age
            owned_meta[i, 18] = liq_rk

            if not any_affordable_special:
                if (not just_bought) and ((not sp.is_bag) or (n_bags >= 2)):
                    if k not in self.subclass_item_keys:
                        action_mask[ACT_SELL_START + i] = True
                if is_mod and uid and uid not in shop_mod_toggled_uids:
                    action_mask[ACT_SHOPMOD_START + i] = True

        # ── 4. Craftable Recipe tokens [8] ──
        craft_fused_ids = np.full(MAX_CRAFT, self.pad_item_idx, dtype=np.int64)
        craft_center_ids = np.full(MAX_CRAFT, self.pad_item_idx, dtype=np.int64)
        craft_meta = np.zeros((MAX_CRAFT, D_CRAFT_META), dtype=np.float32)
        for r, grp in enumerate(craft_list):
            fid = grp["fused_id"]
            cid = grp["center_id"]
            if fid not in cat.key_to_idx or cid not in cat.key_to_idx:
                continue
            fsp = cat.spec_of(fid)
            csp = cat.spec_of(cid)
            ing_cells = csp.n_cells + sum(
                cat.spec_of(ik).n_cells for ik in grp["ingredient_ids"] if ik in cat.key_to_idx
            )
            all_uids = [grp["center_uid"]] + list(grp["ingredient_uids"])
            all_on_b = all(u in board_uid_set for u in all_uids)
            craft_fused_ids[r] = fsp.idx
            craft_center_ids[r] = csp.idx
            pad_mask[1 + MAX_OFFERS + MAX_OWNED + r] = False
            craft_meta[r, 0] = 1.0
            craft_meta[r, 1] = 1.0 if grp.get("active") else 0.0
            craft_meta[r, 2] = float(len(grp["ingredient_uids"])) / 3.0
            craft_meta[r, 3] = float(fsp.rarity) / 5.0
            craft_meta[r, 4] = float(fsp.price) / 20.0
            craft_meta[r, 5] = float(fsp.n_cells - ing_cells) / 6.0
            craft_meta[r, 6] = 1.0 if all_on_b else 0.0
            craft_meta[r, 7] = 1.0 if fsp.is_bag else 0.0
            craft_meta[r, 8] = 1.0 if grp["center_uid"] in board_uid_set else 0.0
            craft_meta[r, 9] = float(min(fsp.dps, 20.0)) / 20.0

            if not any_affordable_special and craft_toggled_count < 4 and not grp.get("active"):
                action_mask[ACT_CRAFT_START + r] = True

        # ── 5. Global actions ──
        if not any_affordable_special:
            if special_shop is None and gold >= reroll_cost and actions_this_round < 26:
                action_mask[ACT_REROLL] = True
            action_mask[ACT_END_SHOP] = True
        else:
            if not action_mask.any():
                action_mask[ACT_END_SHOP] = True

        if actions_this_round >= 28 and not any_affordable_special:
            action_mask[:] = False
            action_mask[ACT_END_SHOP] = True

        tensors = {
            "global_x": gx,
            "offer_ids": offer_ids,
            "offer_meta": offer_meta,
            "owned_ids": owned_ids,
            "owned_meta": owned_meta,
            "craft_fused_ids": craft_fused_ids,
            "craft_center_ids": craft_center_ids,
            "craft_meta": craft_meta,
            "pad_mask": pad_mask,
            "action_mask": action_mask,
            "subclass_idx": np.int64(sub_idx_int),  # -1 before R8, 0..4 after R8
        }
        return tensors, owned_list, craft_list, liq_plans


class _FiLMTransformerBlock(nn.Module):
    """Pre-LN Transformer block with FiLM(subclass, latent_intent_z) modulation."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.film = nn.Linear(d_model, 2 * d_model)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        x = x * (1.0 + 0.15 * gamma.unsqueeze(1)) + 0.15 * beta.unsqueeze(1)
        return self.layer(x, src_key_padding_mask=pad_mask)


class BuyTransformerV2(nn.Module):
    """Two-stage Perception -> Latent Intent q(z|s_t) -> FiLM Planning Entity Transformer (121 actions)."""

    def __init__(
        self,
        num_items: int,
        item_feat_table: np.ndarray,
        proto_embs: np.ndarray,
        proto_sub_ids: np.ndarray,
        *,
        d_model: int = 256,
        n_heads: int = 8,
        n_perc_layers: int = 2,
        n_plan_layers: int = 4,
        d_ff: int = 1024,
        d_id_emb: int = 64,
        n_subclasses: int = 5,
    ):
        super().__init__()
        self.num_items = int(num_items)
        self.d_model = int(d_model)
        self.n_protos = int(proto_embs.shape[0])
        self.d_proto = int(proto_embs.shape[1])
        self.n_subclasses = int(n_subclasses)

        self.register_buffer("item_feat_table", torch.from_numpy(item_feat_table.astype(np.float32)))
        self.register_buffer("proto_embs", torch.from_numpy(proto_embs.astype(np.float32)))
        # sub_proto_mask[s, k] = True iff prototype k belongs to subclass s
        sub_mask = np.zeros((n_subclasses, self.n_protos), dtype=np.bool_)
        for k, sid in enumerate(proto_sub_ids):
            if 0 <= int(sid) < n_subclasses:
                sub_mask[int(sid), k] = True
        self.register_buffer("sub_proto_mask", torch.from_numpy(sub_mask))

        self.item_emb = nn.Embedding(num_items + 1, d_id_emb, padding_idx=num_items)
        self.type_emb = nn.Embedding(5, d_model)  # 0=global, 1=offer, 2=owned, 3=craft, 4=intent_z
        self.subclass_emb = nn.Embedding(n_subclasses + 1, d_model)  # index n_subclasses = pre-R8 ("None")

        self.proj_global = nn.Sequential(
            nn.Linear(D_GLOBAL_V2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.proj_offer = nn.Sequential(
            nn.Linear(d_id_emb + D_ITEM_FEAT + D_OFFER_META_V2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.proj_owned = nn.Sequential(
            nn.Linear(d_id_emb + D_ITEM_FEAT + D_OWNED_META_V2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.proj_craft = nn.Sequential(
            nn.Linear(2 * d_id_emb + D_ITEM_FEAT + D_CRAFT_META, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Stage 1: Perception trunk (2 layers)
        perc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.perc_encoder = nn.TransformerEncoder(perc_layer, num_layers=n_perc_layers, enable_nested_tensor=False)
        self.perc_norm = nn.LayerNorm(d_model)

        # Intent predictor q(z | s_t) & prototype projector
        self.intent_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.n_protos),
        )
        self.proto_proj = nn.Sequential(
            nn.Linear(self.d_proto, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.cond_fuse = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Stage 2: FiLM-conditioned Planning trunk (4 layers over 63 tokens: 62 + [INTENT_Z])
        self.plan_layers = nn.ModuleList([
            _FiLMTransformerBlock(d_model, n_heads, d_ff) for _ in range(n_plan_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

        # Pointer policy heads (121 actions)
        self.head_buy = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.head_lock = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.head_global = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 2))
        self.head_sell = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.head_craft = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.head_shop_mod = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.head_liq_buy = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))

        # Critic + Auxiliary heads (Global + Owned mean + Intent token)
        self.value_head = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.aux_round_wr_head = nn.Sequential(
            nn.Linear(3 * d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.aux_final_wins_head = nn.Sequential(
            nn.Linear(3 * d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        forced_z_idx: Optional[torch.Tensor] = None,
        forced_z_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (logits[B,121], value[B], aux_wr_logit[B], aux_wins[B], intent_logits[B,K_z])."""
        B = batch["global_x"].shape[0]
        device = batch["global_x"].device

        t_glob = self.proj_global(batch["global_x"]).unsqueeze(1)
        off_ids = batch["offer_ids"]
        t_off = self.proj_offer(torch.cat([self.item_emb(off_ids), self.item_feat_table[off_ids], batch["offer_meta"]], dim=-1))
        own_ids = batch["owned_ids"]
        t_own = self.proj_owned(torch.cat([self.item_emb(own_ids), self.item_feat_table[own_ids], batch["owned_meta"]], dim=-1))
        cf_ids = batch["craft_fused_ids"]
        cc_ids = batch["craft_center_ids"]
        t_crf = self.proj_craft(torch.cat([self.item_emb(cf_ids), self.item_emb(cc_ids), self.item_feat_table[cf_ids], batch["craft_meta"]], dim=-1))

        x = torch.cat([t_glob, t_off, t_own, t_crf], dim=1)  # [B, 62, D]
        type_ids = torch.cat([
            torch.zeros(1, dtype=torch.long, device=device),
            torch.ones(MAX_OFFERS, dtype=torch.long, device=device),
            torch.full((MAX_OWNED,), 2, dtype=torch.long, device=device),
            torch.full((MAX_CRAFT,), 3, dtype=torch.long, device=device),
        ])
        x = x + self.type_emb(type_ids).unsqueeze(0)

        pad62 = batch["pad_mask"]
        hp = self.perc_norm(self.perc_encoder(x, src_key_padding_mask=pad62))

        own_valid = (~pad62[:, 1 + MAX_OFFERS : 1 + MAX_OFFERS + MAX_OWNED]).unsqueeze(-1).float()
        hp_own_mean = (hp[:, 1 + MAX_OFFERS : 1 + MAX_OFFERS + MAX_OWNED] * own_valid.to(hp.dtype)).sum(dim=1) / own_valid.sum(dim=1).clamp(min=1.0).to(hp.dtype)
        intent_logits = self.intent_head(torch.cat([hp[:, 0], hp_own_mean], dim=-1))  # [B, K_z]

        # Mask intent_logits to chosen subclass's prototypes after R8
        sub_idx = batch["subclass_idx"].long()  # -1 or 0..4
        has_sub = (sub_idx >= 0) & (sub_idx < self.n_subclasses)
        safe_sub = sub_idx.clamp(min=0, max=self.n_subclasses - 1)
        valid_proto = torch.where(
            has_sub.unsqueeze(1),
            self.sub_proto_mask[safe_sub],
            torch.ones((B, self.n_protos), dtype=torch.bool, device=device),
        )
        masked_intent_logits = intent_logits.float().masked_fill(~valid_proto, -1e4)
        q_probs = F.softmax(masked_intent_logits, dim=-1).to(self.proto_embs.dtype)  # [B, K_z]

        z_soft = torch.matmul(q_probs, self.proto_embs)  # [B, D_proto]
        if forced_z_idx is not None:
            z_hard = self.proto_embs[forced_z_idx.long().clamp(0, self.n_protos - 1)]
            if forced_z_mask is not None:
                m = forced_z_mask.to(z_soft.dtype).unsqueeze(-1)
                z_vec = m * z_hard + (1.0 - m) * z_soft
            else:
                z_vec = z_hard
        else:
            z_vec = z_soft

        z_tok = self.proto_proj(z_vec.to(hp.dtype))  # [B, D]
        sub_emb_idx = torch.where(has_sub, safe_sub, torch.full_like(safe_sub, self.n_subclasses))
        cond = self.cond_fuse(torch.cat([self.subclass_emb(sub_emb_idx), z_tok], dim=-1))  # [B, D]

        z_token_seq = (z_tok + self.type_emb(torch.full((1,), 4, dtype=torch.long, device=device))).unsqueeze(1)  # [B, 1, D]
        x63 = torch.cat([hp, z_token_seq], dim=1)  # [B, 63, D]
        pad63 = torch.cat([pad62, torch.zeros((B, 1), dtype=torch.bool, device=device)], dim=1)

        h = x63
        for layer in self.plan_layers:
            h = layer(h, cond, pad63)
        h = self.final_norm(h)

        h_glob = h[:, 0]
        h_off = h[:, 1 : 1 + MAX_OFFERS]
        h_own = h[:, 1 + MAX_OFFERS : 1 + MAX_OFFERS + MAX_OWNED]
        h_crf = h[:, 1 + MAX_OFFERS + MAX_OWNED : 1 + MAX_OFFERS + MAX_OWNED + MAX_CRAFT]
        h_z = h[:, -1]

        l_buy = self.head_buy(h_off).squeeze(-1)
        l_lock = self.head_lock(h_off).squeeze(-1)
        l_glob = self.head_global(h_glob)
        l_sell = self.head_sell(h_own).squeeze(-1)
        l_craft = self.head_craft(h_crf).squeeze(-1)
        l_smod = self.head_shop_mod(h_own).squeeze(-1)
        l_liq = self.head_liq_buy(h_off).squeeze(-1)

        logits = torch.cat([l_buy, l_lock, l_glob, l_sell, l_craft, l_smod, l_liq], dim=-1)  # [B, 121]
        logits = logits.masked_fill(~batch["action_mask"], -1e9)

        h_own_mean = (h_own * own_valid.to(h.dtype)).sum(dim=1) / own_valid.sum(dim=1).clamp(min=1.0).to(h.dtype)
        h_val = torch.cat([h_glob, h_own_mean, h_z], dim=-1)

        value = self.value_head(h_val).squeeze(-1)
        aux_wr_logit = self.aux_round_wr_head(h_val).squeeze(-1)
        aux_wins = self.aux_final_wins_head(h_val).squeeze(-1)
        return logits, value, aux_wr_logit, aux_wins, masked_intent_logits


def board_to_intent_feature(item_ids: Sequence[str], cat: UniversalCatalogV3, feat_table: np.ndarray) -> np.ndarray:
    """Zero-hardcoding continuous endgame board signature: weighted item-physics mean + rarity/price/tag summary.

    Produces a normalized (D_ITEM_FEAT + 16,)-dim feature vector purely from runtime catalog physics.
    """
    phys_sum = np.zeros(D_ITEM_FEAT, dtype=np.float32)
    extra = np.zeros(16, dtype=np.float32)
    w_tot = 0.0
    n_nonbag = 0
    for k in item_ids:
        if k not in cat.key_to_idx:
            continue
        sp = cat.spec_of(k)
        if sp.is_bag:
            extra[0] += 1.0 / 10.0
            extra[1] += float(sp.n_cells) / 63.0
            continue
        n_nonbag += 1
        # Weight higher-rarity / higher-price items more strongly in endgame signature
        w = 0.5 + 0.35 * float(sp.rarity) + 0.05 * float(sp.price)
        phys_sum += w * feat_table[sp.idx]
        w_tot += w
        r_cl = min(max(int(sp.rarity), 0), 5)
        extra[2 + r_cl] += 1.0  # 2..7: rarity counts
        extra[8] += float(sp.dps) / 50.0
        extra[9] += float(sp.block) / 50.0
        extra[10] += float(sp.stamina_cost) / 10.0
        extra[11] += float(sp.price) / 100.0
        extra[12] += 1.0 if sp.is_gem else 0.0
        extra[13] += float(sp.sockets) / 8.0
    if w_tot > 1e-6:
        phys_sum /= w_tot
    if n_nonbag > 0:
        extra[2:8] /= float(n_nonbag)
    extra[14] = float(n_nonbag) / 25.0
    vec = np.concatenate([phys_sum, extra], axis=0)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec.astype(np.float32)


def fit_subclass_prototypes(
    boards_by_sub: Dict[int, List[np.ndarray]],
    n_subclasses: int = 5,
    k_per_sub: int = N_PROTOS_PER_SUB,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-numpy spherical K-Means per subclass to discover unsupervised endgame prototypes (zero hardcoding)."""
    rng = np.random.default_rng(seed)
    all_vecs = [v for vs in boards_by_sub.values() for v in vs]
    assert all_vecs, "No endgame boards provided for prototype clustering"
    d = all_vecs[0].shape[0]
    global_mean = np.mean(np.stack(all_vecs, axis=0), axis=0).astype(np.float32)
    gm_n = float(np.linalg.norm(global_mean))
    if gm_n > 1e-6:
        global_mean /= gm_n

    protos: List[np.ndarray] = []
    sub_ids: List[int] = []

    for sid in range(n_subclasses):
        vecs = boards_by_sub.get(sid, [])
        if len(vecs) < k_per_sub:
            # Fallback if a subclass has few R14+ samples
            for j in range(k_per_sub):
                base = vecs[j % len(vecs)].copy() if vecs else global_mean.copy()
                protos.append(base)
                sub_ids.append(sid)
            continue

        X = np.stack(vecs, axis=0).astype(np.float32)  # [N, D], L2-normalized
        # K-Means++ initialization with cosine distance
        n = X.shape[0]
        centers = np.zeros((k_per_sub, d), dtype=np.float32)
        centers[0] = X[int(rng.integers(0, n))]
        for c_i in range(1, k_per_sub):
            sims = X @ centers[:c_i].T  # [N, c_i]
            dists = np.maximum(0.0, 1.0 - sims.max(axis=1))
            s_d = float(dists.sum())
            if s_d <= 1e-8:
                centers[c_i] = X[int(rng.integers(0, n))]
            else:
                probs = dists / s_d
                centers[c_i] = X[int(rng.choice(n, p=probs))]

        for _ in range(30):
            sims = X @ centers.T  # [N, K]
            assign = sims.argmax(axis=1)
            new_c = np.zeros_like(centers)
            for c_i in range(k_per_sub):
                m = (assign == c_i)
                if m.any():
                    v = X[m].mean(axis=0)
                    vn = float(np.linalg.norm(v))
                    new_c[c_i] = v / max(vn, 1e-6)
                else:
                    new_c[c_i] = X[int(rng.integers(0, n))]
            if float(np.max(np.abs(new_c - centers))) < 1e-5:
                centers = new_c
                break
            centers = new_c

        for c_i in range(k_per_sub):
            protos.append(centers[c_i])
            sub_ids.append(sid)

    return np.stack(protos, axis=0).astype(np.float32), np.asarray(sub_ids, dtype=np.int64)
