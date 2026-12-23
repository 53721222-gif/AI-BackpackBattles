"""BuyTransformerV1: Zero-Hardcoding Entity Transformer + Pointer Head for Backpack Battles Shop AI.

Inspired by Nanjing University's TavernAgent (arXiv:2610.33845v1), tailored for Backpack Battles 1.1.10:
- Req 1: Observes round, hearts/retries, owned items & bags, gold, reroll cost, shop offers & prices/sales/locks.
- Req 2: Pointer head over dynamically enumerated craftable recipes (TOGGLE_CRAFT -> active_fusions).
- Req 3: Pointer head over auto-detected shop-modifying items (TOGGLE_SHOP_MOD before rerolling).
- Zero hardcoding: all item physics (146-dim), recipe graphs, subclasses, and shop modifiers come from runtime metadata.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backpack_v3.buy.fast_shop import FastShopEnv, get_shop_modifier_keys
from backpack_v3.catalog import D_ITEM_FEAT, UniversalCatalogV3, get_catalog_v3

MAX_OFFERS = 5
MAX_OWNED = 48
MAX_CRAFT = 8
SEQ_LEN = 1 + MAX_OFFERS + MAX_OWNED + MAX_CRAFT  # 62 tokens

ACT_BUY_START = 0          # 0..4   (5)
ACT_LOCK_START = 5         # 5..9   (5)
ACT_REROLL = 10            # 10     (1)
ACT_END_SHOP = 11          # 11     (1)
ACT_SELL_START = 12        # 12..59 (48)
ACT_CRAFT_START = 60       # 60..67 (8)
ACT_SHOPMOD_START = 68     # 68..115 (48)
N_ACTIONS = 116

D_GLOBAL_BUY = 56
D_OFFER_META = 16
D_OWNED_META = 14
D_CRAFT_META = 10


@lru_cache(maxsize=8)
def get_class_subclasses(character: str = "Reaper") -> Tuple[str, ...]:
    """Auto-discover subclass identifiers for a character from ShopCatalog (zero hardcoding)."""
    from backpack_v2.shop_catalog import shop_catalog
    sc = shop_catalog()
    subs = []
    for k, row in sc.raw.items():
        if row.get("shop", "").startswith(character + ">"):
            sub = sc.items[k].subclass
            if sub and sub not in subs:
                subs.append(sub)
    return tuple(sorted(subs))


@lru_cache(maxsize=1)
def get_recipe_index() -> Tuple[Dict[str, List[Tuple[str, Tuple[Tuple[str, int], ...], int]]], Dict[str, int]]:
    """Zero-hardcoding recipe graph built directly from ShopCatalog.raw['recipes'].

    Returns:
      item_to_recipes: item_key -> list of (fused_key, tuple_of_(req_item_key, req_count), fused_rarity)
      item_sell_price: item_key -> base sell price (ceil(price * 0.5))
    """
    from backpack_v2.shop_catalog import shop_catalog
    sc = shop_catalog()
    idx: Dict[str, List[Tuple[str, Tuple[Tuple[str, int], ...], int]]] = defaultdict(list)
    sell_prices: Dict[str, int] = {}
    for k, info in sc.items.items():
        sell_prices[k] = (int(info.price) + 1) // 2

    seen_per_item: Dict[str, set] = defaultdict(set)
    for base_key, row in sc.raw.items():
        if base_key not in sc.items:
            continue
        rec_str = str(row.get("recipes") or "")
        for formula in rec_str.split(","):
            if ">" not in formula:
                continue
            left, fused = formula.strip().split(">", 1)
            fused = fused.strip()
            if fused not in sc.items:
                continue
            parts = [p.strip().removesuffix("*") for p in left.split("+") if p.strip()]
            # Keep concrete item-key recipes (skip abstract type-only placeholders for fast preview)
            if any(p not in sc.items for p in parts):
                continue
            req = Counter([base_key] + parts)
            req_tuple = tuple(sorted(req.items()))
            fused_rarity = int(sc.items[fused].rarity)
            entry = (fused, req_tuple, fused_rarity)
            for member in req:
                sig = (fused, req_tuple)
                if sig not in seen_per_item[member]:
                    seen_per_item[member].add(sig)
                    idx[member].append(entry)
    return dict(idx), sell_prices


def recipe_offer_signals(offer_id: str, owned_counts: Counter) -> Tuple[float, float, float]:
    """Compute (completes_recipe_now, partial_recipe_match, max_completed_rarity/5) in microseconds."""
    rec_idx, _ = get_recipe_index()
    recs = rec_idx.get(offer_id)
    if not recs:
        return 0.0, 0.0, 0.0
    completes = 0.0
    partial = 0.0
    max_rar = 0
    for fused, req_tuple, fused_rar in recs:
        ok = True
        has_other = False
        for k, need in req_tuple:
            have = owned_counts.get(k, 0) + (1 if k == offer_id else 0)
            if k != offer_id and owned_counts.get(k, 0) > 0:
                has_other = True
            elif k == offer_id and owned_counts.get(k, 0) > 0 and need >= 2:
                has_other = True
            if have < need:
                ok = False
        if has_other:
            partial = 1.0
        if ok:
            completes = 1.0
            if fused_rar > max_rar:
                max_rar = fused_rar
    return completes, partial, max_rar / 5.0


class ShopEncoder:
    """Deterministic zero-hardcoding state -> tensor encoder (shared identically by BC, PPO, and Eval — Gate G2!)."""

    def __init__(self, character: str = "Reaper", cat: Optional[UniversalCatalogV3] = None):
        self.character = character
        self.cat = cat or get_catalog_v3()
        self.subclasses = get_class_subclasses(character)
        self.sub_to_idx = {s: i for i, s in enumerate(self.subclasses)}
        self.shop_mod_keys = get_shop_modifier_keys()
        _, self.sell_prices = get_recipe_index()
        from backpack_v2.shop_catalog import shop_catalog
        sc = shop_catalog()
        self.subclass_item_keys = frozenset(k for k, info in sc.items.items() if info.subclass)
        self.skill_item_keys = frozenset(k for k, info in sc.items.items() if "skill" in info.types)
        # Pre-cache item feature table as float32 numpy array [num_items + 1, D_ITEM_FEAT]
        self.feat_table = np.zeros((self.cat.n_items + 1, D_ITEM_FEAT), dtype=np.float32)
        for sp in self.cat.specs:
            self.feat_table[sp.idx] = sp.feat
        self.pad_item_idx = self.cat.n_items

    def _item_idx(self, key: str) -> int:
        return self.cat.key_to_idx.get(key, self.pad_item_idx)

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
        locked_toggled_slots: Sequence[int] = (),
        shop_mod_toggled_uids: Sequence[str] = (),
        craft_toggled_count: int = 0,
    ) -> Tuple[Dict[str, np.ndarray], List[dict], List[dict]]:
        """Encode current shop state into fixed-shape numpy arrays + exact legal action mask.

        Returns:
          obs_tensors: dict of numpy arrays (global_x, offer_ids, offer_meta, owned_ids, owned_meta,
                       craft_fused_ids, craft_center_ids, craft_meta, pad_mask, action_mask)
          owned_list:  exact ordered list of up to MAX_OWNED owned entries (maps SELL/TOGGLE_SHOP_MOD actions)
          craft_list:  exact ordered list of up to MAX_CRAFT craftable recipe dicts (maps TOGGLE_CRAFT actions)
        """
        cat = self.cat
        # Order owned items deterministically: active bags -> active non-bags -> storage bags -> storage non-bags
        # (sorting by (is_storage, not is_bag, item_idx, uid) gives canonical permutation stability!)
        owned_raw: List[Tuple[dict, bool]] = []
        for e in board_items:
            if e.get("id") in cat.key_to_idx:
                owned_raw.append((e, True))
        for e in storage_items:
            if e.get("id") in cat.key_to_idx:
                owned_raw.append((e, False))
        owned_raw.sort(
            key=lambda pair: (
                0 if pair[1] else 1,
                0 if cat.spec_of(pair[0]["id"]).is_bag else 1,
                cat.key_to_idx[pair[0]["id"]],
                str(pair[0].get("_shop_uid", "")),
            )
        )
        owned_raw = owned_raw[:MAX_OWNED]
        owned_list = [p[0] for p in owned_raw]
        craft_list = list(craftables[:MAX_CRAFT])

        owned_counts = Counter(e["id"] for e in owned_list)
        active_fusion_uids = {
            u for g in active_fusions for u in [g["center_uid"]] + list(g["ingredient_uids"])
        }
        craftable_uids = {
            u for g in craft_list for u in [g["center_uid"]] + list(g["ingredient_uids"])
        }
        board_uid_set = {e.get("_shop_uid") for e, on_b in owned_raw if on_b}

        # Summary stats
        n_bags = 0
        bag_cells = 0
        item_cells = 0
        n_shop_mods_active = 0
        n_shop_mods_storage = 0
        for e, on_b in owned_raw:
            sp = cat.spec_of(e["id"])
            if sp.is_bag:
                n_bags += 1
                bag_cells += sp.n_cells
            else:
                item_cells += sp.n_cells
            if e["id"] in self.shop_mod_keys:
                if on_b:
                    n_shop_mods_active += 1
                else:
                    n_shop_mods_storage += 1

        # ── 1. Global features [D_GLOBAL_BUY = 56] ──
        gx = np.zeros(D_GLOBAL_BUY, dtype=np.float32)
        rnd_idx = max(0, min(17, int(round_num) - 1))
        gx[0] = float(round_num) / 18.0
        gx[1 + rnd_idx] = 1.0                                      # 1..18 (18)
        h_idx = max(0, min(5, int(hearts)))
        gx[19] = float(hearts) / 5.0
        gx[20 + h_idx] = 1.0                                       # 20..25 (6)
        gx[26] = float(wins) / 18.0
        gx[27] = float(max(0, 10 - wins)) / 10.0
        gx[28] = 1.0 if survival else 0.0
        gx[29] = float(min(gold, 50)) / 50.0
        gx[30] = float(min(gold, 15)) / 15.0
        gx[31] = 1.0 if gold == 0 else 0.0
        gx[32] = float(reroll_cost) / 3.0
        rc_idx = max(0, min(2, int(reroll_cost) - 1))
        gx[33 + rc_idx] = 1.0                                      # 33..35 (3)
        gx[36] = float(min(rerolls, 10)) / 10.0
        gx[37] = 1.0 if special_shop is None else 0.0
        gx[38] = 1.0 if special_shop == "subclass" else 0.0
        gx[39] = 1.0 if special_shop == "skill" else 0.0
        if subclass and subclass in self.sub_to_idx:
            si = self.sub_to_idx[subclass]
            if si < 5:
                gx[40 + si] = 1.0                                  # 40..44 (5)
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

        # ── 2. Offer tokens [5] ──
        offer_ids = np.full(MAX_OFFERS, self.pad_item_idx, dtype=np.int64)
        offer_meta = np.zeros((MAX_OFFERS, D_OFFER_META), dtype=np.float32)
        pad_mask = np.ones(SEQ_LEN, dtype=np.bool_)  # True = padded (ignored by Transformer)
        pad_mask[0] = False  # Global token always present

        action_mask = np.zeros(N_ACTIONS, dtype=np.bool_)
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

            if affordable:
                action_mask[ACT_BUY_START + s] = True
            if special_shop is None and s not in locked_toggled_slots:
                action_mask[ACT_LOCK_START + s] = True

        # ── 3. Owned item & bag tokens [48] ──
        owned_ids = np.full(MAX_OWNED, self.pad_item_idx, dtype=np.int64)
        owned_meta = np.zeros((MAX_OWNED, D_OWNED_META), dtype=np.float32)
        for i, (e, on_b) in enumerate(owned_raw):
            k = e["id"]
            sp = cat.spec_of(k)
            uid = e.get("_shop_uid", "")
            sell_p = self.sell_prices.get(k, max(0, int(round(sp.price * 0.5))))
            is_mod = k in self.shop_mod_keys
            owned_ids[i] = sp.idx
            pad_mask[1 + MAX_OFFERS + i] = False
            owned_meta[i, 0] = 1.0
            owned_meta[i, 1] = 1.0 if sp.is_bag else 0.0
            owned_meta[i, 2] = 1.0 if on_b else 0.0
            owned_meta[i, 3] = 0.0 if on_b else 1.0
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

            # Legal SELL: allow selling any non-bag, or a bag if we own >= 2 bags; disallow during mandatory special pick
            if not any_affordable_special:
                if (not sp.is_bag) or (n_bags >= 2):
                    # Don't sell 0-gold subclass items
                    if k not in self.subclass_item_keys:
                        action_mask[ACT_SELL_START + i] = True
                # Legal TOGGLE_SHOP_MOD (Req 3): only for auto-detected shop-modifier items, max once per roll
                if is_mod and uid and uid not in shop_mod_toggled_uids:
                    action_mask[ACT_SHOPMOD_START + i] = True

        # ── 4. Craftable Recipe tokens [8] (Req 2) ──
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

        # ── 5. Global actions (REROLL / END_SHOP) ──
        if not any_affordable_special:
            if special_shop is None and gold >= reroll_cost and actions_this_round < 26:
                action_mask[ACT_REROLL] = True
            action_mask[ACT_END_SHOP] = True
        else:
            # Safety fallback if special shop has no affordable buy (should never happen since R4/R8/R10 are free/affordable)
            if not action_mask.any():
                action_mask[ACT_END_SHOP] = True

        # Force END_SHOP if round step cap hit to guarantee termination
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
        }
        return tensors, owned_list, craft_list


class BuyTransformerV1(nn.Module):
    """6-layer Entity Transformer + Pointer Head for Shop-Buying, Crafting, and Shop-Modifier Decisions."""

    def __init__(
        self,
        num_items: int,
        item_feat_table: np.ndarray,
        *,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 1024,
        d_id_emb: int = 64,
    ):
        super().__init__()
        self.num_items = int(num_items)
        self.d_model = int(d_model)
        self.register_buffer("item_feat_table", torch.from_numpy(item_feat_table.astype(np.float32)))

        self.item_emb = nn.Embedding(num_items + 1, d_id_emb, padding_idx=num_items)
        self.type_emb = nn.Embedding(4, d_model)  # 0=global, 1=offer, 2=owned, 3=craft

        self.proj_global = nn.Sequential(
            nn.Linear(D_GLOBAL_BUY, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.proj_offer = nn.Sequential(
            nn.Linear(d_id_emb + D_ITEM_FEAT + D_OFFER_META, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.proj_owned = nn.Sequential(
            nn.Linear(d_id_emb + D_ITEM_FEAT + D_OWNED_META, d_model),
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

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)

        # Pointer policy heads
        self.head_buy = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.head_lock = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.head_global = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 2))
        self.head_sell = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.head_craft = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.head_shop_mod = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))

        # Critic + Auxiliary heads (Global + masked mean over Owned tokens)
        self.value_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.aux_round_wr_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.aux_final_wins_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = batch["global_x"].shape[0]
        device = batch["global_x"].device

        # Token 0: Global
        t_glob = self.proj_global(batch["global_x"]).unsqueeze(1)  # [B, 1, D]

        # Tokens 1..5: Offers
        off_ids = batch["offer_ids"]
        off_f = self.item_feat_table[off_ids]
        off_e = self.item_emb(off_ids)
        t_off = self.proj_offer(torch.cat([off_e, off_f, batch["offer_meta"]], dim=-1))  # [B, 5, D]

        # Tokens 6..53: Owned
        own_ids = batch["owned_ids"]
        own_f = self.item_feat_table[own_ids]
        own_e = self.item_emb(own_ids)
        t_own = self.proj_owned(torch.cat([own_e, own_f, batch["owned_meta"]], dim=-1))  # [B, 48, D]

        # Tokens 54..61: Craftable recipes
        cf_ids = batch["craft_fused_ids"]
        cc_ids = batch["craft_center_ids"]
        cf_f = self.item_feat_table[cf_ids]
        cf_e = self.item_emb(cf_ids)
        cc_e = self.item_emb(cc_ids)
        t_crf = self.proj_craft(torch.cat([cf_e, cc_e, cf_f, batch["craft_meta"]], dim=-1))  # [B, 8, D]

        # Token type embeddings
        x = torch.cat([t_glob, t_off, t_own, t_crf], dim=1)  # [B, 62, D]
        type_ids = torch.cat([
            torch.zeros(1, dtype=torch.long, device=device),
            torch.ones(MAX_OFFERS, dtype=torch.long, device=device),
            torch.full((MAX_OWNED,), 2, dtype=torch.long, device=device),
            torch.full((MAX_CRAFT,), 3, dtype=torch.long, device=device),
        ])
        x = x + self.type_emb(type_ids).unsqueeze(0)

        h = self.final_norm(self.encoder(x, src_key_padding_mask=batch["pad_mask"]))
        h_glob = h[:, 0]                                         # [B, D]
        h_off = h[:, 1:1 + MAX_OFFERS]                           # [B, 5, D]
        h_own = h[:, 1 + MAX_OFFERS:1 + MAX_OFFERS + MAX_OWNED]  # [B, 48, D]
        h_crf = h[:, 1 + MAX_OFFERS + MAX_OWNED:]                # [B, 8, D]

        # Assemble unified 116-action pointer logits
        l_buy = self.head_buy(h_off).squeeze(-1)                 # [B, 5]
        l_lock = self.head_lock(h_off).squeeze(-1)               # [B, 5]
        l_glob = self.head_global(h_glob)                        # [B, 2] (REROLL, END_SHOP)
        l_sell = self.head_sell(h_own).squeeze(-1)               # [B, 48]
        l_craft = self.head_craft(h_crf).squeeze(-1)             # [B, 8]
        l_smod = self.head_shop_mod(h_own).squeeze(-1)           # [B, 48]

        logits = torch.cat([l_buy, l_lock, l_glob, l_sell, l_craft, l_smod], dim=-1)  # [B, 116]
        logits = logits.masked_fill(~batch["action_mask"], -1e9)

        # Masked mean pooling over owned tokens for value & aux heads
        own_valid = (~batch["pad_mask"][:, 1 + MAX_OFFERS:1 + MAX_OFFERS + MAX_OWNED]).unsqueeze(-1).float()
        h_own_mean = (h_own * own_valid).sum(dim=1) / own_valid.sum(dim=1).clamp(min=1.0)
        h_val = torch.cat([h_glob, h_own_mean], dim=-1)

        value = self.value_head(h_val).squeeze(-1)
        aux_wr_logit = self.aux_round_wr_head(h_val).squeeze(-1)
        aux_wins = self.aux_final_wins_head(h_val).squeeze(-1)
        return logits, value, aux_wr_logit, aux_wins


def collate_shop_obs(obs_list: Sequence[Dict[str, np.ndarray]], device: str | torch.device = "cuda") -> Dict[str, torch.Tensor]:
    return {
        k: torch.from_numpy(np.stack([o[k] for o in obs_list], axis=0)).to(device, non_blocking=True)
        for k in obs_list[0]
    }
