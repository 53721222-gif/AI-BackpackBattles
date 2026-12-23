"""BuyValueNetV1: Zero-Hardcoding Post-Combat Continuation Value Network V(board_state, post_combat_progress).

Predicts from any post-shopping board + deterministic post-combat progress (win or loss branch):
  - net_rt_opt:   Official Game.gd net rating delta at start_rating=400 under optimal 10-win stop/continue
  - net_rt_cont:  Official Game.gd net rating delta at start_rating=400 when always playing to R18
  - rem_wins:     Expected remaining battle wins from next_round..18
  - surv18_logit: Logit of surviving all 18 rounds (hearts > 0 at R18)
  - c10_logit:    Logit of reaching >= 10 wins

Crucial design:
- Shares the EXACT 146-dim zero-hardcoding item physics table from UniversalCatalogV3.
- Encodes ALL owned items/bags (board + storage), ALL locked shop offers carried to next round,
  and the EXACT fused result items of ALL active_fusions that will materialize next round!
- Zero train/inference mismatch: takes (post-shopping board at round r, deterministic settle_battle progress).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from backpack_v3.buy.buy_model import MAX_OWNED, ShopEncoder, get_class_subclasses
from backpack_v3.buy.fast_shop import get_shop_modifier_keys
from backpack_v3.catalog import D_ITEM_FEAT, UniversalCatalogV3, get_catalog_v3

MAX_LOCKED = 5
MAX_FUSED_PREV = 4
VAL_SEQ_LEN = 1 + MAX_OWNED + MAX_LOCKED + MAX_FUSED_PREV  # 58 tokens
D_VAL_GLOBAL = 52
D_VAL_OWNED_META = 10
D_VAL_LOCK_META = 6
D_VAL_FUSE_META = 4


class ValueStateEncoder:
    """Deterministic zero-hardcoding encoder for post-combat continuation states."""

    def __init__(self, character: str = "Reaper", cat: UniversalCatalogV3 = None):
        self.character = character
        self.cat = cat or get_catalog_v3()
        self.subclasses = get_class_subclasses(character)
        self.sub_to_idx = {s: i for i, s in enumerate(self.subclasses)}
        self.shop_mod_keys = get_shop_modifier_keys()
        self.feat_table = np.zeros((self.cat.n_items + 1, D_ITEM_FEAT), dtype=np.float32)
        for sp in self.cat.specs:
            self.feat_table[sp.idx] = sp.feat
        self.pad_idx = self.cat.n_items
        # Build quick (center_key, sorted_ing_keys) -> fused_key map from ShopCatalog (zero hardcoding!)
        from backpack_v2.shop_catalog import shop_catalog
        sc = shop_catalog()
        self._recipe_lookup: Dict[Tuple[str, Tuple[str, ...]], str] = {}
        for base_k, row in sc.raw.items():
            if base_k not in sc.items:
                continue
            for formula in str(row.get("recipes") or "").split(","):
                if ">" not in formula:
                    continue
                left, fused = formula.strip().split(">", 1)
                fused = fused.strip()
                if fused not in self.cat.key_to_idx:
                    continue
                parts = tuple(sorted(p.strip().removesuffix("*") for p in left.split("+") if p.strip()))
                self._recipe_lookup[(base_k, parts)] = fused

    def _fused_key_of(self, grp: dict, uid_to_key: Dict[str, str]) -> str:
        if grp.get("fused_key") in self.cat.key_to_idx:
            return grp["fused_key"]
        ck = uid_to_key.get(grp.get("center_uid", ""), "")
        ings = tuple(sorted(uid_to_key.get(u, "") for u in (grp.get("ingredient_uids") or ())))
        return self._recipe_lookup.get((ck, ings), "")

    def encode_branch(
        self,
        *,
        board_items: Sequence[dict],
        storage_items: Sequence[dict],
        offers: Sequence,
        active_fusions: Sequence[dict],
        subclass: str,
        unspent_gold: int,
        next_round: int,
        next_wins: int,
        next_losses: int,
        next_hearts: int,
        next_survival: bool,
        next_perfect10: bool,
        prev_won: float,
        start_rating: float = 400.0,
    ) -> Dict[str, np.ndarray]:
        cat = self.cat
        owned_raw: List[Tuple[dict, bool]] = []
        uid_to_key: Dict[str, str] = {}
        for e in board_items:
            k = e.get("id", "")
            if k in cat.key_to_idx:
                owned_raw.append((e, True))
                if "_shop_uid" in e:
                    uid_to_key[e["_shop_uid"]] = k
        for e in storage_items:
            k = e.get("id", "")
            if k in cat.key_to_idx:
                owned_raw.append((e, False))
                if "_shop_uid" in e:
                    uid_to_key[e["_shop_uid"]] = k

        owned_raw.sort(
            key=lambda p: (
                0 if p[1] else 1,
                0 if cat.spec_of(p[0]["id"]).is_bag else 1,
                cat.key_to_idx[p[0]["id"]],
                str(p[0].get("_shop_uid", "")),
            )
        )
        owned_raw = owned_raw[:MAX_OWNED]
        active_fuids = {
            u for g in active_fusions for u in [g.get("center_uid", "")] + list(g.get("ingredient_uids") or ())
        }

        bag_cells = 0
        item_cells = 0
        board_val = 0.0
        storage_val = 0.0
        n_smod_b = 0
        n_smod_s = 0
        n_high_rar = 0
        for e, on_b in owned_raw:
            sp = cat.spec_of(e["id"])
            if sp.is_bag:
                if on_b:
                    bag_cells += sp.n_cells
            else:
                if on_b:
                    item_cells += sp.n_cells
                if sp.rarity >= 2:
                    n_high_rar += 1
            if on_b:
                board_val += float(sp.price)
            else:
                storage_val += float(sp.price)
            if e["id"] in self.shop_mod_keys:
                if on_b:
                    n_smod_b += 1
                else:
                    n_smod_s += 1

        gx = np.zeros(D_VAL_GLOBAL, dtype=np.float32)
        nr = max(1, min(19, int(next_round)))
        gx[0] = float(nr) / 18.0
        gx[1 + min(nr - 1, 17)] = 1.0                       # 1..18 (18)
        nh = max(0, min(5, int(next_hearts)))
        gx[19] = float(nh) / 5.0
        gx[20 + nh] = 1.0                                   # 20..25 (6)
        gx[26] = float(next_wins) / 18.0
        gx[27] = float(next_losses) / 18.0
        gx[28] = float(max(0, 10 - next_wins)) / 10.0
        gx[29] = float(max(0, 19 - nr)) / 18.0
        gx[30] = 1.0 if next_survival else 0.0
        gx[31] = 1.0 if next_perfect10 else 0.0
        gx[32] = float(prev_won)
        gx[33] = float(min(unspent_gold, 40)) / 40.0
        gx[34] = float(min(unspent_gold, 10)) / 10.0
        gx[35] = float(bag_cells) / 63.0
        gx[36] = float(item_cells) / 63.0
        gx[37] = float(item_cells) / float(max(bag_cells, 1))
        gx[38] = float(board_val) / 300.0
        gx[39] = float(storage_val) / 100.0
        gx[40] = float(n_smod_b) / 5.0
        gx[41] = float(n_smod_s) / 5.0
        gx[42] = float(len(active_fusions)) / 4.0
        gx[43] = float(n_high_rar) / 20.0
        gx[44] = float(start_rating) / 500.0
        if subclass and subclass in self.sub_to_idx:
            si = self.sub_to_idx[subclass]
            if si < 5:
                gx[45 + si] = 1.0                           # 45..49 (5)
        gx[50] = float(len(owned_raw)) / float(MAX_OWNED)
        gx[51] = float(len(storage_items)) / 15.0

        pad_mask = np.ones(VAL_SEQ_LEN, dtype=np.bool_)
        pad_mask[0] = False

        owned_ids = np.full(MAX_OWNED, self.pad_idx, dtype=np.int64)
        owned_meta = np.zeros((MAX_OWNED, D_VAL_OWNED_META), dtype=np.float32)
        for i, (e, on_b) in enumerate(owned_raw):
            sp = cat.spec_of(e["id"])
            owned_ids[i] = sp.idx
            pad_mask[1 + i] = False
            uid = e.get("_shop_uid", "")
            owned_meta[i, 0] = 1.0 if on_b else 0.0
            owned_meta[i, 1] = 1.0 if sp.is_bag else 0.0
            owned_meta[i, 2] = 1.0 if (e["id"] in self.shop_mod_keys) else 0.0
            owned_meta[i, 3] = 1.0 if (uid in active_fuids) else 0.0
            owned_meta[i, 4] = float(sp.price) / 20.0
            owned_meta[i, 5] = float(sp.rarity) / 5.0
            owned_meta[i, 6] = float(sp.n_cells) / 9.0
            owned_meta[i, 7] = float(len(e.get("gems") or ())) / 3.0
            owned_meta[i, 8] = float(sp.dps) / 10.0
            owned_meta[i, 9] = float(sp.block) / 20.0

        lock_ids = np.full(MAX_LOCKED, self.pad_idx, dtype=np.int64)
        lock_meta = np.zeros((MAX_LOCKED, D_VAL_LOCK_META), dtype=np.float32)
        li = 0
        for o in offers:
            if o is None or li >= MAX_LOCKED:
                continue
            is_lk = o.locked if hasattr(o, "locked") else bool(o.get("locked"))
            if not is_lk:
                continue
            oid = o.item if hasattr(o, "item") else o.get("id", "")
            if oid not in cat.key_to_idx:
                continue
            sp = cat.spec_of(oid)
            price = int(o.price if hasattr(o, "price") else o.get("price", sp.price))
            sale = bool(o.sale if hasattr(o, "sale") else o.get("sale", False))
            lock_ids[li] = sp.idx
            pad_mask[1 + MAX_OWNED + li] = False
            lock_meta[li, 0] = 1.0
            lock_meta[li, 1] = float(price) / 20.0
            lock_meta[li, 2] = 1.0 if sale else 0.0
            lock_meta[li, 3] = 1.0 if sp.is_bag else 0.0
            lock_meta[li, 4] = 1.0 if oid in self.shop_mod_keys else 0.0
            lock_meta[li, 5] = float(sp.rarity) / 5.0
            li += 1

        fuse_ids = np.full(MAX_FUSED_PREV, self.pad_idx, dtype=np.int64)
        fuse_meta = np.zeros((MAX_FUSED_PREV, D_VAL_FUSE_META), dtype=np.float32)
        fi = 0
        for grp in active_fusions:
            if fi >= MAX_FUSED_PREV:
                break
            fk = self._fused_key_of(grp, uid_to_key)
            if fk and fk in cat.key_to_idx:
                sp = cat.spec_of(fk)
                fuse_ids[fi] = sp.idx
                pad_mask[1 + MAX_OWNED + MAX_LOCKED + fi] = False
                fuse_meta[fi, 0] = 1.0
                fuse_meta[fi, 1] = float(sp.price) / 20.0
                fuse_meta[fi, 2] = float(sp.rarity) / 5.0
                fuse_meta[fi, 3] = float(sp.n_cells) / 9.0
                fi += 1

        return {
            "global_x": gx,
            "owned_ids": owned_ids,
            "owned_meta": owned_meta,
            "lock_ids": lock_ids,
            "lock_meta": lock_meta,
            "fuse_ids": fuse_ids,
            "fuse_meta": fuse_meta,
            "pad_mask": pad_mask,
        }


def collate_value_obs(obs_list: Sequence[Dict[str, np.ndarray]], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        k: torch.from_numpy(np.stack([o[k] for o in obs_list], axis=0)).to(device, non_blocking=True)
        for k in obs_list[0].keys()
    }


class BuyValueNetV1(nn.Module):
    """Compact Entity Transformer predicting post-combat continuation values (net_rt_opt, net_rt_cont, rem_wins, surv18, c10)."""

    def __init__(
        self,
        num_items: int,
        feat_table: np.ndarray,
        *,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 768,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.register_buffer("item_feats", torch.from_numpy(feat_table.astype(np.float32)))
        self.item_emb = nn.Embedding(num_items + 1, 64, padding_idx=num_items)
        self.item_proj = nn.Sequential(
            nn.Linear(D_ITEM_FEAT + 64, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.type_emb = nn.Embedding(4, d_model)  # 0=global, 1=owned, 2=locked_offer, 3=active_fusion_result
        self.global_proj = nn.Sequential(
            nn.Linear(D_VAL_GLOBAL, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.owned_meta_proj = nn.Linear(D_VAL_OWNED_META, d_model)
        self.lock_meta_proj = nn.Linear(D_VAL_LOCK_META, d_model)
        self.fuse_meta_proj = nn.Linear(D_VAL_FUSE_META, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 5),  # [net_rt_opt, net_rt_cont, rem_wins, surv18_logit, c10_logit]
        )

    def _embed_items(self, ids: torch.Tensor) -> torch.Tensor:
        phys = self.item_feats[ids]
        emb = self.item_emb(ids)
        return self.item_proj(torch.cat([phys, emb], dim=-1))

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        B = batch["global_x"].shape[0]
        dev = batch["global_x"].device

        g_tok = self.global_proj(batch["global_x"]).unsqueeze(1) + self.type_emb(torch.zeros((B, 1), dtype=torch.long, device=dev))
        o_tok = self._embed_items(batch["owned_ids"]) + self.owned_meta_proj(batch["owned_meta"]) + self.type_emb(torch.ones((B, MAX_OWNED), dtype=torch.long, device=dev))
        l_tok = self._embed_items(batch["lock_ids"]) + self.lock_meta_proj(batch["lock_meta"]) + self.type_emb(torch.full((B, MAX_LOCKED), 2, dtype=torch.long, device=dev))
        f_tok = self._embed_items(batch["fuse_ids"]) + self.fuse_meta_proj(batch["fuse_meta"]) + self.type_emb(torch.full((B, MAX_FUSED_PREV), 3, dtype=torch.long, device=dev))

        x = torch.cat([g_tok, o_tok, l_tok, f_tok], dim=1)
        pad_mask = batch["pad_mask"]
        h = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))
        # Concatenate global CLS token + masked mean pool of entity tokens
        cls = h[:, 0, :]
        valid = (~pad_mask[:, 1:]).float().unsqueeze(-1)
        mean_ent = (h[:, 1:, :] * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return self.head(torch.cat([cls, mean_ent], dim=-1))
