"""Zero-hardcoding Human High-Rank Potential & Step Prior (Gold..Master+).

All item representations derive strictly from generic catalog/semantic/resource
attributes without item names, item IDs, or hardcoded build templates.
"""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backpack_v2.board_ops import item_occ_mask
from backpack_v2.buy_ppo_features import BASE_DIM, ITEM_DIM
from backpack_v2.gems import gem_id
from backpack_v2.purchase_potential import match_recipe, tables, tokens as recipe_tokens
from backpack_v2.resource_profiles import RESOURCES
from backpack_v2.semantics import get_catalog
from backpack_v2.shop_catalog import ShopCatalog

TOKEN_BASE_DIM = ITEM_DIM - 1  # Drop legacy name-derived column 21
STATIC_EXTRA_DIM = 14
INST_EXTRA_DIM = 6
PRIOR_TOKEN_DIM = TOKEN_BASE_DIM + STATIC_EXTRA_DIM + INST_EXTRA_DIM
PRIOR_CAND_DIM = TOKEN_BASE_DIM + STATIC_EXTRA_DIM
PRIOR_GLOBAL_DIM = 23


class PriorCatalog:
    """Precomputed generic feature lookup for all items and recipes."""

    def __init__(self) -> None:
        self.sem = get_catalog()
        self.shop = ShopCatalog()
        self.tbl = tables()
        self.recipes = self.tbl["recipes"]
        self.recipe_fused = {r["fused"] for r in self.recipes}
        self.static_vec: Dict[str, np.ndarray] = {}
        self.item_types: Dict[str, set] = {}
        self.reaper_buyable_by_round: Dict[int, List[str]] = {r: [] for r in range(1, 19)}
        self.reaper_pool: List[str] = []

        for spec in self.sem.specs:
            key = spec.key
            prod = np.zeros(len(RESOURCES), dtype=np.float32)
            cons = np.zeros(len(RESOURCES), dtype=np.float32)
            for effect in self.tbl["resources"]["items"][key]["effects"]:
                res = effect["resource"]
                if res not in RESOURCES:
                    continue
                idx = RESOURCES.index(res)
                if effect["operation"] == "Produce" and effect["target"] == "self":
                    prod[idx] = 1.0
                if effect["operation"] == "Consume" and effect["target"] == "self":
                    cons[idx] = 1.0
            full_item = np.asarray(
                [*spec.feat[:BASE_DIM], *prod, *cons, self.tbl["income"].get(key, 0.0) / 5.0],
                dtype=np.float32,
            )
            base_no_col21 = np.concatenate([full_item[:21], full_item[22:]])

            sitem = self.shop.items[key]
            descr = self.shop.runtime["items"][key]["descr"]
            params = descr.get("namedParams") or {}
            types_set = set(sitem.types)
            self.item_types[key] = types_set
            extra = np.asarray(
                [
                    sitem.price / (20.0 + sitem.price),
                    sitem.rarity / 5.0,
                    len(spec.occ_cells[0]) / 63.0,
                    float(spec.is_bag),
                    float(">" in sitem.shop),
                    float("weapon" in types_set),
                    float("food" in types_set),
                    float("potion" in types_set),
                    float("gem" in types_set),
                    float(spec.sockets > 0),
                    spec.sockets / 8.0,
                    float(params.get("speed", 0.0)) / 100.0,
                    float(descr.get("block", 0.0)) / 30.0,
                    spec.dps / 20.0,
                ],
                dtype=np.float32,
            )
            self.static_vec[key] = np.concatenate([base_no_col21, extra])

            # Eligible Reaper shop/craft candidates (generic class bitmask 2 == Reaper)
            is_reaper_eligible = bool(sitem.classes & 2) or (key in self.recipe_fused)
            if is_reaper_eligible and (sitem.shop != "no" or key in self.recipe_fused):
                self.reaper_pool.append(key)
                if sitem.shop != "no":
                    for rnd in range(1, 19):
                        if sitem.earliest <= rnd <= sitem.latest:
                            self.reaper_buyable_by_round[rnd].append(key)
                else:
                    for rnd in range(4, 19):
                        self.reaper_buyable_by_round[rnd].append(key)

        self.reaper_pool.sort()

    def encode_board(
        self,
        entries: Sequence[dict],
        *,
        round_no: int,
        prior_wins: int,
        hearts: int,
        stamina: float,
        rating_norm: float,
        storage: Sequence[dict] = (),
        gem_pool: Sequence[str] = (),
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Encode a board (items + storage + gems) into generic (global, tokens, item_keys)."""
        board_dict = {"items": list(entries), "storage": list(storage), "gem_pool": list(gem_pool)}
        stock = recipe_tokens(board_dict)
        matches = [match_recipe(r, stock) for r in self.recipes]
        ready_counts: Counter = Counter()
        ready2 = 0
        ready3 = 0
        one_missing = 0
        for rec, m in zip(self.recipes, matches):
            n_parts = len(rec["parts"])
            if len(m) == n_parts:
                if n_parts == 2:
                    ready2 += 1
                else:
                    ready3 += 1
                for tok_idx in m.values():
                    tok = stock[tok_idx]
                    ready_counts[id(tok["entry"]) if tok["entry"] is not None else (id(tok.get("host")), tok.get("slot"))] += 1
            elif n_parts - len(m) == 1:
                one_missing += 1

        token_rows: List[np.ndarray] = []
        token_keys: List[str] = []

        bag_mask = 0
        occupied = 0
        nonbag_prices: List[float] = []
        nonbag_rarities: List[float] = []
        nonbag_low = 0
        bag_count = 0
        nonbag_count = 0
        total_dps = 0.0
        total_sps = 0.0
        static_income = 0.0
        empty_sockets_total = 0
        weapon_count = 0
        subclass_chosen = False

        def add_token(key: str, on_board: bool, in_storage: bool, is_socketed: bool, filled: int, sockets: int, ready_cnt: int) -> None:
            inst = np.asarray(
                [
                    float(on_board),
                    float(in_storage),
                    float(is_socketed),
                    filled / max(1, sockets),
                    max(0, sockets - filled) / 8.0,
                    ready_cnt / 8.0,
                ],
                dtype=np.float32,
            )
            token_rows.append(np.concatenate([self.static_vec[key], inst]))
            token_keys.append(key)

        for loc_name, loc_entries in (("items", entries), ("storage", storage)):
            on_board = loc_name == "items"
            in_storage = loc_name == "storage"
            for e in loc_entries:
                k = e["id"]
                spec = self.sem.spec_of(k)
                sitem = self.shop.items[k]
                gems = e.get("gems") or []
                filled = sum(bool(gem_id(g)) for g in gems)
                empty_s = max(0, spec.sockets - filled)
                rc = ready_counts[id(e)]
                add_token(k, on_board, in_storage, False, filled, max(0, spec.sockets), rc)

                if on_board and "at" in e:
                    m = item_occ_mask(spec, *e["at"], e.get("r", 0))
                    if spec.is_bag:
                        bag_mask |= m
                    else:
                        occupied |= m
                if spec.is_bag:
                    bag_count += 1
                else:
                    nonbag_count += 1
                    nonbag_prices.append(float(sitem.price))
                    nonbag_rarities.append(float(sitem.rarity))
                    if sitem.rarity <= 1:
                        nonbag_low += 1
                    if "weapon" in self.item_types[k]:
                        weapon_count += 1
                if ">" in sitem.shop:
                    subclass_chosen = True
                total_dps += spec.dps
                total_sps += spec.sps
                static_income += self.tbl["income"].get(k, 0.0)
                empty_sockets_total += empty_s

                for slot_idx, g in enumerate(gems):
                    gk = gem_id(g)
                    if gk:
                        grc = ready_counts[(id(e), slot_idx)]
                        add_token(gk, on_board, in_storage, True, 0, 0, grc)
                        nonbag_count += 1
                        gsitem = self.shop.items[gk]
                        nonbag_prices.append(float(gsitem.price))
                        nonbag_rarities.append(float(gsitem.rarity))
                        if gsitem.rarity <= 1:
                            nonbag_low += 1

        for gk in gem_pool:
            add_token(gk, False, True, False, 0, 0, 0)
            nonbag_count += 1

        if not token_rows:
            token_rows.append(np.zeros(PRIOR_TOKEN_DIM, dtype=np.float32))
            token_keys.append("")

        cov = bag_mask.bit_count()
        free_cells = (bag_mask & ~occupied).bit_count()
        mean_price = (sum(nonbag_prices) / len(nonbag_prices)) if nonbag_prices else 0.0
        mean_rarity = (sum(nonbag_rarities) / len(nonbag_rarities)) if nonbag_rarities else 0.0
        low_frac = (nonbag_low / len(nonbag_prices)) if nonbag_prices else 0.0

        g = np.asarray(
            [
                round_no / 18.0,
                prior_wins / 18.0,
                hearts / 5.0,
                stamina / 10.0,
                float(rating_norm),
                cov / 63.0,
                free_cells / 63.0,
                nonbag_count / 30.0,
                bag_count / 15.0,
                math.tanh(total_dps / 20.0),
                math.tanh(total_sps / 5.0),
                static_income / 10.0,
                empty_sockets_total / 20.0,
                ready2 / 8.0,
                ready3 / 8.0,
                one_missing / 8.0,
                mean_price / (20.0 + mean_price),
                mean_rarity / 5.0,
                low_frac,
                float(weapon_count > 0),
                weapon_count / 5.0,
                float(subclass_chosen),
                float(round_no >= 12),
            ],
            dtype=np.float32,
        )
        tokens_arr = np.stack(token_rows).astype(np.float32, copy=False)
        assert g.shape == (PRIOR_GLOBAL_DIM,) and tokens_arr.shape[1] == PRIOR_TOKEN_DIM
        return g, tokens_arr, token_keys


class HumanPriorNet(nn.Module):
    """Set-Transformer encoder with Value (wins + R18 survival), Add-Contrastive, and Sell heads."""

    def __init__(self, d_model: int = 128, nhead: int = 4, layers: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.global_proj = nn.Sequential(
            nn.Linear(PRIOR_GLOBAL_DIM, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.token_proj = nn.Sequential(
            nn.Linear(PRIOR_TOKEN_DIM, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),  # [wins_norm_logit_or_val, r18_alive_logit]
        )
        self.add_query = nn.Linear(d_model, d_model)
        self.cand_proj = nn.Sequential(
            nn.Linear(PRIOR_CAND_DIM, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )
        self.sell_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def encode(
        self,
        g: torch.Tensor,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if g.ndim == 1:
            g = g.unsqueeze(0)
            tokens = tokens.unsqueeze(0)
            token_mask = token_mask.unsqueeze(0)
        bsz = g.shape[0]
        cls = self.global_proj(g).unsqueeze(1)
        tok = self.token_proj(tokens)
        seq = torch.cat([cls, tok], dim=1)
        cls_mask = torch.ones((bsz, 1), dtype=torch.bool, device=g.device)
        full_mask = torch.cat([cls_mask, token_mask], dim=1)
        out = self.encoder(seq, src_key_padding_mask=~full_mask)
        return out[:, 0, :], out[:, 1:, :]

    def forward_value(
        self,
        g: torch.Tensor,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        board_repr, item_repr = self.encode(g, tokens, token_mask)
        val = self.value_head(board_repr)
        wins_norm = torch.sigmoid(val[:, 0])
        r18_logit = val[:, 1]
        return wins_norm, r18_logit, board_repr, item_repr

    def score_candidates(self, board_repr: torch.Tensor, cand_static: torch.Tensor) -> torch.Tensor:
        """Score candidate item static vectors `(B, K, PRIOR_CAND_DIM)` or `(K, PRIOR_CAND_DIM)`."""
        if cand_static.ndim == 2:
            cand_static = cand_static.unsqueeze(0).expand(board_repr.shape[0], -1, -1)
        q = self.add_query(board_repr).unsqueeze(1)  # (B, 1, D)
        k = self.cand_proj(cand_static)              # (B, K, D)
        return (q * k).sum(-1) / math.sqrt(self.d_model)

    def score_sell(self, board_repr: torch.Tensor, item_repr: torch.Tensor) -> torch.Tensor:
        """Score sell probability logit for each token `(B, M, D)`."""
        b_exp = board_repr.unsqueeze(1).expand_as(item_repr)
        return self.sell_head(torch.cat([b_exp, item_repr], dim=-1)).squeeze(-1)

    @torch.no_grad()
    def potential(self, g: torch.Tensor, tokens: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        """Combined bounded scalar potential in [0, 1] for shaping & Teacher guidance."""
        wins_norm, r18_logit, _, _ = self.forward_value(g, tokens, token_mask)
        return 0.6 * torch.sigmoid(r18_logit) + 0.4 * wins_norm
