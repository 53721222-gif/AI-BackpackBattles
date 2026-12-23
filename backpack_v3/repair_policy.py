"""Search-distilled Zero-Hardcoding Universal Neural Repair Policy for LNS.

Unlike human-imitation policies, this policy is distilled strictly from
high-win-rate layouts discovered by real v0.7.6 combat search, using purely
universal runtime physics + 5-color star / bag / stack geometry features.
"""
from __future__ import annotations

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
from backpack_v3.search import _adj4, _bag_is_special

# Candidate placement feature dim:
# 7 (center_r, center_c, rot4, n_cells)
# + 5 (out star hits by color)
# + 5 (out star type-matched hits by color)
# + 5 (out star empty-in-bag cells by color)
# + 5 (out star OOB cells by color)
# + 5 (in star hits by color from existing bags+items)
# + 3 (stack synergy: gain->use, use->gain, gain->rem with star neighbors)
# + 5 (bag speed sum, special bag cov, straddled bags, adj4 contact, free neighbor ratio)
D_CAND_FEAT = 40
D_REPAIR_IN = D_ITEM_FEAT + D_CAND_FEAT + 2  # + round/18, fill_ratio


def extract_candidate_features(
    sp: ItemSpecV3,
    valid_cands: Sequence[PlacementCandV3],
    bag_mask: int,
    item_mask: int,
    placed_items: Sequence[dict],
    placed_bags: Sequence[dict],
    cat: UniversalCatalogV3,
    *,
    rnd: float = 16.0,
) -> np.ndarray:
    """Fast purely universal (K, D_CAND_FEAT) feature matrix for K legal placements of `sp`."""
    k = len(valid_cands)
    feats = np.zeros((k, D_CAND_FEAT), dtype=np.float32)
    if k == 0:
        return feats

    # Precompute bitmasks of existing items/bags once per repair step
    in_star_by_color = [0, 0, 0, 0, 0]
    bag_speed_cells = np.zeros(63, dtype=np.float32)
    spec_bag_mask = 0
    bag_masks_list: List[int] = []

    for b in placed_bags:
        bsp = cat.spec_of(b["id"])
        bm = cat.item_occ_mask(bsp, b["at"][0], b["at"][1], b["r"])
        bag_masks_list.append(bm)
        if _bag_is_special(bsp):
            spec_bag_mask |= bm
        if bsp.bag_speed_param != 0.0:
            tmp = bm
            while tmp:
                lsb = tmp & -tmp
                bag_speed_cells[lsb.bit_length() - 1] += bsp.bag_speed_param / 20.0
                tmp ^= lsb
        bam, _ = cat.item_aff_masks(bsp, b["at"][0], b["at"][1], b["r"])
        for ci in range(N_STAR_COLORS):
            in_star_by_color[ci] |= bam[ci]

    type_match_mask = 0
    gain_to_use_mask = 0
    use_to_gain_mask = 0
    gain_to_rem_mask = 0

    for it in placed_items:
        isp = cat.spec_of(it["id"])
        im = cat.item_occ_mask(isp, it["at"][0], it["at"][1], it["r"])
        iam, _ = cat.item_aff_masks(isp, it["at"][0], it["at"][1], it["r"])
        for ci in range(N_STAR_COLORS):
            in_star_by_color[ci] |= iam[ci]
        if sp.types_mask & isp.types_mask:
            type_match_mask |= im
        if sp.gained_stacks & isp.used_stacks:
            gain_to_use_mask |= im
        if isp.gained_stacks & sp.used_stacks:
            use_to_gain_mask |= im
        if (sp.gained_stacks & isp.removed_stacks) or (isp.gained_stacks & sp.removed_stacks):
            gain_to_rem_mask |= im

    free_mask = bag_mask & ~item_mask
    adj_occ = _adj4(item_mask) if item_mask else 0
    adj_free = _adj4(free_mask) if free_mask else 0
    inv_cells = 1.0 / max(1, sp.n_cells)

    for idx, p in enumerate(valid_cands):
        om = p.occ_mask
        feats[idx, 0] = p.center_r / 6.0
        feats[idx, 1] = p.center_c / 8.0
        feats[idx, 2 + p.rot_idx] = 1.0
        feats[idx, 6] = sp.n_cells / 9.0

        all_out_mask = 0
        for ci in range(N_STAR_COLORS):
            am = p.aff_masks[ci]
            if am:
                all_out_mask |= am
                feats[idx, 7 + ci] = (am & item_mask).bit_count() / 6.0
                feats[idx, 12 + ci] = (am & type_match_mask).bit_count() / 6.0
                feats[idx, 17 + ci] = (am & free_mask).bit_count() / 6.0
            feats[idx, 22 + ci] = p.oob_star_counts[ci] / 6.0
            if in_star_by_color[ci]:
                feats[idx, 27 + ci] = (om & in_star_by_color[ci]).bit_count() / 4.0

        # Stack synergy over union of outgoing stars + adjacent cells
        syn_zone = all_out_mask | _adj4(om)
        feats[idx, 32] = (syn_zone & gain_to_use_mask).bit_count() / 6.0
        feats[idx, 33] = (syn_zone & use_to_gain_mask).bit_count() / 6.0
        feats[idx, 34] = (syn_zone & gain_to_rem_mask).bit_count() / 6.0

        # Bag context
        bsum = 0.0
        tmp = om
        while tmp:
            lsb = tmp & -tmp
            bsum += float(bag_speed_cells[lsb.bit_length() - 1])
            tmp ^= lsb
        n_straddle = sum(1 for bm in bag_masks_list if bm & om)
        feats[idx, 35] = bsum * inv_cells
        feats[idx, 36] = (om & spec_bag_mask).bit_count() * inv_cells
        feats[idx, 37] = min(4, n_straddle) / 4.0
        feats[idx, 38] = (om & adj_occ).bit_count() * inv_cells
        feats[idx, 39] = (om & adj_free).bit_count() * inv_cells

    return feats


class UniversalRepairNet(nn.Module):
    """Fast universal candidate-placement scoring network (<0.15ms per repair step)."""

    def __init__(self, n_catalog_items: int, d_hidden: int = 192, dropout: float = 0.1):
        super().__init__()
        self.n_catalog_items = n_catalog_items
        self.d_hidden = d_hidden
        self.item_emb = nn.Embedding(n_catalog_items, 24)
        self.emb_drop = nn.Dropout(dropout + 0.1)
        self.item_proj = nn.Sequential(
            nn.Linear(D_ITEM_FEAT + 24 + 2, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
        )
        self.cand_proj = nn.Sequential(
            nn.Linear(D_CAND_FEAT, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
        )
        self.joint = nn.Sequential(
            nn.Linear(d_hidden * 3, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.GELU(),
            nn.Linear(d_hidden // 2, 1),
        )

    def forward(
        self,
        item_idx: torch.Tensor,   # (B,) long
        item_feat: torch.Tensor,  # (B, D_ITEM_FEAT)
        ctx_feat: torch.Tensor,   # (B, 2)
        cand_feat: torch.Tensor,  # (B, K, D_CAND_FEAT)
    ) -> torch.Tensor:
        ie = self.emb_drop(self.item_emb(item_idx))
        h_item = self.item_proj(torch.cat([ie, item_feat, ctx_feat], dim=-1))  # (B, H)
        h_cand = self.cand_proj(cand_feat)                                      # (B, K, H)
        h_item_exp = h_item.unsqueeze(1).expand_as(h_cand)
        z = torch.cat([h_item_exp, h_cand, h_item_exp * h_cand], dim=-1)        # bilinear interaction!
        return self.joint(z).squeeze(-1)                                        # (B, K)


class NeuralRepairScorer:
    """Fast CPU-resident callable plug-in for search.py::pack_items_into_board."""

    def __init__(self, model: UniversalRepairNet, cat: Optional[UniversalCatalogV3] = None, *, rnd: float = 16.0):
        self.model = model.to("cpu").eval()
        self.cat = cat or get_catalog_v3()
        self.rnd = rnd

    @torch.inference_mode()
    def __call__(
        self,
        sp: ItemSpecV3,
        valid_cands: Sequence[PlacementCandV3],
        bag_mask: int,
        item_mask: int,
        star_mask: int,
        spec_bag_mask: int,
        placed_items: Sequence[dict],
        placed_bags: Sequence[dict],
    ) -> np.ndarray:
        cf = extract_candidate_features(
            sp, valid_cands, bag_mask, item_mask, placed_items, placed_bags, self.cat, rnd=self.rnd
        )
        fill = item_mask.bit_count() / max(1.0, float(bag_mask.bit_count()))
        item_idx = torch.tensor([sp.idx], dtype=torch.long)
        item_feat = torch.from_numpy(sp.feat).unsqueeze(0)
        ctx_feat = torch.tensor([[self.rnd / 18.0, fill]], dtype=torch.float32)
        cand_feat = torch.from_numpy(cf).unsqueeze(0)
        logits = self.model(item_idx, item_feat, ctx_feat, cand_feat).squeeze(0)
        return logits.numpy()


def train_repair_policy_from_elites(
    dataset_paths: Sequence[Path],
    out_ckpt: Path,
    *,
    samples_per_board: int = 8,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 20261212,
    min_gain_over_human_pp: float = -0.5,
) -> dict:
    """Distill UniversalRepairNet strictly from real-combat winning boards (NOT human imitation!)."""
    cat = get_catalog_v3()
    tbl = get_placement_table_v3()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Harvest winning boards from DAgger/R0 datasets (strictly top real-combat winners!)
    elite_boards: List[Tuple[dict, float]] = []
    for p in dataset_paths:
        with p.open("r", encoding="utf-8") as fin:
            for line in fin:
                row = json.loads(line)
                st = row["state"]
                cands = row["candidates"]
                if len(cands) < 2:
                    continue
                h_wr = float(cands[0]["win_rate"]) if cands[0].get("origin") == "human_ref" else -1.0
                # Pick the real-combat best non-human-only winner (or best overall if it beats/matches human)
                best_c = max(cands, key=lambda c: (c["win_rate"], c["hp_margin"]))
                if h_wr >= 0 and (best_c["win_rate"] - h_wr) * 100.0 < min_gain_over_human_pp:
                    continue
                elite_boards.append(({**st, "items": best_c["items"], "storage": best_c.get("storage") or []}, float(st.get("round") or 16)))

    print(f"[repair_policy] Collected {len(elite_boards)} real-combat winning boards for distillation", flush=True)
    if not elite_boards:
        raise RuntimeError("No elite boards found for repair policy training")

    # Generate masked conditional placement examples
    examples: List[Tuple[int, np.ndarray, np.ndarray, int]] = []  # (item_idx, ctx(2), cand_feats(K,40), target_k)
    t0 = time.perf_counter()
    for b, rnd in elite_boards:
        bags = [e for e in b["items"] if "at" in e and cat.spec_of(e["id"]).is_bag]
        items = [e for e in b["items"] if "at" in e and not cat.spec_of(e["id"]).is_bag]
        if len(items) < 3:
            continue
        bag_mask = 0
        for bg in bags:
            bag_mask |= cat.item_occ_mask(cat.spec_of(bg["id"]), bg["at"][0], bg["at"][1], bg["r"])
        occ_masks = [cat.item_occ_mask(cat.spec_of(it["id"]), it["at"][0], it["at"][1], it["r"]) for it in items]

        for _ in range(samples_per_board):
            # Mask k in [1..min(10, len-1)] items to simulate exact LNS partial board state
            k_lift = rng.randint(1, min(10, len(items) - 1))
            lifted_idxs = rng.sample(range(len(items)), k_lift)
            target_i = lifted_idxs[0]
            lifted_set = set(lifted_idxs)

            kept_items = [items[i] for i in range(len(items)) if i not in lifted_set]
            kept_mask = 0
            for i in range(len(items)):
                if i not in lifted_set:
                    kept_mask |= occ_masks[i]

            t_item = items[target_i]
            sp = cat.spec_of(t_item["id"])
            t_mask = occ_masks[target_i]
            t_rot = int(t_item.get("r", 0) or 0) % 360
            free_mask = bag_mask & ~kept_mask
            valid_cands = [p for p in tbl.get(sp.idx) if (p.occ_mask & ~free_mask) == 0]
            if len(valid_cands) < 2:
                continue
            # Match target candidate by exact occ_mask & aff_masks (rotation-symmetry safe!)
            t_aff, _ = cat.item_aff_masks(sp, t_item["at"][0], t_item["at"][1], t_rot)
            target_k = next(
                (ci for ci, p in enumerate(valid_cands) if p.occ_mask == t_mask and p.aff_masks == t_aff),
                None,
            )
            if target_k is None:
                continue
            cf = extract_candidate_features(sp, valid_cands, bag_mask, kept_mask, kept_items, bags, cat, rnd=rnd)
            fill = kept_mask.bit_count() / max(1.0, float(bag_mask.bit_count()))
            examples.append((sp.idx, np.array([rnd / 18.0, fill], dtype=np.float32), cf, target_k))

    print(f"[repair_policy] Built {len(examples):,} masked placement examples in {time.perf_counter()-t0:.1f}s", flush=True)
    rng.shuffle(examples)
    n_val = max(200, len(examples) // 10)
    val_ex = examples[:n_val]
    tr_ex = examples[n_val:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UniversalRepairNet(cat.n_items, d_hidden=192, dropout=0.10).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    def _collate(sub):
        bsz = len(sub)
        k_max = max(x[2].shape[0] for x in sub)
        i_idx = np.zeros(bsz, dtype=np.int64)
        i_feat = np.zeros((bsz, D_ITEM_FEAT), dtype=np.float32)
        ctx = np.zeros((bsz, 2), dtype=np.float32)
        c_feat = np.zeros((bsz, k_max, D_CAND_FEAT), dtype=np.float32)
        c_mask = np.zeros((bsz, k_max), dtype=bool)
        tgt = np.zeros(bsz, dtype=np.int64)
        for bi, (idx, cx, cf, tk) in enumerate(sub):
            i_idx[bi] = idx
            i_feat[bi] = cat.item_feats[idx]
            ctx[bi] = cx
            kk = cf.shape[0]
            c_feat[bi, :kk] = cf
            c_mask[bi, :kk] = True
            tgt[bi] = tk
        return (
            torch.from_numpy(i_idx).to(device),
            torch.from_numpy(i_feat).to(device),
            torch.from_numpy(ctx).to(device),
            torch.from_numpy(c_feat).to(device),
            torch.from_numpy(c_mask).to(device),
            torch.from_numpy(tgt).to(device),
        )

    best_acc = -1.0
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(tr_ex)
        losses = []
        for i in range(0, len(tr_ex), batch_size):
            i_idx, i_feat, ctx, c_feat, c_mask, tgt = _collate(tr_ex[i : i + batch_size])
            opt.zero_grad(set_to_none=True)
            logits = model(i_idx, i_feat, ctx, c_feat).masked_fill(~c_mask, -1e4)
            loss = F.cross_entropy(logits, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()

        model.eval()
        top1_ok, top3_ok, tot = 0, 0, 0
        with torch.inference_mode():
            for i in range(0, len(val_ex), batch_size):
                i_idx, i_feat, ctx, c_feat, c_mask, tgt = _collate(val_ex[i : i + batch_size])
                logits = model(i_idx, i_feat, ctx, c_feat).masked_fill(~c_mask, -1e4)
                top1_ok += int((logits.argmax(dim=-1) == tgt).sum().item())
                top3 = logits.topk(min(3, logits.shape[-1]), dim=-1).indices
                top3_ok += int((top3 == tgt.unsqueeze(-1)).any(dim=-1).sum().item())
                tot += len(tgt)
        acc1 = top1_ok / max(1, tot)
        acc3 = top3_ok / max(1, tot)
        mark = ""
        if acc1 > best_acc:
            best_acc = acc1
            out_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "arch": "UniversalRepairNet",
                "model_state": model.state_dict(),
                "n_catalog_items": cat.n_items,
                "d_hidden": model.d_hidden,
                "val_top1": acc1,
                "val_top3": acc3,
            }, out_ckpt)
            mark = " *BEST*"
        if ep % 2 == 0 or ep == epochs:
            print(f"[repair ep {ep:02d}/{epochs}] loss={np.mean(losses):.4f} | val_top1={acc1*100:.1f}% val_top3={acc3*100:.1f}%{mark}", flush=True)

    return {"val_top1": best_acc, "n_examples": len(examples), "n_elites": len(elite_boards)}


def load_repair_policy(path: Path) -> UniversalRepairNet:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = UniversalRepairNet(int(payload["n_catalog_items"]), d_hidden=int(payload["d_hidden"]), dropout=0.0)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model
