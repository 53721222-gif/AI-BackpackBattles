"""Multi-Hop Edge-Typed Graph Transformer + 7x9 Spatial CNN Surrogate V(x) for Gate 2."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backpack_v2 import COLS, ROWS
from backpack_v2.board_ops import assemble_for_sim
from backpack_v2.semantics import (
    C_SPATIAL,
    CompiledBoard,
    D_EDGE_FEAT,
    D_GLOBAL,
    D_GEM_CONTEXT,
    D_ITEM_FEAT,
    D_NODE_META,
    SemanticCatalog,
    get_catalog,
)

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "output" / "backpack_v2" / "checkpoints"


def pick_device(requested: Optional[str] = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def collate_compiled_boards(
    boards: Sequence[CompiledBoard],
    cat: SemanticCatalog,
    item_acts: Optional[Sequence[Sequence[float]]] = None,
    device: Optional[torch.device] = None,
) -> dict:
    """Collate variable-node graphs into dense padded tensors for fast MPS Graph Transformer."""
    bsz = len(boards)
    n_max = max((len(b.item_indices) for b in boards), default=1)
    n_max = max(n_max, 1)

    item_idx = torch.zeros((bsz, n_max), dtype=torch.long)
    item_feat = torch.zeros((bsz, n_max, D_ITEM_FEAT), dtype=torch.float32)
    gem_feat = torch.zeros((bsz, n_max, D_ITEM_FEAT), dtype=torch.float32)
    gem_context = torch.zeros((bsz, n_max, D_GEM_CONTEXT), dtype=torch.float32)
    node_meta = torch.zeros((bsz, n_max, D_NODE_META), dtype=torch.float32)
    node_pos_rc = torch.zeros((bsz, n_max, 2), dtype=torch.long)
    occ_weights = torch.zeros((bsz, n_max, ROWS * COLS), dtype=torch.float32)
    node_mask = torch.zeros((bsz, n_max), dtype=torch.bool)
    act_target = torch.zeros((bsz, n_max), dtype=torch.float32)
    act_mask = torch.zeros((bsz, n_max), dtype=torch.bool)

    spatial = torch.zeros((bsz, C_SPATIAL, ROWS, COLS), dtype=torch.float32)
    global_feat = torch.zeros((bsz, D_GLOBAL), dtype=torch.float32)

    # Edge tensors collected as flat index tuples for dense scatter into (B, N, N, ...)
    eb_list: List[np.ndarray] = []
    es_list: List[np.ndarray] = []
    ed_list: List[np.ndarray] = []
    et_list: List[np.ndarray] = []
    ef_list: List[np.ndarray] = []

    for bi, b in enumerate(boards):
        m = len(b.item_indices)
        spatial[bi] = torch.from_numpy(b.spatial_map)
        global_feat[bi] = torch.from_numpy(b.global_feat)
        if m == 0:
            continue

        node_mask[bi, :m] = True
        idx_t = torch.from_numpy(b.item_indices.astype(np.int64))
        item_idx[bi, :m] = idx_t
        item_feat[bi, :m] = torch.from_numpy(cat.item_feats[b.item_indices])
        gem_feat[bi, :m] = torch.from_numpy(b.gem_feats)
        if b.gem_context is not None:
            gem_context[bi, :m] = torch.from_numpy(b.gem_context)

        # node_meta: [pos_r/6, pos_c/8, rot_onehot(4), is_bag, in_storage, crafted, gem_count/4]
        pr = np.clip(b.pos_r, 0, ROWS - 1)
        pc = np.clip(b.pos_c, 0, COLS - 1)
        node_pos_rc[bi, :m, 0] = torch.from_numpy(pr.astype(np.int64))
        node_pos_rc[bi, :m, 1] = torch.from_numpy(pc.astype(np.int64))

        meta = np.zeros((m, D_NODE_META), dtype=np.float32)
        meta[:, 0] = np.where(b.in_storage, -0.5, b.pos_r / 6.0)
        meta[:, 1] = np.where(b.in_storage, -0.5, b.pos_c / 8.0)
        for ri in range(4):
            meta[:, 2 + ri] = (b.rot_idx == ri).astype(np.float32)
        meta[:, 6] = b.is_bag.astype(np.float32)
        meta[:, 7] = b.in_storage.astype(np.float32)
        meta[:, 8] = b.crafted
        meta[:, 9] = b.gem_counts / 4.0

        # Exact multi-cell occupancy weights over 63 grid cells + vectorized edge degrees
        bag_flat = b.bag_occ.reshape(-1)
        item_flat = b.item_occ.reshape(-1)
        occ_mat = np.zeros((m, ROWS * COLS), dtype=np.float32)
        for ni in range(m):
            if b.in_storage[ni]:
                continue
            grid_flat = bag_flat if b.is_bag[ni] else item_flat
            hits = grid_flat == ni
            cnt = int(hits.sum())
            if cnt > 0:
                occ_mat[ni, hits] = 1.0 / float(cnt)
        occ_weights[bi, :m] = torch.from_numpy(occ_mat)

        if len(b.edge_src) > 0:
            et = b.edge_type
            es = b.edge_src
            ed = b.edge_dst
            ef = b.edge_feat
            star_m = et <= 3
            if star_m.any():
                np.add.at(meta[:, 12], es[star_m], 1.0 / 6.0)
                live_col = 8 if ef.shape[1] > 8 else 0
                c_star = star_m & (ef[:, live_col] > 0.5)
                if c_star.any():
                    np.add.at(meta[:, 10], es[c_star], 1.0 / 6.0)
                    np.add.at(meta[:, 11], ed[c_star], 1.0 / 6.0)
            bag_m = et == 4
            if bag_m.any():
                np.add.at(meta[:, 13], ed[bag_m], 1.0 / 4.0)
                cb_m = bag_m & (ef[:, 0] > 0.5)
                if cb_m.any():
                    np.add.at(meta[:, 14], ed[cb_m], ef[cb_m, 4] / 5.0)
            adj_m = et == 5
            if adj_m.any():
                np.add.at(meta[:, 15], es[adj_m], 1.0 / 6.0)

        if b.node_struct is not None and b.node_struct.shape[0] == m:
            k_st = min(int(b.node_struct.shape[1]), D_NODE_META - 16)
            if k_st > 0:
                meta[:, 16 : 16 + k_st] = b.node_struct[:, :k_st]

        node_meta[bi, :m] = torch.from_numpy(meta)

        if item_acts is not None:
            acts = item_acts[bi]
            n_placed = int((~b.in_storage).sum())
            lim = min(n_placed, len(acts))
            if lim > 0:
                act_vals = np.log1p(np.asarray(acts[:lim], dtype=np.float32))
                act_target[bi, :lim] = torch.from_numpy(act_vals)
                act_mask[bi, :lim] = torch.from_numpy(~b.in_storage[:lim])

        e_cnt = len(b.edge_src)
        if e_cnt > 0:
            # Forward edges (type 0..5) + reverse edges (type 6..11)
            eb_list.append(np.full(e_cnt * 2, bi, dtype=np.int64))
            es_list.append(np.concatenate([b.edge_src.astype(np.int64), b.edge_dst.astype(np.int64)]))
            ed_list.append(np.concatenate([b.edge_dst.astype(np.int64), b.edge_src.astype(np.int64)]))
            et_list.append(np.concatenate([b.edge_type.astype(np.int64), b.edge_type.astype(np.int64) + 6]))
            ef_list.append(np.concatenate([b.edge_feat, b.edge_feat], axis=0))

    if eb_list:
        e_batch = torch.from_numpy(np.concatenate(eb_list))
        e_src = torch.from_numpy(np.concatenate(es_list))
        e_dst = torch.from_numpy(np.concatenate(ed_list))
        e_type = torch.from_numpy(np.concatenate(et_list))
        e_feat = torch.from_numpy(np.concatenate(ef_list, axis=0))
    else:
        e_batch = torch.zeros(0, dtype=torch.long)
        e_src = torch.zeros(0, dtype=torch.long)
        e_dst = torch.zeros(0, dtype=torch.long)
        e_type = torch.zeros(0, dtype=torch.long)
        e_feat = torch.zeros((0, D_EDGE_FEAT), dtype=torch.float32)

    out = {
        "item_idx": item_idx,
        "item_feat": item_feat,
        "gem_feat": gem_feat,
        "gem_context": gem_context,
        "node_meta": node_meta,
        "node_pos_rc": node_pos_rc,
        "occ_weights": occ_weights,
        "node_mask": node_mask,
        "act_target": act_target,
        "act_mask": act_mask,
        "spatial": spatial,
        "global_feat": global_feat,
        "e_batch": e_batch,
        "e_src": e_src,
        "e_dst": e_dst,
        "e_type": e_type,
        "e_feat": e_feat,
    }
    if device is not None:
        out = {k: v.to(device) for k, v in out.items()}
    return out


class _ResBlock2d(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _EdgeGraphTransformerLayer(nn.Module):
    """Multi-head full-graph Transformer with typed directed edge attention bias & gating."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        # Edge bias: 12 directed edge types + continuous edge feature MLP -> n_heads
        self.edge_type_emb = nn.Embedding(12, n_heads)
        self.edge_mlp = nn.Sequential(
            nn.Linear(D_EDGE_FEAT, 32),
            nn.GELU(),
            nn.Linear(32, n_heads),
        )

        # GINE sum-aggregation branch (preserves exact degree/stacking counts!)
        self.sum_node_proj = nn.Linear(d_model, d_model)
        self.sum_edge_emb = nn.Embedding(12, d_model)
        self.sum_edge_mlp = nn.Linear(D_EDGE_FEAT, d_model)
        self.sum_norm = nn.LayerNorm(d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        node_mask: torch.Tensor,
        e_batch: torch.Tensor,
        e_src: torch.Tensor,
        e_dst: torch.Tensor,
        e_type: torch.Tensor,
        e_feat: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_max, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, n_max, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # (B, N, H, Dh)
        q = q.transpose(1, 2)  # (B, H, N, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, N, N)
        # Note: attention weight for query=dst attending to key=src
        if e_batch.numel() > 0:
            eb = self.edge_type_emb(e_type) + self.edge_mlp(e_feat)  # (E, H)
            bias = torch.zeros((bsz, n_max, n_max, self.n_heads), dtype=logits.dtype, device=logits.device)
            bias.index_put_((e_batch, e_dst, e_src), eb, accumulate=True)
            logits = logits + bias.permute(0, 3, 1, 2)

        key_mask = node_mask[:, None, None, :]  # (B, 1, 1, N)
        logits = logits.masked_fill(~key_mask, -1e4)
        attn = F.softmax(logits, dim=-1)
        attn = self.drop(attn)
        agg = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_max, self.d_model)

        sum_agg = torch.zeros_like(x)
        if e_batch.numel() > 0:
            src_h = h[e_batch, e_src]  # (E, D)
            e_msg = F.gelu(self.sum_node_proj(src_h) + self.sum_edge_emb(e_type) + self.sum_edge_mlp(e_feat))
            flat_dst = e_batch * n_max + e_dst
            sum_flat = sum_agg.view(bsz * n_max, self.d_model)
            sum_flat.index_add_(0, flat_dst, e_msg)
            sum_agg = self.sum_norm(sum_flat.view(bsz, n_max, self.d_model))

        x = x + self.drop(self.out_proj(agg) + 0.35 * sum_agg)
        x = x + self.ffn(self.norm2(x))
        return x * node_mask.unsqueeze(-1).to(x.dtype)


class PlacementValueNet(nn.Module):
    """Multi-Hop Edge-Typed Graph Transformer + 7x9 Spatial CNN Surrogate V(x)."""

    def __init__(
        self,
        n_catalog_items: int,
        d_model: int = 192,
        n_heads: int = 4,
        n_layers: int = 4,
        cnn_ch: int = 64,
        dropout: float = 0.22,
        use_gem_context: bool = True,
        edge_drop_p: float = 0.10,
    ):
        super().__init__()
        self.d_model = d_model
        self.cnn_ch = cnn_ch
        self.edge_drop_p = float(edge_drop_p)
        self.gem_projection = nn.Linear(D_GEM_CONTEXT, d_model, bias=False) if use_gem_context else None
        if self.gem_projection is not None:
            nn.init.zeros_(self.gem_projection.weight)

        # 7x9 spatial CNN trunk
        self.spatial_in = nn.Conv2d(C_SPATIAL, cnn_ch, 3, padding=1)
        self.spatial_blocks = nn.Sequential(_ResBlock2d(cnn_ch), _ResBlock2d(cnn_ch))
        self.spatial_norm = nn.GroupNorm(8, cnn_ch)

        # Node input encoding (dropout on item_emb prevents 519-way ID memorization!)
        self.item_emb = nn.Embedding(n_catalog_items, 24)
        self.emb_drop = nn.Dropout(min(0.4, dropout + 0.1))
        node_in_dim = 24 + D_ITEM_FEAT + D_ITEM_FEAT + cnn_ch + D_NODE_META
        self.node_in = nn.Sequential(
            nn.Linear(node_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.global_enc = nn.Sequential(
            nn.Linear(D_GLOBAL, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self.layers = nn.ModuleList(
            [_EdgeGraphTransformerLayer(d_model, n_heads, dropout=dropout) for _ in range(n_layers)]
        )

        self.pool_gate = nn.Linear(d_model, 2)
        self.node_act_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        readout_dim = d_model * 2 + cnn_ch * 2 + d_model
        self.head = nn.Sequential(
            nn.LayerNorm(readout_dim),
            nn.Dropout(dropout),
            nn.Linear(readout_dim, 160),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(160, 96),
            nn.GELU(),
        )
        self.val_head = nn.Linear(96, 1)
        self.aux_head = nn.Linear(96, 3)  # hp_margin, combat_time/60, oos_rate

    def forward(self, batch: dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sp_map = F.gelu(self.spatial_norm(self.spatial_blocks(self.spatial_in(batch["spatial"]))))  # (B, 96, 7, 9)
        bsz, c_sp, _, _ = sp_map.shape
        sp_mean = sp_map.mean(dim=(-2, -1))
        sp_max = sp_map.amax(dim=(-2, -1))

        # Gather spatial map averaged over ALL occupied cells of each item (not just top-left corner!)
        sp_flat = sp_map.view(bsz, c_sp, ROWS * COLS).transpose(1, 2)  # (B, 63, cnn_ch)
        gathered_sp = torch.bmm(batch["occ_weights"], sp_flat)  # (B, N, cnn_ch)
        in_sto = batch["node_meta"][..., 7:8] > 0.5
        gathered_sp = gathered_sp * (~in_sto).to(gathered_sp.dtype)

        node_raw = torch.cat(
            [
                self.emb_drop(self.item_emb(batch["item_idx"])),
                batch["item_feat"],
                batch["gem_feat"],
                gathered_sp,
                batch["node_meta"],
            ],
            dim=-1,
        )
        x = self.node_in(node_raw)
        if self.gem_projection is not None:
            x = x + self.gem_projection(batch["gem_context"])
        g_emb = self.global_enc(batch["global_feat"])
        x = (x + 0.25 * g_emb.unsqueeze(1)) * batch["node_mask"].unsqueeze(-1).to(x.dtype)

        e_batch = batch["e_batch"]
        e_src = batch["e_src"]
        e_dst = batch["e_dst"]
        e_type = batch["e_type"]
        e_feat = batch["e_feat"]
        if self.training and self.edge_drop_p > 0.0 and e_batch.numel() > 0:
            keep = torch.rand(e_batch.shape[0], device=e_batch.device) >= self.edge_drop_p
            e_batch = e_batch[keep]
            e_src = e_src[keep]
            e_dst = e_dst[keep]
            e_type = e_type[keep]
            e_feat = e_feat[keep]

        for layer in self.layers:
            x = layer(
                x,
                batch["node_mask"],
                e_batch,
                e_src,
                e_dst,
                e_type,
                e_feat,
            )

        # Dual attention pool
        gate_logits = self.pool_gate(x)  # (B, N, 2)
        gate_logits = gate_logits.masked_fill(~batch["node_mask"].unsqueeze(-1), -1e4)
        weights = F.softmax(gate_logits, dim=1)  # (B, N, 2)
        pooled_nodes = torch.einsum("bnh,bnd->bhd", weights, x).reshape(bsz, self.d_model * 2)

        feat_all = torch.cat([pooled_nodes, sp_mean, sp_max, g_emb], dim=-1)
        h = self.head(feat_all)
        score = self.val_head(h).squeeze(-1)
        aux = self.aux_head(h)
        node_act_pred = self.node_act_head(x).squeeze(-1)
        return score, aux, node_act_pred, x


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Tie-averaged Spearman rank correlation without scipy dependency."""
    n = len(x)
    if n < 3 or np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return float("nan")

    def _avg_ranks(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty(len(a), dtype=np.float64)
        sa = a[order]
        i = 0
        while i < len(a):
            j = i + 1
            while j < len(a) and abs(sa[j] - sa[i]) < 1e-9:
                j += 1
            r = 0.5 * (i + j - 1)
            ranks[order[i:j]] = r
            i = j
        return ranks

    rx = _avg_ranks(x)
    ry = _avg_ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 1e-12 else float("nan")


def load_cf_groups(path: Path, cat: SemanticCatalog, limit: int = 0) -> List[dict]:
    """Load counterfactual state groups and compile graphs once into memory."""
    groups = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            row = json.loads(ln)
            st = row["state"]
            cands = row["candidates"]
            boards = []
            wrs = []
            margins = []
            ctimes = []
            oos = []
            acts = []
            paired_outcomes = []
            for c in cands:
                layout = {**st, "items": c["items"], "storage": c.get("storage") or []}
                if c.get("gem_pool") is not None:
                    layout["gem_pool"] = c["gem_pool"]
                cb = cat.compile_board(st, layout)
                boards.append(cb)
                wrs.append(float(c["win_rate"]))
                margins.append(float(c["hp_margin"]))
                ctimes.append(float(c["combat_time"]) / 60.0)
                oos.append(float(c["oos_rate"]))
                acts.append(c.get("item_acts") or [])
                paired_outcomes.append(c.get("outcomes") or [])
            groups.append({
                "state": st,
                "boards": boards,
                "wr": np.array(wrs, dtype=np.float32),
                "margin": np.array(margins, dtype=np.float32),
                "ctime": np.array(ctimes, dtype=np.float32),
                "oos": np.array(oos, dtype=np.float32),
                "acts": acts,
                "paired_outcomes": paired_outcomes if all(paired_outcomes) else None,
            })
            if limit > 0 and len(groups) >= limit:
                break
    return groups


@torch.no_grad()
def evaluate_gate2(
    model: PlacementValueNet,
    groups: Sequence[dict],
    cat: SemanticCatalog,
    device: torch.device,
    *,
    batch_states: int = 16,
) -> dict:
    """Measure exact within-state Spearman, Top-1/Top-8 regret, pairwise concordance, and WR RMSE."""
    model.eval()
    spearmans = []
    regrets = []
    top8_regrets = []
    oracle_vs_ref = []
    model_vs_ref = []
    conc5_ok = 0
    conc5_tot = 0
    conc10_ok = 0
    conc10_tot = 0
    sq_err = 0.0
    n_obs = 0
    spearmans_comp = []

    for i in range(0, len(groups), batch_states):
        sub = groups[i : i + batch_states]
        flat_boards = []
        counts = []
        for g in sub:
            flat_boards.extend(g["boards"])
            counts.append(len(g["boards"]))
        batch = collate_compiled_boards(flat_boards, cat, device=device)
        scores, _, _, _ = model(batch)
        scores_np = scores.detach().cpu().numpy()
        probs_np = 1.0 / (1.0 + np.exp(-np.clip(scores_np, -12.0, 12.0)))

        off = 0
        for g, k in zip(sub, counts):
            pred = scores_np[off : off + k]
            prob = probs_np[off : off + k]
            off += k
            y = g["wr"]
            y_comp = y + 0.15 * np.clip(g["margin"], -1.0, 1.0)
            sq_err += float(np.sum((prob - y) ** 2))
            n_obs += k

            best_y = float(np.max(y))
            pick_idx = int(np.argmax(pred))
            top8_indices = np.argsort(-pred, kind="stable")[:8]
            top8_regrets.append((best_y - float(np.max(y[top8_indices]))) * 100.0)
            regrets.append((best_y - float(y[pick_idx])) * 100.0)  # percentage points

            oracle_vs_ref.append((best_y - float(y[0])) * 100.0)
            model_vs_ref.append((float(y[pick_idx]) - float(y[0])) * 100.0)

            sp = _spearman(pred, y)
            if not math.isnan(sp):
                spearmans.append(sp)
            spc = _spearman(pred, y_comp)
            if not math.isnan(spc):
                spearmans_comp.append(spc)

            for a in range(k):
                for b in range(a + 1, k):
                    dy = float(y[a] - y[b])
                    if abs(dy) >= 0.05:
                        conc5_tot += 1
                        if (pred[a] - pred[b]) * dy > 0:
                            conc5_ok += 1
                    if abs(dy) >= 0.10:
                        conc10_tot += 1
                        if (pred[a] - pred[b]) * dy > 0:
                            conc10_ok += 1

    return {
        "n_states": len(groups),
        "n_valid_spearman": len(spearmans),
        "mean_spearman": float(np.mean(spearmans)) if spearmans else 0.0,
        "mean_spearman_comp": float(np.mean(spearmans_comp)) if spearmans_comp else 0.0,
        "median_spearman": float(np.median(spearmans)) if spearmans else 0.0,
        "top_k_regret_pp": float(np.mean(regrets)) if regrets else 0.0,
        "top8_regret_pp": float(np.mean(top8_regrets)) if top8_regrets else 0.0,
        "model_minus_ref_pp": float(np.mean(model_vs_ref)) if model_vs_ref else 0.0,
        "oracle_minus_ref_pp": float(np.mean(oracle_vs_ref)) if oracle_vs_ref else 0.0,
        "pair_concordance_5pp": float(conc5_ok / max(1, conc5_tot)),
        "pair_concordance_10pp": float(conc10_ok / max(1, conc10_tot)),
        "wr_rmse": float(math.sqrt(sq_err / max(1, n_obs))),
    }


def _group_loss(
    model: PlacementValueNet,
    sub: Sequence[dict],
    cat: SemanticCatalog,
    device: torch.device,
) -> Tuple[torch.Tensor, dict]:
    flat_boards = []
    flat_acts = []
    counts = []
    ys = []
    aux_targets = []
    for g in sub:
        flat_boards.extend(g["boards"])
        flat_acts.extend(g["acts"])
        k = len(g["boards"])
        counts.append(k)
        ys.append(torch.from_numpy(g["wr"]))
        aux_t = np.stack([g["margin"], g["ctime"], g["oos"]], axis=-1)
        aux_targets.append(torch.from_numpy(aux_t))

    batch = collate_compiled_boards(flat_boards, cat, item_acts=flat_acts, device=device)
    scores, aux_pred, act_pred, _ = model(batch)

    y_all = torch.cat(ys).to(device)
    aux_all = torch.cat(aux_targets).to(device)

    # 1. Calibrated probability MSE / Huber
    prob_pred = torch.sigmoid(scores)
    loss_cal = F.smooth_l1_loss(prob_pred, y_all, beta=0.05)

    # 2. Dense auxiliary prediction (hp_margin, combat_time, oos_rate)
    loss_aux = F.smooth_l1_loss(aux_pred, aux_all, beta=0.1)

    # 3. Per-item activation supervision
    am = batch["act_mask"]
    if am.any():
        loss_act = F.smooth_l1_loss(act_pred[am], batch["act_target"][am], beta=0.2)
    else:
        loss_act = torch.zeros((), device=device)

    # 4. Within-state pairwise ranking + ListNet top-candidate selection loss
    loss_rank = torch.zeros((), device=device)
    loss_list = torch.zeros((), device=device)
    off = 0
    for group, k in zip(sub, counts, strict=True):
        s_k = scores[off : off + k]
        y_k = y_all[off : off + k]
        m_k = aux_all[off : off + k, 0]  # hp margin breaks win-rate ties smoothly!
        # Combined composite target for crisp tie-breaking inside each inventory
        comp_y = y_k + 0.22 * torch.clamp(m_k, -1.0, 1.0)
        off += k

        paired = group.get("paired_outcomes")
        if paired is not None:
            common_count = min(map(len, paired))
            common = np.array([outcomes[:common_count] for outcomes in paired], dtype=np.float32)
            comp_y = torch.as_tensor(common.mean(axis=1), device=device)
            delta = np.zeros((k, k), dtype=np.float32)
            confidence = np.zeros_like(delta)
            for a in range(k):
                for b in range(a + 1, k):
                    n = min(len(paired[a]), len(paired[b]))
                    differences = np.asarray(paired[a][:n], dtype=np.float32) - paired[b][:n]
                    mean = float(differences.mean())
                    stderr = float(differences.std(ddof=1) / math.sqrt(n)) if n > 1 else 1.0
                    delta[a, b], delta[b, a] = mean, -mean
                    confidence[a, b] = confidence[b, a] = abs(mean) / (abs(mean) + stderr + 1e-6)
            diff_y = torch.as_tensor(delta, device=device)
            pair_weight = torch.as_tensor(confidence, device=device)
        else:
            diff_y = comp_y.unsqueeze(1) - comp_y.unsqueeze(0)
            pair_weight = torch.ones_like(diff_y)
        diff_s = s_k.unsqueeze(1) - s_k.unsqueeze(0)
        pos_mask = diff_y > 0.02
        if pos_mask.any():
            weights = torch.clamp(diff_y[pos_mask], max=0.65) * pair_weight[pos_mask]
            pair_l = F.softplus(-diff_s[pos_mask] * 1.6) * weights
            loss_rank = loss_rank + pair_l.mean()

        target_dist = F.softmax(comp_y / 0.08, dim=0)
        log_pred_dist = F.log_softmax(s_k, dim=0)
        loss_list = loss_list - (target_dist * log_pred_dist).sum()

    inv_g = 1.0 / max(1, len(counts))
    loss_rank = loss_rank * inv_g
    loss_list = loss_list * inv_g

    total = 1.5 * loss_rank + 0.45 * loss_list + 0.12 * loss_cal + 0.15 * loss_aux + 0.12 * loss_act
    stats = {
        "loss": float(total.item()),
        "rank": float(loss_rank.item()),
        "list": float(loss_list.item()),
        "cal": float(loss_cal.item()),
    }
    return total, stats


def train_surrogate(
    *,
    train_path: Union[Path, Sequence[Path]],
    val_path: Path,
    val_late_path: Optional[Path] = None,
    epochs: int = 25,
    batch_states: int = 8,
    lr: float = 4e-4,
    weight_decay: float = 8e-3,
    seed: int = 42,
    init_ckpt: Optional[Path] = None,
    out_ckpt: Optional[Path] = None,
    use_gem_context: bool = True,
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    device = pick_device()
    cat = get_catalog()

    t0 = time.perf_counter()
    train_paths = [train_path] if isinstance(train_path, (Path, str)) else list(train_path)
    train_groups: List[dict] = []
    for tp in train_paths:
        train_groups.extend(load_cf_groups(Path(tp), cat))
    val_groups = load_cf_groups(val_path, cat)
    val_late_groups = load_cf_groups(val_late_path, cat) if (val_late_path is not None and val_late_path.exists()) else []
    print(
        f"Loaded {len(train_groups)} train groups ({len(train_paths)} files), "
        f"{len(val_groups)} val groups, {len(val_late_groups)} late-val groups in {time.perf_counter()-t0:.1f}s on {device}"
    )

    d_model, n_heads, n_layers, cnn_ch = 192, 6, 4, 64
    model = PlacementValueNet(
        cat.n_items, d_model=d_model, n_heads=n_heads, n_layers=n_layers, cnn_ch=cnn_ch, dropout=0.22,
        use_gem_context=use_gem_context, edge_drop_p=0.10,
    ).to(device)
    if init_ckpt and init_ckpt.exists():
        payload = torch.load(init_ckpt, map_location=device, weights_only=False)
        if (
            int(payload.get("d_model", 0)) == d_model
            and int(payload.get("n_heads", 0)) == n_heads
            and int(payload.get("n_layers", 0)) == n_layers
            and int(payload.get("cnn_ch", 0)) == cnn_ch
            and int(payload.get("d_item_feat", 0)) == D_ITEM_FEAT
            and int(payload.get("d_node_meta", 0)) == D_NODE_META
            and int(payload.get("d_edge_feat", 0)) == D_EDGE_FEAT
            and int(payload.get("c_spatial", 0)) == C_SPATIAL
            and int(payload.get("d_global", 0)) == D_GLOBAL
        ):
            state = dict(payload["model_state"])
            if use_gem_context and model.gem_projection is not None:
                state.setdefault("gem_projection.weight", model.gem_projection.weight)
            model.load_state_dict(state)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_ckpt or (CKPT_DIR / "surrogate_v4_best.pt")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_score = -1e9
    best_metrics = {}
    if init_ckpt and init_ckpt.exists() and (ckpt_path.resolve() == init_ckpt.resolve()):
        prev = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        if int(prev.get("d_item_feat", 0)) == D_ITEM_FEAT and int(prev.get("d_node_meta", 0)) == D_NODE_META:
            pm = prev.get("val_metrics") or {}
            if "mean_spearman" in pm and "top_k_regret_pp" in pm:
                base_obj = float(pm["mean_spearman"]) - 0.04 * float(pm["top_k_regret_pp"])
                if val_late_groups and "late_spearman" in pm and "late_top_k_regret_pp" in pm:
                    late_obj = float(pm["late_spearman"]) - 0.04 * float(pm["late_top_k_regret_pp"])
                    best_score = 0.55 * base_obj + 0.45 * late_obj
                else:
                    best_score = base_obj
                best_metrics = dict(pm)

    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(train_groups)
        ep_losses = []
        t_ep = time.perf_counter()
        for i in range(0, len(train_groups), batch_states):
            sub = train_groups[i : i + batch_states]
            opt.zero_grad(set_to_none=True)
            loss, st = _group_loss(model, sub, cat, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_losses.append(st["loss"])
        sched.step()

        metrics = evaluate_gate2(model, val_groups, cat, device)
        late_metrics = evaluate_gate2(model, val_late_groups, cat, device) if val_late_groups else None
        # Selection score balances Gate-2 validation and late-round + gem validation when available
        gate_obj = metrics["mean_spearman"] - 0.04 * metrics["top_k_regret_pp"]
        if late_metrics is not None:
            late_obj = late_metrics["mean_spearman"] - 0.04 * late_metrics["top_k_regret_pp"]
            gate_obj = 0.55 * gate_obj + 0.45 * late_obj
            metrics["late_spearman"] = late_metrics["mean_spearman"]
            metrics["late_top_k_regret_pp"] = late_metrics["top_k_regret_pp"]
            metrics["late_conc5"] = late_metrics["pair_concordance_5pp"]
        if gate_obj > best_score:
            best_score = gate_obj
            best_metrics = dict(metrics)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "n_items": cat.n_items,
                    "d_model": d_model,
                    "n_heads": n_heads,
                    "n_layers": n_layers,
                    "cnn_ch": cnn_ch,
                    "d_item_feat": D_ITEM_FEAT,
                    "d_node_meta": D_NODE_META,
                    "d_edge_feat": D_EDGE_FEAT,
                    "c_spatial": C_SPATIAL,
                    "d_global": D_GLOBAL,
                    "val_metrics": best_metrics,
                    "epoch": ep,
                    "use_gem_context": use_gem_context,
                },
                ckpt_path,
            )

        late_msg = (
            f" | late_sp={late_metrics['mean_spearman']:.4f} late_reg={late_metrics['top_k_regret_pp']:.2f}pp late_c5={late_metrics['pair_concordance_5pp']:.3f}"
            if late_metrics is not None
            else ""
        )
        print(
            f"[ep {ep:02d}/{epochs}] loss={np.mean(ep_losses):.4f} ({time.perf_counter()-t_ep:.1f}s) | "
            f"val_spearman={metrics['mean_spearman']:.4f} (comp={metrics['mean_spearman_comp']:.4f}) | "
            f"top_k_regret={metrics['top_k_regret_pp']:.2f}pp | "
            f"conc5={metrics['pair_concordance_5pp']:.3f} conc10={metrics['pair_concordance_10pp']:.3f} | "
            f"model-ref={metrics['model_minus_ref_pp']:+.2f}pp{late_msg}"
        )

    print("BEST GATE-2 METRICS:", json.dumps(best_metrics, indent=2))
    return ckpt_path


def load_surrogate(ckpt_path: Optional[Path] = None, device: Optional[torch.device] = None) -> Tuple[Optional[PlacementValueNet], torch.device]:
    cat = get_catalog()
    dev = device or pick_device()
    path = ckpt_path
    if path is None:
        v4_p = CKPT_DIR / "surrogate_v4_best.pt"
        v3_p = CKPT_DIR / "surrogate_v3_best.pt"
        path = v4_p if v4_p.exists() else (v3_p if v3_p.exists() else (CKPT_DIR / "surrogate_v2_best.pt"))
    if not path.exists():
        return None, dev
    payload = torch.load(path, map_location=dev, weights_only=False)
    if (
        int(payload.get("d_item_feat", 100)) != D_ITEM_FEAT
        or int(payload.get("d_node_meta", 16)) != D_NODE_META
        or int(payload.get("d_edge_feat", 8)) != D_EDGE_FEAT
        or int(payload.get("c_spatial", 24)) != C_SPATIAL
        or int(payload.get("d_global", 38)) != D_GLOBAL
    ):
        print(f"[surrogate] Skipping incompatible legacy checkpoint {path.name}; using v4 semantic heuristic.", flush=True)
        return None, dev
    model = PlacementValueNet(
        n_catalog_items=int(payload.get("n_items", cat.n_items)),
        d_model=int(payload.get("d_model", 192)),
        n_heads=int(payload.get("n_heads", 6)),
        n_layers=int(payload.get("n_layers", 4)),
        cnn_ch=int(payload.get("cnn_ch", 64)),
        dropout=0.0,
        use_gem_context=bool(payload.get("use_gem_context")),
        edge_drop_p=0.0,
    ).to(dev)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, dev


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=str, default=str(ROOT / "output/backpack_v2/datasets/train_cf_v3.jsonl"))
    ap.add_argument("--val", type=Path, default=ROOT / "output/backpack_v2/datasets/val_gate2_cf_v3.jsonl")
    ap.add_argument("--val-late", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--init", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-states", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    if args.eval_only:
        cat = get_catalog()
        model, dev = load_surrogate()
        val_groups = load_cf_groups(args.val, cat)
        print(json.dumps(evaluate_gate2(model, val_groups, cat, dev), indent=2))
        return 0

    train_paths = [Path(p.strip()) for p in args.train.split(",") if p.strip()]
    train_surrogate(
        train_path=train_paths,
        val_path=args.val,
        val_late_path=args.val_late,
        epochs=args.epochs,
        batch_states=args.batch_states,
        lr=args.lr,
        init_ckpt=args.init,
        out_ckpt=args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
