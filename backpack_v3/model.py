"""BoardTransformerV5: Zero-hardcoding bf16-native Graph Transformer + 7x9 Spatial CNN Surrogate.

Key design choices for maximum generalization and autonomous mechanic discovery:
- Purely universal runtime/geometric inputs (zero hardcoded item names or archetype features).
- Slot-ordered gem encoder (preserves socket slot 0..3 ordering and empty slots).
- 6-layer Pre-LN Edge-Biased Full Graph Transformer + GINE degree-preserving sum branch.
- Global context FiLM conditioning (round, class, HP, stamina, regen).
- Multi-head value ensemble (mean + epistemic std), combat telemetry heads, and per-item activation head.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backpack_v3 import COLS, OUTPUT_V3_DIR, ROWS
from backpack_v3.catalog import (
    C_SPATIAL,
    D_EDGE_FEAT,
    D_GLOBAL,
    D_ITEM_FEAT,
    D_NODE_META,
    MAX_GEM_SLOTS,
    N_EDGE_TYPES,
    UniversalCatalogV3,
    collate_boards_v3,
    get_catalog_v3,
)

CKPT_V3_DIR = OUTPUT_V3_DIR / "checkpoints"


class _ResBlock2d(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _EdgeGraphTransformerBlock(nn.Module):
    """Full-graph Multi-Head Self-Attention with typed edge bias + degree-preserving GINE sum branch."""

    def __init__(self, d_model: int, n_heads: int, d_edge_feat: int = D_EDGE_FEAT, dropout: float = 0.12):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        # Edge bias for attention logits (N_EDGE_TYPES=14 directed types + continuous edge features)
        self.edge_type_emb = nn.Embedding(N_EDGE_TYPES, n_heads)
        self.edge_mlp = nn.Sequential(
            nn.Linear(d_edge_feat, 48),
            nn.GELU(),
            nn.Linear(48, n_heads),
        )

        # GINE sum-aggregation branch (exact stacking/degree awareness!)
        self.sum_node_proj = nn.Linear(d_model, d_model)
        self.sum_edge_emb = nn.Embedding(N_EDGE_TYPES, d_model)
        self.sum_edge_mlp = nn.Linear(d_edge_feat, d_model)
        self.sum_norm = nn.LayerNorm(d_model)
        self.sum_gate = nn.Parameter(torch.tensor(0.35))

        # SwiGLU-style FFN
        self.norm2 = nn.LayerNorm(d_model)
        d_ff = int(d_model * 2.5)
        self.ff_w12 = nn.Linear(d_model, d_ff * 2)
        self.ff_w3 = nn.Linear(d_ff, d_model)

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
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.d_head))  # (B, H, N, N)

        if e_batch.numel() > 0:
            eb = (self.edge_type_emb(e_type) + self.edge_mlp(e_feat)).to(logits.dtype)  # bf16-safe!
            bias = torch.zeros((bsz, n_max, n_max, self.n_heads), dtype=logits.dtype, device=logits.device)
            bias.index_put_((e_batch, e_dst, e_src), eb, accumulate=True)
            logits = logits + bias.permute(0, 3, 1, 2)

        key_mask = node_mask[:, None, None, :]
        logits = logits.masked_fill(~key_mask, -1e4)
        attn = self.drop(F.softmax(logits, dim=-1))
        agg = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_max, self.d_model)

        sum_agg = torch.zeros_like(x)
        if e_batch.numel() > 0:
            src_h = h[e_batch, e_src]
            e_msg = F.gelu(
                self.sum_node_proj(src_h)
                + self.sum_edge_emb(e_type).to(src_h.dtype)
                + self.sum_edge_mlp(e_feat).to(src_h.dtype)
            ).to(sum_agg.dtype)
            flat_dst = e_batch * n_max + e_dst
            sum_flat = sum_agg.view(bsz * n_max, self.d_model)
            sum_flat.index_add_(0, flat_dst, e_msg)
            sum_agg = self.sum_norm(sum_flat.view(bsz, n_max, self.d_model))

        x = x + self.drop(self.out_proj(agg) + self.sum_gate * sum_agg)

        h2 = self.norm2(x)
        a, b = self.ff_w12(h2).chunk(2, dim=-1)
        x = x + self.drop(self.ff_w3(F.silu(a) * b))
        return x * node_mask.unsqueeze(-1).to(x.dtype)


class BoardTransformerV5(nn.Module):
    """Universal multi-task value, telemetry, and per-item activation/blame Transformer."""

    def __init__(
        self,
        n_catalog_items: int,
        d_model: int = 320,
        n_heads: int = 8,
        n_layers: int = 6,
        cnn_ch: int = 96,
        n_ensemble: int = 4,
        d_edge_feat: int = D_EDGE_FEAT,
        dropout: float = 0.15,
        edge_drop_p: float = 0.08,
    ):
        super().__init__()
        self.n_catalog_items = n_catalog_items
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.cnn_ch = cnn_ch
        self.n_ensemble = n_ensemble
        self.d_edge_feat = int(d_edge_feat)
        self.edge_drop_p = float(edge_drop_p)

        # 1. 7x9 Spatial ResNet trunk
        self.spatial_in = nn.Conv2d(C_SPATIAL, cnn_ch, 3, padding=1, bias=False)
        self.spatial_blocks = nn.Sequential(
            _ResBlock2d(cnn_ch),
            _ResBlock2d(cnn_ch),
            _ResBlock2d(cnn_ch),
            _ResBlock2d(cnn_ch),
        )
        self.spatial_norm = nn.GroupNorm(8, cnn_ch)
        self.spatial_global_proj = nn.Linear(cnn_ch * 2, d_model)

        # 2. Item + Slot-Ordered Gem Encoder (regularized ID emb + full physics vector)
        d_id = 48
        self.item_emb = nn.Embedding(n_catalog_items, d_id)
        self.emb_drop = nn.Dropout(min(0.4, dropout + 0.15))

        d_gem_slot = 24
        self.gem_slot_emb = nn.Embedding(n_catalog_items + 1, d_gem_slot, padding_idx=0)
        self.slot_pos_emb = nn.Parameter(torch.randn(MAX_GEM_SLOTS, d_gem_slot) * 0.02)
        self.gem_slot_proj = nn.Sequential(
            nn.Linear(MAX_GEM_SLOTS * d_gem_slot + D_ITEM_FEAT, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )

        node_in_dim = d_id + D_ITEM_FEAT + 96 + cnn_ch + D_NODE_META
        self.node_in = nn.Sequential(
            nn.Linear(node_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        # 3. Global Context Encoder + FiLM modulation
        self.global_enc = nn.Sequential(
            nn.Linear(D_GLOBAL, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.film_proj = nn.Linear(d_model, d_model * 2)

        # 4. Graph Transformer Layers
        self.layers = nn.ModuleList(
            [_EdgeGraphTransformerBlock(d_model, n_heads, d_edge_feat=self.d_edge_feat, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # 5. Multi-Scale Readout (Attention Pool + Mean + Max + Spatial + Global)
        self.attn_pool_q = nn.Linear(d_model, 4)  # 4 learned readout queries
        readout_dim = d_model * 4 + d_model + d_model + d_model + d_model  # 4 attn + mean + max + spatial + global = 8*d

        # Ensemble value heads (gives mean value + epistemic uncertainty std!)
        self.value_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(readout_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )
            for _ in range(n_ensemble)
        ])

        # Auxiliary combat telemetry head: [hp_margin, log1p(combat_time), log1p(oos_rate)]
        self.aux_head = nn.Sequential(
            nn.Linear(readout_dim, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )

        # Per-node activation prediction head: predicts log1p(item_activations)
        self.node_act_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # Spatial CNN branch
        sp = F.gelu(self.spatial_norm(self.spatial_blocks(self.spatial_in(batch["spatial"]))))  # (B, C, 7, 9)
        bsz = sp.shape[0]
        sp_flat = sp.view(bsz, self.cnn_ch, ROWS * COLS).transpose(1, 2)  # (B, 63, C)
        node_sp = torch.bmm(batch["occ_weights"].to(sp_flat.dtype), sp_flat)  # (B, N, C)
        sp_pool = torch.cat([sp.mean(dim=(2, 3)), sp.amax(dim=(2, 3))], dim=-1)
        sp_glob = self.spatial_global_proj(sp_pool)  # (B, D)

        # Slot-ordered gem encoding
        g_emb = self.gem_slot_emb(batch["gem_slots"]) + self.slot_pos_emb.view(1, 1, MAX_GEM_SLOTS, -1)
        g_flat = g_emb.view(bsz, batch["item_idx"].shape[1], -1)
        gem_enc = self.gem_slot_proj(torch.cat([g_flat, batch["gem_feat"].to(g_flat.dtype)], dim=-1))

        # Node input fusion
        id_emb = self.emb_drop(self.item_emb(batch["item_idx"]))
        node_raw = torch.cat([
            id_emb,
            batch["item_feat"].to(id_emb.dtype),
            gem_enc.to(id_emb.dtype),
            node_sp.to(id_emb.dtype),
            batch["node_meta"].to(id_emb.dtype),
        ], dim=-1)
        x = self.node_in(node_raw)

        # Global FiLM conditioning
        g_emb_glob = self.global_enc(batch["global_feat"].to(x.dtype))
        gamma, beta = self.film_proj(g_emb_glob).chunk(2, dim=-1)
        x = x * (1.0 + 0.1 * gamma.unsqueeze(1)) + 0.1 * beta.unsqueeze(1)

        node_mask = batch["node_mask"]
        x = x * node_mask.unsqueeze(-1).to(x.dtype)

        e_batch = batch["e_batch"]
        e_src = batch["e_src"]
        e_dst = batch["e_dst"]
        e_type = batch["e_type"]
        e_feat = batch["e_feat"]
        if e_feat.shape[1] != self.d_edge_feat:
            e_feat = e_feat[:, : self.d_edge_feat]

        if self.training and self.edge_drop_p > 0.0 and e_batch.numel() > 0:
            keep = torch.rand(e_batch.shape[0], device=e_batch.device) > self.edge_drop_p
            e_batch, e_src, e_dst, e_type, e_feat = e_batch[keep], e_src[keep], e_dst[keep], e_type[keep], e_feat[keep]

        for layer in self.layers:
            x = layer(x, node_mask, e_batch, e_src, e_dst, e_type, e_feat)
        x = self.final_norm(x) * node_mask.unsqueeze(-1).to(x.dtype)

        # Multi-scale readout
        mask_f = node_mask.unsqueeze(-1).to(x.dtype)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        mean_pool = x.sum(dim=1) / denom
        max_pool = x.masked_fill(~node_mask.unsqueeze(-1), -1e4).amax(dim=1)

        att_logits = self.attn_pool_q(x).masked_fill(~node_mask.unsqueeze(-1), -1e4)  # (B, N, 4)
        att_w = F.softmax(att_logits, dim=1)  # (B, N, 4)
        attn_pool = torch.bmm(att_w.transpose(1, 2), x).reshape(bsz, -1)  # (B, 4*D)

        readout = torch.cat([attn_pool, mean_pool, max_pool, sp_glob.to(x.dtype), g_emb_glob.to(x.dtype)], dim=-1)

        # Ensemble predictions
        ens_scores = torch.cat([head(readout) for head in self.value_heads], dim=-1)  # (B, n_ensemble)
        mean_score = ens_scores.mean(dim=-1)  # (B,)
        std_score = ens_scores.std(dim=-1)    # (B,)

        aux_pred = self.aux_head(readout)     # (B, 3)

        # Per-node activation prediction (conditioned on global readout summary)
        node_ctx = torch.cat([x, g_emb_glob.unsqueeze(1).expand_as(x)], dim=-1)
        act_pred = self.node_act_head(node_ctx).squeeze(-1)  # (B, N)

        return {
            "score": mean_score,
            "score_std": std_score,
            "ens_scores": ens_scores,
            "aux": aux_pred,
            "acts": act_pred,
        }


def save_v5_checkpoint(
    model: BoardTransformerV5,
    path: Path,
    *,
    meta: Optional[dict] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "BoardTransformerV5",
        "model_state": model.state_dict(),
        "config": {
            "n_catalog_items": model.n_catalog_items,
            "d_model": model.d_model,
            "n_heads": model.n_heads,
            "n_layers": model.n_layers,
            "cnn_ch": model.cnn_ch,
            "n_ensemble": model.n_ensemble,
            "d_edge_feat": model.d_edge_feat,
        },
        "dims": {
            "d_item_feat": D_ITEM_FEAT,
            "d_node_meta": D_NODE_META,
            "d_edge_feat": model.d_edge_feat,
            "c_spatial": C_SPATIAL,
            "d_global": D_GLOBAL,
            "n_edge_types": N_EDGE_TYPES,
        },
        "meta": meta or {},
    }
    torch.save(payload, path)


def load_v5_checkpoint(
    path: Path,
    device: Optional[torch.device] = None,
) -> Tuple[BoardTransformerV5, torch.device, dict]:
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    payload = torch.load(path, map_location=dev, weights_only=False)
    cfg = payload["config"]
    dims = payload.get("dims") or {}
    d_ef = int(cfg.get("d_edge_feat", dims.get("d_edge_feat", 12)))
    model = BoardTransformerV5(
        n_catalog_items=int(cfg["n_catalog_items"]),
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]),
        cnn_ch=int(cfg["cnn_ch"]),
        n_ensemble=int(cfg.get("n_ensemble", 4)),
        d_edge_feat=d_ef,
        dropout=0.0,
        edge_drop_p=0.0,
    ).to(dev)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, dev, payload.get("meta", {})


class V5SurrogateScorer:
    """Fast GPU bf16 batched board scorer (+ optional multi-checkpoint ensemble!) & vectorized blame extractor."""

    def __init__(
        self,
        model: BoardTransformerV5,
        device: torch.device,
        cat: Optional[UniversalCatalogV3] = None,
        *,
        extra_models: Sequence[Tuple[BoardTransformerV5, float]] = (),
        primary_weight: float = 1.0,
        uncertainty_bonus: float = 0.0,
        use_bf16: bool = True,
    ):
        self.model = model
        self.models: List[Tuple[BoardTransformerV5, float]] = [(model, float(primary_weight))] + [
            (m, float(w)) for m, w in extra_models
        ]
        tot_w = sum(w for _, w in self.models) or 1.0
        self.models = [(m, w / tot_w) for m, w in self.models]
        self.device = device
        self.cat = cat or get_catalog_v3()
        self.uncertainty_bonus = float(uncertainty_bonus)
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        self._cat_cd = np.array([sp.cd for sp in self.cat.specs], dtype=np.float32)

    @classmethod
    def from_checkpoints(
        cls,
        paths: Sequence[Path],
        *,
        device: Optional[torch.device] = None,
        cat: Optional[UniversalCatalogV3] = None,
        uncertainty_bonus: float = 0.0,
    ) -> "V5SurrogateScorer":
        assert len(paths) >= 1
        # Later checkpoints (more DAgger rounds) get higher weight cleanly: e.g. 2 ckpts -> [0.30, 0.70]
        loaded = []
        dev = device
        for p in paths:
            m, dev, _ = load_v5_checkpoint(p, device=dev)
            loaded.append(m)
        if len(loaded) == 1:
            return cls(loaded[0], dev, cat, uncertainty_bonus=uncertainty_bonus)
        if len(loaded) == 2:
            weights = [0.30, 0.70]
        else:
            raw = [1.5 ** i for i in range(len(loaded))]
            s = sum(raw)
            weights = [r / s for r in raw]
        return cls(
            loaded[-1],
            dev,
            cat,
            extra_models=list(zip(loaded[:-1], weights[:-1])),
            primary_weight=weights[-1],
            uncertainty_bonus=uncertainty_bonus,
        )

    @torch.inference_mode()
    def __call__(self, boards: Sequence[dict]) -> Tuple[np.ndarray, Optional[List[np.ndarray]]]:
        if not boards:
            return np.zeros(0, dtype=np.float32), []
        compiled = [self.cat.compile_board(b) for b in boards]
        batch = collate_boards_v3(compiled, self.cat, device=self.device)
        scores_acc = None
        acts_acc = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            for m, w in self.models:
                out = m(batch)
                sc = out["score"].float()
                if self.uncertainty_bonus != 0.0:
                    sc = sc + self.uncertainty_bonus * out["score_std"].float()
                ac = out["acts"].float()
                if scores_acc is None:
                    scores_acc = sc * w
                    acts_acc = ac * w
                else:
                    scores_acc = scores_acc + sc * w
                    acts_acc = acts_acc + ac * w
        scores_np = scores_acc.cpu().numpy()

        # Vectorized neural per-item blame (~0.3ms instead of 31ms Python loop!)
        acts_np = np.expm1(np.maximum(0.0, acts_acc.cpu().numpy()))
        cat_cd = self._cat_cd
        blames: List[np.ndarray] = []
        for bi, cb in enumerate(compiled):
            nb_idxs = np.nonzero((~cb.is_bag) & (~cb.in_storage))[0]
            if nb_idxs.size == 0:
                blames.append(np.zeros(0, dtype=np.float32))
                continue
            cds = cat_cd[cb.item_indices[nb_idxs]]
            has_cd = cds > 1e-6
            b_vec = np.ones(nb_idxs.size, dtype=np.float32)
            if has_cd.any():
                expected = np.maximum(1.0, 12.0 / np.maximum(0.5, cds[has_cd]))
                ratio = acts_np[bi, nb_idxs[has_cd]] / expected
                b_vec[has_cd] = np.clip(1.8 - ratio, 0.4, 2.5)
            blames.append(b_vec)
        return scores_np, blames

    @torch.inference_mode()
    def score_leave_one_out_batch(
        self,
        boards: Sequence[dict],
        *,
        chunk_size: int = 1024,
    ) -> Tuple[np.ndarray, List[Dict[str, float]]]:
        """Ultra-fast fully-vectorized GPU node-ablation marginal contribution ΔV_surr(item).

        Runs Spatial CNN + Gem/Node/Global encoders ONCE on the B base boards, then expands only the
        6 Graph Transformer layers across (B + sum_b M_b) rows with zero Python edge loops!
        """
        B = len(boards)
        if B == 0:
            return np.zeros(0, dtype=np.float32), []

        compiled = [self.cat.compile_board(b) for b in boards]
        placed_uids_per_board: List[List[str]] = []
        for b in boards:
            p_entries = [e for e in (b.get("items") or []) if not e.get("storage") and "at" in e]
            placed_uids_per_board.append([str(e.get("_shop_uid") or f"idx:{k}") for k, e in enumerate(p_entries)])

        base_batch = collate_boards_v3(compiled, self.cat, device=self.device)
        m = self.models[0][0]
        dev = self.device

        # Group rows contiguously per board: [base_0, ablat_0_0..ablat_0_m0, base_1, ...]
        src_board_idx: List[int] = []
        drop_node_idx: List[int] = []
        base_row_of_board: List[int] = []
        copies_per_board: List[int] = []
        ablat_meta: List[Tuple[int, int, str]] = []  # (row_idx, board_idx, uid)

        for bi, cb in enumerate(compiled):
            base_r = len(src_board_idx)
            base_row_of_board.append(base_r)
            src_board_idx.append(bi)
            drop_node_idx.append(-1)
            nb_nodes = np.nonzero((~cb.is_bag) & (~cb.in_storage))[0]
            uids = placed_uids_per_board[bi]
            cnt = 1
            for u in nb_nodes.tolist():
                if u < len(uids):
                    ablat_meta.append((len(src_board_idx), bi, uids[u]))
                    src_board_idx.append(bi)
                    drop_node_idx.append(int(u))
                    cnt += 1
            copies_per_board.append(cnt)

        total_rows = len(src_board_idx)
        scores_all = np.zeros(total_rows, dtype=np.float32)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            # 1. Run Spatial CNN + Gem + Node + Global FiLM ONCE on B base boards!
            sp = F.gelu(m.spatial_norm(m.spatial_blocks(m.spatial_in(base_batch["spatial"]))))
            sp_flat = sp.view(B, m.cnn_ch, ROWS * COLS).transpose(1, 2)
            node_sp = torch.bmm(base_batch["occ_weights"].to(sp_flat.dtype), sp_flat)
            sp_pool = torch.cat([sp.mean(dim=(2, 3)), sp.amax(dim=(2, 3))], dim=-1)
            sp_glob0 = m.spatial_global_proj(sp_pool)

            g_emb = m.gem_slot_emb(base_batch["gem_slots"]) + m.slot_pos_emb.view(1, 1, MAX_GEM_SLOTS, -1)
            g_flat = g_emb.view(B, base_batch["item_idx"].shape[1], -1)
            gem_enc = m.gem_slot_proj(torch.cat([g_flat, base_batch["gem_feat"].to(g_flat.dtype)], dim=-1))

            id_emb = m.item_emb(base_batch["item_idx"])
            node_raw = torch.cat([
                id_emb,
                base_batch["item_feat"].to(id_emb.dtype),
                gem_enc.to(id_emb.dtype),
                node_sp.to(id_emb.dtype),
                base_batch["node_meta"].to(id_emb.dtype),
            ], dim=-1)
            x0 = m.node_in(node_raw)
            g_emb0 = m.global_enc(base_batch["global_feat"].to(x0.dtype))
            gamma, beta = m.film_proj(g_emb0).chunk(2, dim=-1)
            x0 = x0 * (1.0 + 0.1 * gamma.unsqueeze(1)) + 0.1 * beta.unsqueeze(1)
            nm0 = base_batch["node_mask"]

            # 2. Vectorized GPU edge expansion across all total_rows (ZERO Python loops!)
            eb0 = base_batch["e_batch"]
            es0 = base_batch["e_src"]
            ed0 = base_batch["e_dst"]
            et0 = base_batch["e_type"]
            ef0 = base_batch["e_feat"]
            if ef0.shape[1] != m.d_edge_feat:
                ef0 = ef0[:, : m.d_edge_feat]

            src_b_t = torch.tensor(src_board_idx, dtype=torch.long, device=dev)
            drop_u_t = torch.tensor(drop_node_idx, dtype=torch.long, device=dev)
            cpb_t = torch.tensor(copies_per_board, dtype=torch.long, device=dev)
            row_start_t = torch.tensor(base_row_of_board, dtype=torch.long, device=dev)

            if eb0.numel() > 0:
                rep_c = cpb_t[eb0]  # (E,)
                E_exp = int(rep_c.sum().item())
                e_idx = torch.repeat_interleave(torch.arange(eb0.shape[0], device=dev), rep_c)
                # Vectorized local copy offset 0..rep_c[e]-1
                cum_rep = torch.cumsum(rep_c, dim=0)
                starts_per_e = cum_rep - rep_c
                local_cp = torch.arange(E_exp, device=dev) - starts_per_e[e_idx]
                exp_row = row_start_t[eb0[e_idx]] + local_cp
                exp_src = es0[e_idx]
                exp_dst = ed0[e_idx]
                exp_drop = drop_u_t[exp_row]
                keep = (exp_src != exp_drop) & (exp_dst != exp_drop)
                exp_row = exp_row[keep]
                exp_src = exp_src[keep]
                exp_dst = exp_dst[keep]
                exp_type = et0[e_idx[keep]]
                exp_feat = ef0[e_idx[keep]]
                # Sort by exp_row so chunk slicing is O(1) via searchsorted!
                ord_e = torch.argsort(exp_row)
                exp_row = exp_row[ord_e]
                exp_src = exp_src[ord_e]
                exp_dst = exp_dst[ord_e]
                exp_type = exp_type[ord_e]
                exp_feat = exp_feat[ord_e]
            else:
                exp_row = exp_src = exp_dst = exp_type = torch.zeros(0, dtype=torch.long, device=dev)
                exp_feat = torch.zeros((0, ef0.shape[1]), dtype=ef0.dtype, device=dev)

            # 3. Chunked Graph Transformer forward over expanded rows
            for c0 in range(0, total_rows, chunk_size):
                c1 = min(total_rows, c0 + chunk_size)
                sb_c = src_b_t[c0:c1]
                du_c = drop_u_t[c0:c1]
                x_c = x0[sb_c]
                nm_c = nm0[sb_c].clone()
                valid_drop = du_c >= 0
                if valid_drop.any():
                    nm_c[torch.nonzero(valid_drop, as_tuple=False).squeeze(-1), du_c[valid_drop]] = False
                x_c = x_c * nm_c.unsqueeze(-1).to(x_c.dtype)

                if exp_row.numel() > 0:
                    e_lo = int(torch.searchsorted(exp_row, c0, right=False).item())
                    e_hi = int(torch.searchsorted(exp_row, c1, right=False).item())
                    cb_e = exp_row[e_lo:e_hi] - c0
                    cs_e = exp_src[e_lo:e_hi]
                    cd_e = exp_dst[e_lo:e_hi]
                    ct_e = exp_type[e_lo:e_hi]
                    cf_e = exp_feat[e_lo:e_hi]
                else:
                    cb_e = cs_e = cd_e = ct_e = torch.zeros(0, dtype=torch.long, device=dev)
                    cf_e = torch.zeros((0, ef0.shape[1]), dtype=ef0.dtype, device=dev)

                for layer in m.layers:
                    x_c = layer(x_c, nm_c, cb_e, cs_e, cd_e, ct_e, cf_e)
                x_c = m.final_norm(x_c) * nm_c.unsqueeze(-1).to(x_c.dtype)

                mask_f = nm_c.unsqueeze(-1).to(x_c.dtype)
                mean_pool = x_c.sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
                max_pool = x_c.masked_fill(~nm_c.unsqueeze(-1), -1e4).amax(dim=1)
                att_w = F.softmax(m.attn_pool_q(x_c).masked_fill(~nm_c.unsqueeze(-1), -1e4), dim=1)
                attn_pool = torch.bmm(att_w.transpose(1, 2), x_c).reshape(c1 - c0, -1)
                readout = torch.cat([attn_pool, mean_pool, max_pool, sp_glob0[sb_c].to(x_c.dtype), g_emb0[sb_c].to(x_c.dtype)], dim=-1)
                ens = torch.cat([head(readout) for head in m.value_heads], dim=-1)
                scores_all[c0:c1] = ens.mean(dim=-1).float().cpu().numpy()

        # Return raw logit drop ΔV_logit (unsaturated even on 95%-WR boards; Pearson r=0.88 vs exact recompile!)
        base_scores = np.array([scores_all[r] for r in base_row_of_board], dtype=np.float32)
        delta_maps: List[Dict[str, float]] = [{} for _ in range(B)]
        for row_i, bi, uid in ablat_meta:
            delta_maps[bi][uid] = float(base_scores[bi] - scores_all[row_i])
        return base_scores, delta_maps
