"""RTX 5060 Ti 16GB bf16 trainer for BoardTransformerV5 with exact CRN paired ranking loss."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from backpack_v3.catalog import CompiledBoardV3, UniversalCatalogV3, collate_boards_v3, get_catalog_v3
from backpack_v3.model import BoardTransformerV5, CKPT_V3_DIR, load_v5_checkpoint, save_v5_checkpoint


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 1e-12 else float("nan")


def load_v3_groups(paths: Sequence[Path], cat: UniversalCatalogV3, *, limit: int = 0) -> List[dict]:
    """Load & compile JSONL counterfactual / DAgger groups once into RAM (with .pkl cache for 3s reload)."""
    import pickle

    groups: List[dict] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset file: {path}")
        cache_path = path.with_suffix(".compiled_v3_c16.pkl")
        if limit == 0 and cache_path.exists() and cache_path.stat().st_mtime >= path.stat().st_mtime:
            with cache_path.open("rb") as cf:
                groups.extend(pickle.load(cf))
            continue
        file_groups: List[dict] = []
        with path.open("r", encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                st = row["state"]
                cands = row["candidates"]
                if len(cands) < 2:
                    continue
                boards: List[CompiledBoardV3] = []
                wrs, margins, ctimes, oos = [], [], [], []
                acts = []
                outcomes_mat = []
                for c in cands:
                    full_b = {**st, "items": c["items"], "storage": c.get("storage") or []}
                    boards.append(cat.compile_board(full_b))
                    wrs.append(float(c["win_rate"]))
                    margins.append(float(c["hp_margin"]))
                    ctimes.append(math.log1p(max(0.0, float(c["combat_time"]))))
                    oos.append(math.log1p(max(0.0, float(c["oos_rate"]))))
                    acts.append(np.asarray(c["item_acts"], dtype=np.float32) if c.get("item_acts") is not None else None)
                    outcomes_mat.append(c.get("outcomes"))

                # Precompute exact CRN paired confidence matrix once at load time (zero per-step CPU overhead!)
                k = len(cands)
                wr_arr = np.asarray(wrs, dtype=np.float32)
                margin_arr = np.asarray(margins, dtype=np.float32)
                comp_y = wr_arr + 0.18 * np.clip(margin_arr, -1.0, 1.0)
                if all(o is not None and len(o) >= 8 for o in outcomes_mat):
                    m = min(len(o) for o in outcomes_mat)
                    mat = np.asarray([o[:m] for o in outcomes_mat], dtype=np.float32)  # (K, M)
                    diff = mat[:, None, :] - mat[None, :, :]
                    mean_d = diff.mean(axis=-1)
                    stderr_d = diff.std(axis=-1, ddof=1) / math.sqrt(m)
                    conf = np.abs(mean_d) / (np.abs(mean_d) + stderr_d + 1e-4)
                    m_diff = 0.15 * (np.clip(margin_arr[:, None], -1.0, 1.0) - np.clip(margin_arr[None, :], -1.0, 1.0))
                    pair_delta = mean_d + m_diff
                    pair_weight = np.where(np.abs(mean_d) > 1e-4, conf, 0.35)
                else:
                    pair_delta = comp_y[:, None] - comp_y[None, :]
                    pair_weight = np.ones((k, k), dtype=np.float32)

                file_groups.append({
                    "round": int(st.get("round") or 1),
                    "character": str(st.get("character") or "?"),
                    "boards": boards,
                    "wr": wr_arr,
                    "comp_y": comp_y,
                    "aux": np.stack([margin_arr, np.asarray(ctimes, dtype=np.float32), np.asarray(oos, dtype=np.float32)], axis=-1),
                    "acts": acts,
                    "pair_delta": pair_delta.astype(np.float32),
                    "pair_weight": pair_weight.astype(np.float32),
                })
                if limit > 0 and len(groups) + len(file_groups) >= limit:
                    groups.extend(file_groups)
                    return groups
        if limit == 0:
            try:
                with cache_path.open("wb") as cf:
                    pickle.dump(file_groups, cf, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:
                pass
        groups.extend(file_groups)
    return groups


@torch.inference_mode()
def evaluate_v5(
    model: BoardTransformerV5,
    groups: Sequence[dict],
    cat: UniversalCatalogV3,
    device: torch.device,
    *,
    batch_states: int = 16,
    use_bf16: bool = True,
) -> dict:
    model.eval()

    def _eval_subset(sub_groups: Sequence[dict]) -> dict:
        if not sub_groups:
            return {}
        spearmans, top1_reg, top4_reg, conc5_ok, conc5_tot, sq_err, n_obs = [], [], [], 0, 0, 0.0, 0
        for i in range(0, len(sub_groups), batch_states):
            chunk = sub_groups[i : i + batch_states]
            flat = [b for g in chunk for b in g["boards"]]
            counts = [len(g["boards"]) for g in chunk]
            batch = collate_boards_v3(flat, cat, device=device)
            if use_bf16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(batch)
            else:
                out = model(batch)
            scores = out["score"].float().cpu().numpy()
            probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -12.0, 12.0)))

            off = 0
            for g, k in zip(chunk, counts):
                sc = scores[off : off + k]
                pr = probs[off : off + k]
                off += k
                y = g["wr"]
                sq_err += float(np.sum((pr - y) ** 2))
                n_obs += k
                best_y = float(np.max(y))
                ord_idx = np.argsort(-sc, kind="stable")
                top1_reg.append((best_y - float(y[ord_idx[0]])) * 100.0)
                top4_reg.append((best_y - float(np.max(y[ord_idx[: min(4, k)]]))) * 100.0)
                sp = _spearman(sc, y)
                if not math.isnan(sp):
                    spearmans.append(sp)
                for a in range(k):
                    for b_i in range(a + 1, k):
                        dy = float(y[a] - y[b_i])
                        if abs(dy) >= 0.05:
                            conc5_tot += 1
                            if (sc[a] - sc[b_i]) * dy > 0:
                                conc5_ok += 1
        return {
            "n": len(sub_groups),
            "spearman": round(float(np.mean(spearmans)) if spearmans else 0.0, 4),
            "top1_regret_pp": round(float(np.mean(top1_reg)) if top1_reg else 0.0, 2),
            "top4_regret_pp": round(float(np.mean(top4_reg)) if top4_reg else 0.0, 2),
            "conc5": round(float(conc5_ok / max(1, conc5_tot)), 4),
            "wr_rmse": round(math.sqrt(sq_err / max(1, n_obs)), 4),
        }

    all_m = _eval_subset(groups)
    r16_m = _eval_subset([g for g in groups if g["round"] >= 16])
    return {"all": all_m, "r16_18": r16_m}


def _compute_batch_loss(
    model: BoardTransformerV5,
    sub: Sequence[dict],
    cat: UniversalCatalogV3,
    device: torch.device,
    *,
    use_bf16: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    flat_boards = [b for g in sub for b in g["boards"]]
    flat_acts = [a for g in sub for a in g["acts"]]
    counts = [len(g["boards"]) for g in sub]
    y_all = torch.from_numpy(np.concatenate([g["wr"] for g in sub])).to(device, non_blocking=True)
    aux_all = torch.from_numpy(np.concatenate([g["aux"] for g in sub], axis=0)).to(device, non_blocking=True)

    batch = collate_boards_v3(flat_boards, cat, item_acts=flat_acts, device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
        out = model(batch)

    # Compute losses in fp32 for crisp numerical stability
    scores = out["score"].float()
    ens_scores = out["ens_scores"].float()  # (B, E)
    aux_pred = out["aux"].float()
    act_pred = out["acts"].float()

    # 1. Calibrated win-rate probability loss across each ensemble head (with slight head bootstrap dropout)
    ens_probs = torch.sigmoid(ens_scores)
    loss_cal = F.smooth_l1_loss(ens_probs, y_all.unsqueeze(-1).expand_as(ens_probs), beta=0.05)

    # 2. Auxiliary combat telemetry loss (hp_margin, log1p(combat_time), log1p(oos_rate))
    loss_aux = F.smooth_l1_loss(aux_pred, aux_all, beta=0.10)

    # 3. Per-item activation supervision (teaches exact mechanics & feeds Neural Destroy!)
    am = batch["act_mask"]
    if am.any():
        loss_act = F.smooth_l1_loss(act_pred[am], batch["act_target"][am], beta=0.20)
    else:
        loss_act = torch.zeros((), device=device)

    # 4. Within-inventory CRN-confidence-weighted pairwise ranking + ListNet top-k recall loss
    loss_rank = torch.zeros((), device=device)
    loss_list = torch.zeros((), device=device)
    off = 0
    for g, k in zip(sub, counts):
        s_k = scores[off : off + k]
        ens_k = ens_scores[off : off + k]  # (K, E)
        off += k

        diff_y = torch.from_numpy(g["pair_delta"]).to(device, non_blocking=True)
        w_pair = torch.from_numpy(g["pair_weight"]).to(device, non_blocking=True)
        pos_mask = diff_y > 0.015
        if pos_mask.any():
            # Apply pairwise loss on each ensemble head so every head learns crisp ranking independently!
            diff_e = ens_k.unsqueeze(1) - ens_k.unsqueeze(0)  # (K, K, E)
            weights = (torch.clamp(diff_y[pos_mask], max=0.65) * w_pair[pos_mask]).unsqueeze(-1)
            pair_l = F.softplus(-diff_e[pos_mask] * 1.8) * weights
            loss_rank = loss_rank + pair_l.mean()

        comp_t = torch.from_numpy(g["comp_y"]).to(device, non_blocking=True)
        target_dist = F.softmax(comp_t / 0.06, dim=0)
        log_pred = F.log_softmax(s_k, dim=0)
        loss_list = loss_list - (target_dist * log_pred).sum()

    inv_g = 1.0 / max(1, len(counts))
    loss_rank = loss_rank * inv_g
    loss_list = loss_list * inv_g

    total = 1.6 * loss_rank + 0.45 * loss_list + 0.18 * loss_cal + 0.15 * loss_aux + 0.15 * loss_act
    return total, {
        "total": float(total.item()),
        "rank": float(loss_rank.item()),
        "list": float(loss_list.item()),
        "cal": float(loss_cal.item()),
        "act": float(loss_act.item()),
    }


def train_v5(
    train_paths: Sequence[Path],
    val_path: Path,
    out_ckpt: Path,
    *,
    init_ckpt: Optional[Path] = None,
    d_model: int = 320,
    n_heads: int = 8,
    n_layers: int = 6,
    cnn_ch: int = 96,
    n_ensemble: int = 4,
    epochs: int = 24,
    batch_states: int = 16,
    lr: float = 5e-4,
    weight_decay: float = 2e-2,
    dropout: float = 0.16,
    seed: int = 20261212,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cat = get_catalog_v3()

    t0 = time.perf_counter()
    train_groups = load_v3_groups(train_paths, cat)
    val_paths = [Path(p.strip()) for p in str(val_path).split(",") if p.strip()]
    val_groups = load_v3_groups(val_paths, cat)
    n_train_boards = sum(len(g["boards"]) for g in train_groups)
    n_val_boards = sum(len(g["boards"]) for g in val_groups)
    print(
        f"[train_v5] Loaded {len(train_groups)} train groups ({n_train_boards} boards) + "
        f"{len(val_groups)} val groups ({n_val_boards} boards) in {time.perf_counter()-t0:.1f}s on {device}",
        flush=True,
    )

    if init_ckpt is not None and init_ckpt.exists():
        model, _, _ = load_v5_checkpoint(init_ckpt, device=device)
        # Re-enable training dropout & edge drop for fine-tuning
        model.edge_drop_p = 0.08
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.15
        model.emb_drop.p = 0.30
        print(f"[train_v5] Warm-started from {init_ckpt}", flush=True)
    else:
        model = BoardTransformerV5(
            n_catalog_items=cat.n_items,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            cnn_ch=cnn_ch,
            n_ensemble=n_ensemble,
            dropout=dropout,
            edge_drop_p=0.10,
        ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train_v5] BoardTransformerV5 params: {n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup_ep = max(1, min(3, epochs // 8))

    def _lr_lambda(ep_idx: int) -> float:
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(warmup_ep)
        prog = float(ep_idx - warmup_ep) / max(1.0, float(epochs - warmup_ep))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    best_obj = -1e9
    best_metrics = {}
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(train_groups)
        ep_losses = []
        t_ep = time.perf_counter()
        for i in range(0, len(train_groups), batch_states):
            sub = train_groups[i : i + batch_states]
            opt.zero_grad(set_to_none=True)
            loss, st = _compute_batch_loss(model, sub, cat, device, use_bf16=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_losses.append(st["total"])
        sched.step()

        metrics = evaluate_v5(model, val_groups, cat, device, batch_states=batch_states, use_bf16=True)
        ma, ml = metrics["all"], metrics["r16_18"]
        # Selection objective prioritizes BOTH overall ranking AND R16-18 late-game Top-1 / Top-4 regret!
        obj_all = ma["spearman"] - 0.04 * ma["top1_regret_pp"] - 0.04 * ma["top4_regret_pp"]
        obj_r16 = (ml["spearman"] - 0.04 * ml["top1_regret_pp"] - 0.04 * ml["top4_regret_pp"]) if ml else obj_all
        obj = 0.45 * obj_all + 0.55 * obj_r16

        saved_mark = ""
        if obj > best_obj:
            best_obj = obj
            best_metrics = metrics
            save_v5_checkpoint(
                model,
                out_ckpt,
                meta={"epoch": ep, "val_metrics": metrics, "train_files": [str(p) for p in train_paths]},
            )
            saved_mark = " *BEST*"

        r16_str = (
            f"R16 sp={ml['spearman']:.4f} reg1={ml['top1_regret_pp']:.2f}pp reg4={ml['top4_regret_pp']:.2f}pp c5={ml['conc5']:.3f}"
            if ml
            else ""
        )
        print(
            f"[ep {ep:02d}/{epochs}] loss={np.mean(ep_losses):.4f} ({time.perf_counter()-t_ep:.1f}s) | "
            f"ALL sp={ma['spearman']:.4f} reg1={ma['top1_regret_pp']:.2f}pp reg4={ma['top4_regret_pp']:.2f}pp c5={ma['conc5']:.3f} | "
            f"{r16_str}{saved_mark}",
            flush=True,
        )

    print("BEST V5 METRICS:", json.dumps(best_metrics, indent=2), flush=True)
    return best_metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=str, required=True, help="Comma-separated JSONL paths")
    ap.add_argument("--val", type=str, required=True, help="Validation JSONL path (or comma-separated paths)")
    ap.add_argument("--out", type=Path, default=CKPT_V3_DIR / "v5_r0_best.pt")
    ap.add_argument("--init", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-states", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=2e-2)
    ap.add_argument("--dropout", type=float, default=0.16)
    ap.add_argument("--d-model", type=int, default=320)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()

    t_paths = [Path(p.strip()) for p in args.train.split(",") if p.strip()]
    train_v5(
        t_paths, args.val, args.out,
        init_ckpt=args.init, d_model=args.d_model, n_layers=args.n_layers,
        epochs=args.epochs, batch_states=args.batch_states, lr=args.lr,
        weight_decay=args.weight_decay, dropout=args.dropout, seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
