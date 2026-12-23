"""Train & Calibrate Post-Combat Continuation Value Network V0 (BuyValueNetV1).

Strictly episode-isolated 90/10 train/val split. Predicts:
  [0] net_rt_opt   (Official Game.gd net rating under optimal 10-win stop/continue)
  [1] net_rt_cont  (Official Game.gd net rating when always playing to R18)
  [2] rem_wins     (Expected remaining wins from next_round..18)
  [3] surv18_logit (Logit of surviving all 18 rounds)
  [4] c10_logit    (Logit of reaching >= 10 wins)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from backpack_v3 import ROOT
from backpack_v3.buy.value_net import BuyValueNetV1, ValueStateEncoder
from backpack_v3.catalog import get_catalog_v3


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "output/backpack_v3/buy/v0_dataset.npz"))
    ap.add_argument("--out", default=str(ROOT / "output/backpack_v3/buy/checkpoints/value_v0.pt"))
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw = np.load(args.data)
    keys = ["global_x", "owned_ids", "owned_meta", "lock_ids", "lock_meta", "fuse_ids", "fuse_meta", "pad_mask"]
    data = {k: raw[k] for k in keys}
    targets = raw["targets"].astype(np.float32)  # [N, 5]
    ep_ids = raw["ep_ids"]
    rounds = raw["rounds"]

    uniq_eps = np.unique(ep_ids)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(uniq_eps)
    n_val_ep = max(1, int(0.10 * len(uniq_eps)))
    val_eps = set(uniq_eps[:n_val_ep].tolist())
    val_mask = np.isin(ep_ids, list(val_eps))
    tr_idx = np.where(~val_mask)[0]
    va_idx = np.where(val_mask)[0]
    print(f"Loaded {len(targets)} states ({len(uniq_eps)} eps) -> train={len(tr_idx)}, val={len(va_idx)} ({n_val_ep} val eps)")

    cat = get_catalog_v3()
    val_enc = ValueStateEncoder("Reaper", cat=cat)
    cfg = {"d_model": args.d_model, "n_heads": args.n_heads, "n_layers": args.n_layers, "d_ff": args.d_model * 4}
    model = BuyValueNetV1(
        cat.n_items, val_enc.feat_table,
        d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers, d_ff=args.d_model * 4,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"BuyValueNetV1 params: {n_params/1e6:.2f}M on {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    # Pre-move tensors to pinned CPU / GPU (dataset is tiny ~35k x 58 -> fits easily on GPU!)
    t_data = {k: torch.from_numpy(v).to(device) for k, v in data.items()}
    t_tgt = torch.from_numpy(targets).to(device)
    tr_t = torch.from_numpy(tr_idx).to(device)
    va_t = torch.from_numpy(va_idx).to(device)

    best_loss = 1e9
    best_state = None
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), device=device)]
        tr_loss_sum = 0.0
        n_b = 0
        for s0 in range(0, len(perm), args.batch_size):
            idx = perm[s0 : s0 + args.batch_size]
            batch = {k: v[idx] for k, v in t_data.items()}
            y = t_tgt[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(batch)
            pf = pred.float()
            l_opt = F.huber_loss(pf[:, 0], y[:, 0], delta=2.0)
            l_cont = F.huber_loss(pf[:, 1], y[:, 1], delta=2.0)
            l_rw = F.huber_loss(pf[:, 2], y[:, 2], delta=1.5)
            l_s18 = F.binary_cross_entropy_with_logits(pf[:, 3], y[:, 3])
            l_c10 = F.binary_cross_entropy_with_logits(pf[:, 4], y[:, 4])
            loss = 1.0 * l_opt + 0.6 * l_cont + 0.4 * l_rw + 0.5 * l_s18 + 0.4 * l_c10
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            n_b += 1
        sched.step()

        model.eval()
        preds_v = []
        with torch.no_grad():
            for s0 in range(0, len(va_t), 1024):
                idx = va_t[s0 : s0 + 1024]
                batch = {k: v[idx] for k, v in t_data.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    preds_v.append(model(batch).float().cpu().numpy())
        pv = np.concatenate(preds_v, axis=0)
        yv = targets[va_idx]
        va_l_opt = float(F.huber_loss(torch.from_numpy(pv[:, 0]), torch.from_numpy(yv[:, 0]), delta=2.0))
        va_l_cont = float(F.huber_loss(torch.from_numpy(pv[:, 1]), torch.from_numpy(yv[:, 1]), delta=2.0))
        va_l_rw = float(F.huber_loss(torch.from_numpy(pv[:, 2]), torch.from_numpy(yv[:, 2]), delta=1.5))
        va_l_s18 = float(F.binary_cross_entropy_with_logits(torch.from_numpy(pv[:, 3]), torch.from_numpy(yv[:, 3])))
        va_l_c10 = float(F.binary_cross_entropy_with_logits(torch.from_numpy(pv[:, 4]), torch.from_numpy(yv[:, 4])))
        va_loss = 1.0 * va_l_opt + 0.6 * va_l_cont + 0.4 * va_l_rw + 0.5 * va_l_s18 + 0.4 * va_l_c10
        mae_opt = float(np.mean(np.abs(pv[:, 0] - yv[:, 0])))
        r_opt = _corr(pv[:, 0], yv[:, 0])
        r_rw = _corr(pv[:, 2], yv[:, 2])
        p_s18 = 1.0 / (1.0 + np.exp(-pv[:, 3]))
        r_s18 = _corr(p_s18, yv[:, 3])
        mark = ""
        if va_loss < best_loss:
            best_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " *BEST*"
        if ep in (1, 4, 8, 12, args.epochs) or mark:
            print(
                f"[V0 ep {ep:02d}/{args.epochs}] tr={tr_loss_sum/max(n_b,1):.4f} va={va_loss:.4f} | "
                f"netRt_opt MAE={mae_opt:.3f} r={r_opt:.3f} | remW r={r_rw:.3f} | s18 r={r_s18:.3f}{mark}"
            )

    model.load_state_dict(best_state)
    model.eval()
    # Bucketed correlation & sanity checks on validation set
    with torch.no_grad():
        pv_all = []
        for s0 in range(0, len(va_t), 1024):
            idx = va_t[s0 : s0 + 1024]
            batch = {k: v[idx] for k, v in t_data.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pv_all.append(model(batch).float().cpu().numpy())
    pv = np.concatenate(pv_all, axis=0)
    yv = targets[va_idx]
    rv = rounds[va_idx]
    print("\n=== V0 VALIDATION CALIBRATION BY ROUND BUCKET ===")
    for name, lo, hi in [("R1-5", 1, 5), ("R6-10", 6, 10), ("R11-17", 11, 17)]:
        m = (rv >= lo) & (rv <= hi)
        if m.sum() >= 10:
            print(
                f"  [{name:6s} n={m.sum():4d}] netRt_opt MAE={np.mean(np.abs(pv[m,0]-yv[m,0])):.3f} r={_corr(pv[m,0], yv[m,0]):.3f} | "
                f"remW MAE={np.mean(np.abs(pv[m,2]-yv[m,2])):.3f} r={_corr(pv[m,2], yv[m,2]):.3f} | "
                f"mean_pred={pv[m,0].mean():+.2f} vs mean_true={yv[m,0].mean():+.2f}"
            )

    # Sanity check: +1 heart sensitivity on val states with hearts in [1..4]
    with torch.no_grad():
        sub_va = va_t[:1024]
        b0 = {k: v[sub_va].clone() for k, v in t_data.items()}
        gx0 = b0["global_x"]
        cur_h = (gx0[:, 19] * 5.0).round().long()
        elig = (cur_h >= 1) & (cur_h <= 4)
        if elig.sum() > 20:
            b_base = {k: v[elig].clone() for k, v in b0.items()}
            b_plus_h = {k: v[elig].clone() for k, v in b0.items()}
            nh = (b_plus_h["global_x"][:, 19] * 5.0).round().long() + 1
            b_plus_h["global_x"][:, 19] = nh.float() / 5.0
            b_plus_h["global_x"][:, 20:26] = 0.0
            b_plus_h["global_x"].scatter_(1, (20 + nh).unsqueeze(1), 1.0)
            p0 = model(b_base).float()[:, 0]
            p1 = model(b_plus_h).float()[:, 0]
            print(f"  [Sanity +1 Heart] mean delta netRt_opt = {(p1 - p0).mean().item():+.3f} (pct positive = {100.0*(p1>p0).float().mean().item():.1f}%)")

    torch.save({"model_state": best_state, "config": cfg, "best_val_loss": best_loss, "n_train": len(tr_idx), "n_val": len(va_idx)}, out_p)
    print(f"\nSaved calibrated V0 checkpoint to {out_p} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
