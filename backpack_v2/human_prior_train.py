"""Train and validate HumanPriorNet on Gold..Master+ Reaper trajectories."""
from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from backpack_v2.human_prior_data import PRIOR_DIR, ROOT, build_or_load_dataset
from backpack_v2.human_prior_model import (
    PRIOR_CAND_DIM,
    PRIOR_GLOBAL_DIM,
    PRIOR_TOKEN_DIM,
    HumanPriorNet,
    PriorCatalog,
)


def _pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _encode_samples(runs: List[dict], pcat: PriorCatalog) -> List[dict]:
    samples: List[dict] = []
    for run in runs:
        rating_norm = min(1.2, float(run["rating"]) / 500.0)
        weight = float(run["weight"])
        final_wins_norm = float(run["final_wins"]) / 18.0
        r18_alive = float(run["r18_survived"])
        rds = run["rounds"]
        for i, rd in enumerate(rds):
            g, tokens_arr, token_keys = pcat.encode_board(
                rd["entries"],
                round_no=rd["round"],
                prior_wins=rd["prior_wins"],
                hearts=rd["hearts"],
                stamina=rd["stamina"],
                rating_norm=rating_norm,
            )
            sample = {
                "g": g,
                "tokens": tokens_arr,
                "token_keys": token_keys,
                "round": rd["round"],
                "weight": weight,
                "final_wins_norm": final_wins_norm,
                "r18_alive": r18_alive,
                "next_added": [],
                "sell_labels": None,
            }
            if i < len(rds) - 1:
                added = [k for k, cnt in (rd.get("next_added") or {}).items() for _ in range(cnt) if k in pcat.static_vec]
                removed = dict(rd.get("next_removed_noncraft") or {})
                # Mark token indices on B_t that were sold/removed non-craft
                rem_left = dict(removed)
                sell_y = np.zeros(len(token_keys), dtype=np.float32)
                for ti, k in enumerate(token_keys):
                    if rem_left.get(k, 0) > 0:
                        sell_y[ti] = 1.0
                        rem_left[k] -= 1
                sample["next_added"] = added
                sample["sell_labels"] = sell_y
            samples.append(sample)
    return samples


def _collate_batch(
    batch: List[dict],
    pcat: PriorCatalog,
    rng: random.Random,
    device: torch.device,
    n_neg: int = 15,
) -> dict:
    bsz = len(batch)
    m_max = max(len(s["tokens"]) for s in batch)
    g = np.stack([s["g"] for s in batch]).astype(np.float32)
    tokens = np.zeros((bsz, m_max, PRIOR_TOKEN_DIM), dtype=np.float32)
    tmask = np.zeros((bsz, m_max), dtype=bool)
    sell_y = np.zeros((bsz, m_max), dtype=np.float32)
    sell_mask = np.zeros((bsz, m_max), dtype=bool)

    weights = np.asarray([s["weight"] for s in batch], dtype=np.float32)
    wins_target = np.asarray([s["final_wins_norm"] for s in batch], dtype=np.float32)
    r18_target = np.asarray([s["r18_alive"] for s in batch], dtype=np.float32)

    add_rows: List[int] = []
    add_cands: List[np.ndarray] = []

    for i, s in enumerate(batch):
        m = len(s["tokens"])
        tokens[i, :m] = s["tokens"]
        tmask[i, :m] = True
        if s["sell_labels"] is not None:
            sell_y[i, :m] = s["sell_labels"]
            sell_mask[i, :m] = True
        if s["next_added"]:
            pos_key = rng.choice(s["next_added"])
            next_rnd = min(18, s["round"] + 1)
            pool = pcat.reaper_buyable_by_round[next_rnd]
            added_set = set(s["next_added"])
            negs: List[str] = []
            while len(negs) < n_neg:
                cand = rng.choice(pool)
                if cand not in added_set:
                    negs.append(cand)
            cands = np.stack([pcat.static_vec[pos_key]] + [pcat.static_vec[k] for k in negs])
            add_rows.append(i)
            add_cands.append(cands)

    out = {
        "g": torch.from_numpy(g).to(device),
        "tokens": torch.from_numpy(tokens).to(device),
        "token_mask": torch.from_numpy(tmask).to(device),
        "weights": torch.from_numpy(weights).to(device),
        "wins_target": torch.from_numpy(wins_target).to(device),
        "r18_target": torch.from_numpy(r18_target).to(device),
        "sell_y": torch.from_numpy(sell_y).to(device),
        "sell_mask": torch.from_numpy(sell_mask).to(device),
        "add_rows": torch.tensor(add_rows, dtype=torch.long, device=device) if add_rows else None,
        "add_cands": torch.from_numpy(np.stack(add_cands)).to(device) if add_cands else None,
    }
    return out


def _auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true > 0.5]
    neg = y_score[y_true <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact Mann-Whitney U via sorting
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    u = float(ranks[y_true > 0.5].sum()) - n_pos * (n_pos + 1.0) / 2.0
    return u / (n_pos * n_neg)


@torch.no_grad()
def evaluate_split(
    model: HumanPriorNet,
    samples: List[dict],
    pcat: PriorCatalog,
    device: torch.device,
    seed: int = 2026,
) -> dict:
    model.eval()
    rng = random.Random(seed)
    preds_w: List[float] = []
    targets_w: List[float] = []
    preds_r18: List[float] = []
    targets_r18: List[float] = []
    add_top1 = 0
    add_top3 = 0
    add_n = 0
    sell_preds: List[float] = []
    sell_targets: List[float] = []

    for start in range(0, len(samples), 256):
        batch = samples[start : start + 256]
        b = _collate_batch(batch, pcat, rng, device)
        w_pred, r18_logit, board_repr, item_repr = model.forward_value(b["g"], b["tokens"], b["token_mask"])
        preds_w.extend((w_pred * 18.0).cpu().tolist())
        targets_w.extend((b["wins_target"] * 18.0).cpu().tolist())
        preds_r18.extend(torch.sigmoid(r18_logit).cpu().tolist())
        targets_r18.extend(b["r18_target"].cpu().tolist())

        if b["add_rows"] is not None:
            logits = model.score_candidates(board_repr[b["add_rows"]], b["add_cands"])
            ranks = (logits >= logits[:, :1]).sum(-1)
            add_top1 += int((ranks == 1).sum())
            add_top3 += int((ranks <= 3).sum())
            add_n += int(len(ranks))

        s_logits = model.score_sell(board_repr, item_repr)
        mask = b["sell_mask"]
        if mask.any():
            sell_preds.extend(torch.sigmoid(s_logits[mask]).cpu().tolist())
            sell_targets.extend(b["sell_y"][mask].cpu().tolist())

    pw = np.asarray(preds_w)
    tw = np.asarray(targets_w)
    pr = np.asarray(preds_r18)
    tr = np.asarray(targets_r18)
    return {
        "n_boards": len(samples),
        "wins_mae": float(np.mean(np.abs(pw - tw))),
        "wins_corr": float(np.corrcoef(pw, tw)[0, 1]) if len(pw) > 1 else 0.0,
        "r18_auc": _auc(tr, pr),
        "add_top1_of_16": add_top1 / max(1, add_n),
        "add_top3_of_16": add_top3 / max(1, add_n),
        "sell_auc": _auc(np.asarray(sell_targets), np.asarray(sell_preds)) if sell_targets else 0.5,
    }


def run_v6_sanity_diagnostic(model: HumanPriorNet, val_runs: List[dict], pcat: PriorCatalog, device: torch.device) -> dict:
    """Compare V_human scores on held-out Master R14+ boards vs v6 failure boards (no training!)."""
    model.eval()
    master_scores: List[float] = []
    for run in val_runs:
        if run["rating"] < 350 or not run["r18_survived"]:
            continue
        for rd in run["rounds"]:
            if rd["round"] < 14:
                continue
            g, tok, _ = pcat.encode_board(
                rd["entries"],
                round_no=rd["round"],
                prior_wins=rd["prior_wins"],
                hearts=rd["hearts"],
                stamina=rd["stamina"],
                rating_norm=0.90,
            )
            gt = torch.from_numpy(g).to(device)
            tt = torch.from_numpy(tok).to(device)
            tm = torch.ones((1, len(tok)), dtype=torch.bool, device=device)
            pot = float(model.potential(gt.unsqueeze(0), tt.unsqueeze(0), tm)[0])
            master_scores.append(pot)

    v6_conf_dir = ROOT / "output" / "backpack_v2" / "stage3_3a_v6" / "confirmation"
    v6_fail_scores: List[float] = []
    v6_win_scores: List[float] = []
    if v6_conf_dir.exists():
        for p in sorted(v6_conf_dir.glob("*.json")):
            row = json.loads(p.read_text())
            turns = row.get("turns") or []
            if not turns:
                continue
            last = turns[-1]
            board = last["board"]
            rnd = int(last["round"])
            g, tok, _ = pcat.encode_board(
                board.get("items") or [],
                round_no=rnd,
                prior_wins=int(last["before"]["wins"]),
                hearts=int(last["before"]["hearts"]),
                stamina=float(board.get("snapshot_stamina", 5.0)),
                rating_norm=0.90,
                storage=board.get("storage") or [],
            )
            gt = torch.from_numpy(g).to(device)
            tt = torch.from_numpy(tok).to(device)
            tm = torch.ones((1, len(tok)), dtype=torch.bool, device=device)
            pot = float(model.potential(gt.unsqueeze(0), tt.unsqueeze(0), tm)[0])
            if row.get("r18_survived"):
                v6_win_scores.append(pot)
            else:
                v6_fail_scores.append(pot)

    return {
        "master_val_r14p_mean": float(np.mean(master_scores)) if master_scores else None,
        "master_val_r14p_n": len(master_scores),
        "v6_conf_alive_last_mean": float(np.mean(v6_win_scores)) if v6_win_scores else None,
        "v6_conf_alive_n": len(v6_win_scores),
        "v6_conf_fail_last_mean": float(np.mean(v6_fail_scores)) if v6_fail_scores else None,
        "v6_conf_fail_n": len(v6_fail_scores),
    }


def train_human_prior(epochs: int = 12, batch_size: int = 256, lr: float = 1e-3, seed: int = 2026) -> dict:
    t0 = time.monotonic()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    device = _pick_device()

    data = build_or_load_dataset()
    pcat = PriorCatalog()
    train_runs = [r for r in data["runs"] if r["split"] == "train"]
    val_runs = [r for r in data["runs"] if r["split"] == "val"]

    train_samples = _encode_samples(train_runs, pcat)
    val_samples = _encode_samples(val_runs, pcat)
    print(f"Encoded train={len(train_samples)} val={len(val_samples)} boards on device={device}", flush=True)

    model = HumanPriorNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1.0
    best_metrics = {}
    ckpt_path = PRIOR_DIR / "human_prior_v1.pt"

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_samples)))
        rng.shuffle(order)
        ep_losses: List[float] = []
        for start in range(0, len(order), batch_size):
            batch = [train_samples[idx] for idx in order[start : start + batch_size]]
            b = _collate_batch(batch, pcat, rng, device)
            w_pred, r18_logit, board_repr, item_repr = model.forward_value(b["g"], b["tokens"], b["token_mask"])

            w_norm = b["weights"] / b["weights"].mean().clamp_min(1e-6)
            loss_w = (w_norm * F.smooth_l1_loss(w_pred, b["wins_target"], reduction="none")).mean()
            loss_r18 = (w_norm * F.binary_cross_entropy_with_logits(r18_logit, b["r18_target"], reduction="none")).mean()

            loss_add = torch.zeros((), device=device)
            if b["add_rows"] is not None:
                logits_add = model.score_candidates(board_repr[b["add_rows"]], b["add_cands"])
                labels_add = torch.zeros(len(b["add_rows"]), dtype=torch.long, device=device)
                aw = w_norm[b["add_rows"]]
                loss_add = (aw * F.cross_entropy(logits_add, labels_add, reduction="none")).mean()

            loss_sell = torch.zeros((), device=device)
            if b["sell_mask"].any():
                s_logits = model.score_sell(board_repr, item_repr)
                # Class-imbalance positive weight (~6x since ~10-15% of board items are sold in a round)
                pos_w = torch.where(b["sell_y"] > 0.5, 5.0, 1.0)
                per_tok = F.binary_cross_entropy_with_logits(s_logits, b["sell_y"], reduction="none") * pos_w
                per_tok = per_tok * b["sell_mask"].float() * w_norm.unsqueeze(1)
                loss_sell = per_tok.sum() / b["sell_mask"].float().sum().clamp_min(1.0)

            loss = 2.0 * loss_w + 1.0 * loss_r18 + 0.5 * loss_add + 0.4 * loss_sell
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_losses.append(float(loss.detach()))
        sched.step()

        val_m = evaluate_split(model, val_samples, pcat, device, seed=seed + ep)
        score = val_m["r18_auc"] + val_m["add_top3_of_16"] + 0.5 * val_m["sell_auc"]
        print(
            f"Epoch {ep:02d}/{epochs}: loss={np.mean(ep_losses):.4f} | "
            f"val r18_auc={val_m['r18_auc']:.4f} wins_corr={val_m['wins_corr']:.4f} "
            f"add_top1={val_m['add_top1_of_16']:.3f} add_top3={val_m['add_top3_of_16']:.3f} sell_auc={val_m['sell_auc']:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_metrics = val_m
            torch.save(
                {
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "val_metrics": val_m,
                    "epoch": ep,
                    "schema": {"global_dim": PRIOR_GLOBAL_DIM, "token_dim": PRIOR_TOKEN_DIM, "cand_dim": PRIOR_CAND_DIM},
                },
                ckpt_path,
            )

    best_bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_bundle["state_dict"])
    model.to(device)
    diag = run_v6_sanity_diagnostic(model, val_runs, pcat, device)
    summary = {
        "wall_s": time.monotonic() - t0,
        "best_epoch": best_bundle["epoch"],
        "val_metrics": best_metrics,
        "sanity_diagnostic": diag,
        "checkpoint": str(ckpt_path),
    }
    (PRIOR_DIR / "human_prior_v1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print("Sanity diagnostic:", json.dumps(diag, ensure_ascii=False, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    train_human_prior()
