"""Calibrate HumanPriorNet V_human head with <=25% AI combat trajectories (value-only, zero action-head pollution)."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from backpack_v2.human_prior_data import PRIOR_DIR, ROOT, build_or_load_dataset
from backpack_v2.human_prior_model import PRIOR_TOKEN_DIM, HumanPriorNet, PriorCatalog
from backpack_v2.human_prior_train import _collate_batch, _encode_samples, _pick_device, evaluate_split, run_v6_sanity_diagnostic
from backpack_v2.purchase_pool import seed_for
from backpack_v2.shop_catalog import ShopCatalog

V6_TRAIN_DIR = ROOT / "output" / "backpack_v2" / "stage3_3a_v6" / "training"
V6_PROTOCOL = ROOT / "output" / "backpack_v2" / "stage3_3a_v6" / "protocol.json"


def _load_v6_ai_samples(pcat: PriorCatalog, max_boards: int = 9000, seed: int = 2027) -> tuple[list[dict], list[dict]]:
    """Sample <=25% AI value-only boards from stage3_3a_v6/training (strictly disjoint from monitor/conf)."""
    prot = json.loads(V6_PROTOCOL.read_text())
    forbidden = set(prot["monitor_seeds"]) | set(prot["confirmation_seeds"])
    cat = ShopCatalog()
    rng = random.Random(seed)

    files = sorted(V6_TRAIN_DIR.glob("*.json"))
    rng.shuffle(files)

    train_ai: List[dict] = []
    val_ai: List[dict] = []
    selected_episodes = 0
    stats = Counter()

    for path in files:
        if len(train_ai) + len(val_ai) >= max_boards:
            break
        row = json.loads(path.read_text())
        if row.get("error") or not row.get("terminated"):
            continue
        ep_seed = int(row["seed"])
        assert ep_seed not in forbidden, f"Forbidden seed {ep_seed} in training dir"
        turns = row.get("turns") or []
        if not turns:
            continue

        # Check if episode exhibits failure pathologies (zero-weapon or low-DPS clutter or early death)
        last_items = turns[-1]["board"]["items"]
        has_weapon = any("weapon" in cat.items[e["id"]].types for e in last_items)
        r18_alive = bool(row.get("r18_survived"))
        final_wins = int(row.get("wins", 0))
        final_wins_norm = final_wins / 18.0
        # Only feed AI failure trajectories (never reward v6's collapsed winning clutter boards!)
        if r18_alive or final_wins >= 10:
            continue
        is_interesting = (not has_weapon) or (rng.random() < 0.40)
        if not is_interesting:
            continue

        selected_episodes += 1
        split = "val" if (seed_for("ai-cal-split-v1", ep_seed) % 10 == 0) else "train"
        # Sample up to 4 rounds per episode (prioritizing mid/late rounds R6+)
        cand_turns = [t for t in turns if int(t["round"]) >= 5] or turns
        picked = rng.sample(cand_turns, min(4, len(cand_turns)))
        # Always include final round if R6+
        if int(turns[-1]["round"]) >= 6 and turns[-1] not in picked:
            picked[-1] = turns[-1]

        for t in picked:
            board = t["board"]
            rnd = int(t["round"])
            g, tok, _ = pcat.encode_board(
                board.get("items") or [],
                round_no=rnd,
                prior_wins=int(t["before"]["wins"]),
                hearts=int(t["before"]["hearts"]),
                stamina=float(board.get("snapshot_stamina", 5.0)),
                rating_norm=0.90,
            )
            sample = {
                "g": g,
                "tokens": tok,
                "token_keys": [],
                "round": rnd,
                "weight": 1.2 if (not has_weapon) else 1.0,
                "final_wins_norm": final_wins_norm,
                "r18_alive": float(r18_alive),
                "next_added": [],      # Never pollute S_add
                "sell_labels": None,   # Never pollute S_sell
            }
            if split == "val":
                val_ai.append(sample)
            else:
                train_ai.append(sample)
            stats[f"{split}_boards"] += 1
            if not has_weapon:
                stats["zero_weapon_ep_boards"] += 1

    print(f"Loaded AI calibration boards: train={len(train_ai)}, val={len(val_ai)} from {selected_episodes} eps, stats={dict(stats)}", flush=True)
    return train_ai, val_ai


def verify_counterfactuals(model: HumanPriorNet, pcat: PriorCatalog, device: torch.device) -> dict:
    """Verify zero-hardcoding counterfactual sensitivity on real confirmation & m1 boards."""
    model.eval()
    cat = ShopCatalog()

    def score_board(items_list, rnd, wins, hearts):
        g, tok, _ = pcat.encode_board(items_list, round_no=rnd, prior_wins=wins, hearts=hearts, stamina=5.0, rating_norm=0.90)
        with torch.no_grad():
            return float(model.potential(
                torch.from_numpy(g).unsqueeze(0).to(device),
                torch.from_numpy(tok).unsqueeze(0).to(device),
                torch.ones((1, len(tok)), dtype=torch.bool, device=device),
            )[0])

    # Check on bc_monitor boards that had weapons and low-DPS non-bag accessories
    bc_dir = ROOT / "output" / "backpack_v2" / "stage3_3a_v7_m1" / "bc_monitor"
    weapon_drops = []
    zero_dps_removals = []
    for p in sorted(bc_dir.glob("*.json")):
        d = json.loads(p.read_text())
        last = d["turns"][-1]
        items = last["board"]["items"]
        rnd = int(last["round"])
        wins = int(last["before"]["wins"])
        hearts = int(last["before"]["hearts"])
        weapons = [e for e in items if "weapon" in cat.items[e["id"]].types]
        if len(weapons) == 1:
            v0 = score_board(items, rnd, wins, hearts)
            no_w = [e for e in items if e is not weapons[0]]
            v_no_w = score_board(no_w, rnd, wins, hearts)
            weapon_drops.append(v_no_w - v0)
        # Check removing 0-DPS, 0-heal, non-bag, non-subclass accessory items with >=2 duplicates
        counts = Counter(e["id"] for e in items if not pcat.sem.spec_of(e["id"]).is_bag and ">" not in cat.items[e["id"]].shop and pcat.sem.spec_of(e["id"]).dps == 0 and cat.items[e["id"]].rarity == 2 and cat.items[e["id"]].price == 6)
        for dup_id, cnt in counts.items():
            if cnt >= 2:
                v0 = score_board(items, rnd, wins, hearts)
                no_dup = [e for e in items if e["id"] != dup_id]
                v_no_dup = score_board(no_dup, rnd, wins, hearts)
                zero_dps_removals.append((d["seed"], dup_id, cnt, v_no_dup - v0))

    res = {
        "n_single_weapon_boards": len(weapon_drops),
        "mean_delta_remove_only_weapon": float(np.mean(weapon_drops)) if weapon_drops else None,
        "all_weapon_drops_negative": all(x < 0 for x in weapon_drops) if weapon_drops else None,
        "n_clutter_checks": len(zero_dps_removals),
        "mean_delta_remove_clutter": float(np.mean([x[3] for x in zero_dps_removals])) if zero_dps_removals else None,
        "clutter_details": [(s, cnt, round(dv, 4)) for s, _, cnt, dv in zero_dps_removals],
    }
    print("Counterfactual verification:", json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return res


def calibrate_v2(epochs: int = 6, batch_size: int = 256, lr: float = 3e-4, seed: int = 2028) -> dict:
    t0 = time.monotonic()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    device = _pick_device()

    data = build_or_load_dataset()
    pcat = PriorCatalog()
    train_runs = [r for r in data["runs"] if r["split"] == "train"]
    val_runs = [r for r in data["runs"] if r["split"] == "val"]

    train_human = _encode_samples(train_runs, pcat)
    val_human = _encode_samples(val_runs, pcat)
    # Cap AI boards strictly at <= 25% of total training boards (i.e. <= 1/3 of human boards)
    max_ai_train = min(5500, int(len(train_human) * 0.25))
    train_ai, val_ai = _load_v6_ai_samples(pcat, max_boards=max_ai_train + 1500, seed=seed)
    if len(train_ai) > max_ai_train:
        rng.shuffle(train_ai)
        train_ai = train_ai[:max_ai_train]
    ai_ratio = len(train_ai) / (len(train_human) + len(train_ai))
    assert ai_ratio <= 0.25, f"AI ratio {ai_ratio:.3f} exceeded 0.25"

    train_all = train_human + train_ai
    print(f"Calibrating HumanPriorNet: human={len(train_human)}, ai={len(train_ai)} ({ai_ratio:.1%})", flush=True)

    model = HumanPriorNet().to(device)
    v1_bundle = torch.load(PRIOR_DIR / "human_prior_v1.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(v1_bundle["state_dict"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ckpt_v2 = PRIOR_DIR / "human_prior_v2.pt"
    best_score = -1.0
    best_metrics = {}

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_all)))
        rng.shuffle(order)
        ep_losses = []
        for start in range(0, len(order), batch_size):
            batch = [train_all[idx] for idx in order[start : start + batch_size]]
            b = _collate_batch(batch, pcat, rng, device)
            w_pred, r18_logit, board_repr, item_repr = model.forward_value(b["g"], b["tokens"], b["token_mask"])

            w_norm = b["weights"] / b["weights"].mean().clamp_min(1e-6)
            loss_w = (w_norm * F.smooth_l1_loss(w_pred, b["wins_target"], reduction="none")).mean()
            loss_r18 = (w_norm * F.binary_cross_entropy_with_logits(r18_logit, b["r18_target"], reduction="none")).mean()

            # Action heads ONLY receive gradients from human samples (AI samples have add_rows/sell_mask excluded!)
            loss_add = torch.zeros((), device=device)
            if b["add_rows"] is not None:
                logits_add = model.score_candidates(board_repr[b["add_rows"]], b["add_cands"])
                labels_add = torch.zeros(len(b["add_rows"]), dtype=torch.long, device=device)
                aw = w_norm[b["add_rows"]]
                loss_add = (aw * F.cross_entropy(logits_add, labels_add, reduction="none")).mean()

            loss_sell = torch.zeros((), device=device)
            if b["sell_mask"].any():
                s_logits = model.score_sell(board_repr, item_repr)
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

        val_m = evaluate_split(model, val_human, pcat, device, seed=seed + ep)
        # Also evaluate AI val separation
        model.eval()
        ai_preds, ai_tgts = [], []
        with torch.no_grad():
            for s in range(0, len(val_ai), 256):
                ba = _collate_batch(val_ai[s : s + 256], pcat, rng, device)
                ai_preds.extend(model.potential(ba["g"], ba["tokens"], ba["token_mask"]).cpu().tolist())
                ai_tgts.extend(ba["wins_target"].cpu().tolist())
        ai_corr = float(np.corrcoef(ai_preds, ai_tgts)[0, 1]) if len(ai_preds) > 1 else 0.0
        score = val_m["r18_auc"] + val_m["add_top3_of_16"] + 0.5 * val_m["sell_auc"] + 0.3 * ai_corr
        print(
            f"Cal Epoch {ep:02d}/{epochs}: loss={np.mean(ep_losses):.4f} | "
            f"human r18_auc={val_m['r18_auc']:.4f} add_top3={val_m['add_top3_of_16']:.3f} sell_auc={val_m['sell_auc']:.4f} | "
            f"ai_wins_corr={ai_corr:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_metrics = dict(val_m, ai_wins_corr=ai_corr)
            torch.save(
                {
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "val_metrics": best_metrics,
                    "epoch": ep,
                    "ai_ratio": ai_ratio,
                },
                ckpt_v2,
            )

    best_bundle = torch.load(ckpt_v2, map_location="cpu", weights_only=False)
    model.load_state_dict(best_bundle["state_dict"])
    model.to(device)
    diag = run_v6_sanity_diagnostic(model, val_runs, pcat, device)
    cf = verify_counterfactuals(model, pcat, device)
    summary = {
        "wall_s": time.monotonic() - t0,
        "ai_ratio": ai_ratio,
        "best_epoch": best_bundle["epoch"],
        "val_metrics": best_metrics,
        "sanity_diagnostic": diag,
        "counterfactuals": cf,
        "checkpoint": str(ckpt_v2),
    }
    (PRIOR_DIR / "human_prior_v2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    calibrate_v2()
