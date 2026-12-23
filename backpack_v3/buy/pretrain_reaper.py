"""Offline Pre-Training (BC + Value/Aux Warm-Start) for Reaper BuyTransformerV1 on 1.1.10 Master+/Diamond+ Runs.

Zero hardcoding: derives Reaper shop pools, rarity odds, prices, subclasses, and crafting recipes
directly from ShopCatalog and UniversalCatalogV3, using the exact same ShopEncoder as PPO (Gate G2).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backpack_v3 import ROOT
from backpack_v3.buy.buy_model import (
    ACT_BUY_START,
    ACT_CRAFT_START,
    ACT_END_SHOP,
    ACT_REROLL,
    ACT_SELL_START,
    BuyTransformerV1,
    ShopEncoder,
    get_class_subclasses,
    get_recipe_index,
)
from backpack_v3.buy.fast_shop import _patch_v2_shop_scripts_for_windows
from backpack_v3.catalog import get_catalog_v3


def _build_reaper_shop_pools():
    """Zero-hardcoding round-by-round Reaper shop offer pools & prices from ShopCatalog."""
    _patch_v2_shop_scripts_for_windows()
    from backpack_v2.shop_catalog import shop_catalog
    sc = shop_catalog()
    cat = get_catalog_v3()

    # Rarity-indexed regular shop items available to Reaper
    pools_by_rarity: List[List[Tuple[str, float]]] = [[] for _ in range(5)]
    subclass_items: List[Tuple[str, str]] = []  # (item_key, subclass_name)
    skill_items: List[str] = []
    buyable_keys: set[str] = set()
    prices: Dict[str, int] = {}

    for k, info in sc.items.items():
        if k not in cat.key_to_idx:
            continue
        prices[k] = int(info.price)
        raw_shop = str(sc.raw[k].get("shop", ""))
        if raw_shop.startswith("Reaper>"):
            subclass_items.append((k, info.subclass))
            continue
        if "skill" in info.types:
            skill_items.append(k)
            continue
        if raw_shop in ("", "Reaper") and not info.gate and k not in sc.crafted:
            if 0 <= int(info.rarity) < 5:
                pools_by_rarity[int(info.rarity)].append((k, max(0.05, float(info.weight))))
                buyable_keys.add(k)
        elif raw_shop == "unique":
            buyable_keys.add(k)

    # Reverse recipe lookup: fused_key -> list of required ingredient tuples [(k, cnt), ...]
    rec_by_fused: Dict[str, List[Tuple[str, Tuple[str, ...]]]] = defaultdict(list)
    for base_key, row in sc.raw.items():
        if base_key not in cat.key_to_idx:
            continue
        for formula in str(row.get("recipes") or "").split(","):
            if ">" not in formula:
                continue
            left, fused = formula.strip().split(">", 1)
            fused = fused.strip()
            if fused not in cat.key_to_idx:
                continue
            parts = [p.strip().removesuffix("*") for p in left.split("+") if p.strip()]
            if any(p not in cat.key_to_idx for p in parts):
                continue
            rec_by_fused[fused].append((base_key, tuple(parts)))

    return {
        "odds": sc.odds,
        "income": sc.income,
        "skill_rounds": sc.skill_rounds,
        "pools_by_rarity": pools_by_rarity,
        "subclass_items": sorted(subclass_items, key=lambda x: x[0]),
        "subclass_key_to_sub": {k: s for k, s in subclass_items},
        "skill_items": sorted(skill_items),
        "buyable_keys": buyable_keys,
        "prices": prices,
        "rec_by_fused": dict(rec_by_fused),
    }


def _sample_distractor(pools: dict, rnd: int, exclude: set, rng: random.Random) -> dict:
    odds = pools["odds"][min(max(rnd - 1, 0), len(pools["odds"]) - 1)]
    r_pick = rng.choices(range(5), weights=odds, k=1)[0]
    pool = pools["pools_by_rarity"][r_pick]
    if not pool:
        pool = pools["pools_by_rarity"][0]
    for _ in range(12):
        k, _ = pool[rng.randrange(len(pool))]
        if k not in exclude:
            price = pools["prices"].get(k, 4)
            sale = (rng.random() < 0.12) and (price >= 2)
            return {
                "id": k,
                "price": (price + 1) // 2 if sale else price,
                "sale": sale,
                "locked": False,
            }
    k, _ = pool[0]
    price = pools["prices"].get(k, 4)
    return {"id": k, "price": price, "sale": False, "locked": False}


def _make_entries(counts: Counter, uid_prefix: str) -> List[dict]:
    out = []
    c = 0
    for k, n in sorted(counts.items()):
        for _ in range(n):
            c += 1
            out.append({"id": k, "gems": [], "_shop_uid": f"{uid_prefix}:{c}"})
    return out


def _find_craftables_from_entries(entries: List[dict], rec_by_fused: dict, max_groups: int = 8) -> List[dict]:
    """Fast lightweight craftable group enumerator matching FastShopEnv.list_craftable_recipes schema."""
    by_id: Dict[str, List[str]] = defaultdict(list)
    for e in entries:
        by_id[e["id"]].append(e["_shop_uid"])
    groups = []
    seen = set()
    for fused_id, recipes in rec_by_fused.items():
        for center_id, ings in recipes:
            need = Counter([center_id] + list(ings))
            if all(len(by_id.get(k, ())) >= cnt for k, cnt in need.items()):
                sig = (fused_id, center_id, tuple(sorted(ings)))
                if sig in seen:
                    continue
                seen.add(sig)
                used: Dict[str, int] = defaultdict(int)
                cu = by_id[center_id][used[center_id]]
                used[center_id] += 1
                iu = []
                for ik in ings:
                    iu.append(by_id[ik][used[ik]])
                    used[ik] += 1
                groups.append({
                    "center_uid": cu,
                    "center_id": center_id,
                    "ingredient_uids": iu,
                    "ingredient_ids": list(ings),
                    "fused_id": fused_id,
                    "active": False,
                })
                if len(groups) >= max_groups:
                    return groups
    return groups


def build_bc_dataset(
    runs_path: Path,
    encoder: ShopEncoder,
    *,
    max_runs: int = 4885,
    seed: int = 42,
) -> Tuple[List[dict], List[dict]]:
    rng = random.Random(seed)
    pools = _build_reaper_shop_pools()
    cat = encoder.cat
    sub_key_to_sub = pools["subclass_key_to_sub"]
    rec_by_fused = pools["rec_by_fused"]

    runs = []
    with runs_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            runs.append(json.loads(line))
            if len(runs) >= max_runs:
                break

    # First pass: compute subclass frequencies on R8 for inverse-sqrt diversity balancing
    sub_freq = Counter()
    for run in runs:
        if int(hashlib.blake2b(str(run["group"]).encode(), digest_size=4).hexdigest(), 16) % 100 >= 95:
            continue
        for r in run["rounds"]:
            if r["round"] == 8:
                for it in r["items"]:
                    if it["id"] in sub_key_to_sub:
                        sub_freq[it["id"]] += 1
                        break
    avg_sub = sum(sub_freq.values()) / max(len(sub_freq), 1)
    sub_weights = {k: math.sqrt(avg_sub / max(v, 1)) for k, v in sub_freq.items()}
    print(f"[pretrain] Loaded {len(runs)} Reaper runs | R8 subclass counts={dict(sub_freq)} | balance_w={ {k: round(v,2) for k,v in sub_weights.items()} }")

    train_samples: List[dict] = []
    val_samples: List[dict] = []
    act_cat_counts = Counter()

    for run_idx, run in enumerate(runs):
        grp_hash = int(hashlib.blake2b(str(run["group"]).encode("utf-8"), digest_size=4).hexdigest(), 16) % 100
        is_val = (grp_hash >= 95)
        target_list = val_samples if is_val else train_samples

        total_wins = int(run["total_wins"])
        # Encoded 1.1.10 RoundResult.Win is zero. Convert once at the boundary.
        results = [int(code) == 0 for code in run["results"]]
        if len(results) != len(run["rounds"]) or sum(results) != total_wins:
            raise ValueError("Inconsistent round result labels")
        win_w = 2.0 if total_wins >= 15 else (1.5 if total_wins >= 10 else (1.0 if total_wins >= 7 else 0.55))

        rounds = sorted(run["rounds"], key=lambda x: x["round"])
        prev_counts: Optional[Counter] = None
        cur_subclass = ""
        hearts = 5
        last_won = 0.5

        for ri, rdata in enumerate(rounds):
            rnd = int(rdata["round"])
            prior_wins = int(rdata.get("prior_wins", 0))
            cur_counts = Counter(
                it["id"] for it in rdata["items"] if it.get("id") in cat.key_to_idx
            )
            # Detect subclass present by round rnd
            for k, sub_name in sub_key_to_sub.items():
                if cur_counts.get(k, 0) > 0:
                    cur_subclass = sub_name
                    break

            round_won = float(results[ri])
            rem_wins = float(max(0, total_wins - prior_wins))

            if prev_counts is None:
                # Round 1: treat Reaper starting loadout (1 Leather Bag, 1 Coffin, 1 Fly Agaric -> approx diff from starter)
                from backpack_v2.shop_catalog import shop_catalog
                starter = shop_catalog().character("Reaper", 0)["items"]
                prev_counts = Counter(e["id"] for e in starter if e["id"] in cat.key_to_idx)
                if rnd != 1:
                    prev_counts = cur_counts.copy()
                    last_won = round_won
                    continue

            acquired = cur_counts - prev_counts
            removed = prev_counts - cur_counts

            # 1. Detect crafting transitions (fused item appeared in acquired & its ingredients in prev_counts/removed)
            crafted_events: List[Tuple[str, str, Tuple[str, ...]]] = []
            work_counts = prev_counts.copy()
            for fid, cnt in list(acquired.items()):
                if fid in rec_by_fused:
                    for _ in range(cnt):
                        matched = None
                        for center_id, ings in rec_by_fused[fid]:
                            need = Counter([center_id] + list(ings))
                            if all(work_counts.get(k, 0) >= c and removed.get(k, 0) >= c for k, c in need.items()):
                                matched = (center_id, ings)
                                break
                        if matched is not None:
                            crafted_events.append((fid, matched[0], matched[1]))
                            acquired[fid] -= 1
                            if acquired[fid] <= 0:
                                del acquired[fid]
                            for k, c in Counter([matched[0]] + list(matched[1])).items():
                                removed[k] -= c
                                if removed[k] <= 0:
                                    del removed[k]

            # 2. Separate R8 subclass pick, skills, and normal buys
            r8_sub_pick = None
            if rnd == 8:
                for k in list(acquired.keys()):
                    if k in sub_key_to_sub:
                        r8_sub_pick = k
                        del acquired[k]
                        break

            buys: List[str] = []
            for k, cnt in acquired.items():
                if k in pools["buyable_keys"] or k in pools["prices"]:
                    # Skip non-buyable crafted outputs or tokens
                    if k in pools["buyable_keys"]:
                        buys.extend([k] * cnt)
            sells: List[str] = [k for k, cnt in removed.items() for _ in range(cnt) if k in cat.key_to_idx]

            # Estimate round budget
            base_inc = int(pools["income"][min(rnd - 1, len(pools["income"]) - 1)])
            if rnd == 8:
                base_inc += 10
            if rnd in pools["skill_rounds"]:
                base_inc += 5
            buy_cost_sum = sum(pools["prices"].get(k, 4) for k in buys)
            sell_gain_sum = sum((pools["prices"].get(k, 4) + 1) // 2 for k in sells)
            gold = max(base_inc, buy_cost_sum - sell_gain_sum + rng.randint(0, 3))
            rerolls = 0
            act_step = 0

            def _emit(obs_dict: dict, target_act: int, weight: float, cat_name: str):
                if not obs_dict["action_mask"][target_act]:
                    return
                target_list.append({
                    "obs": obs_dict,
                    "action": int(target_act),
                    "weight": float(weight),
                    "round_won": float(round_won),
                    "rem_wins": float(rem_wins),
                    "final_wins": float(total_wins),
                    "cat": cat_name,
                })
                act_cat_counts[cat_name] += 1

            # --- Event A: R8 Subclass pick (all 5 subclasses shown at price 0) ---
            if rnd == 8 and r8_sub_pick is not None:
                sub_offers = []
                pick_slot = -1
                sub_order = list(pools["subclass_items"])
                rng.shuffle(sub_order)
                for s_i, (sk, _sn) in enumerate(sub_order[:5]):
                    sub_offers.append({"id": sk, "price": pools["prices"][sk], "sale": False, "locked": False})
                    if sk == r8_sub_pick:
                        pick_slot = s_i
                if pick_slot >= 0:
                    entries = _make_entries(work_counts, f"r{run_idx}_{rnd}_s")
                    obs_d, _, _ = encoder.encode(
                        round_num=rnd, hearts=hearts, wins=prior_wins, gold=gold,
                        reroll_cost=1, rerolls=0, survival=(prior_wins >= 10),
                        special_shop="subclass", subclass="",
                        offers=sub_offers, board_items=entries, storage_items=[],
                        craftables=[], active_fusions=[], actions_this_round=0, last_won=last_won,
                    )
                    _emit(obs_d, ACT_BUY_START + pick_slot, win_w * 2.5 * sub_weights.get(r8_sub_pick, 1.0), "R8_SUBCLASS")
                    work_counts[r8_sub_pick] += 1
                    cur_subclass = sub_key_to_sub[r8_sub_pick]
                    gold -= pools["prices"][r8_sub_pick]
                    act_step += 1

            # --- Event B: Sells (sampled up to 2 per round to stay balanced) ---
            rng.shuffle(sells)
            for sk in sells[:2]:
                if work_counts.get(sk, 0) <= 0:
                    continue
                entries = _make_entries(work_counts, f"r{run_idx}_{rnd}_sl{act_step}")
                offers = [_sample_distractor(pools, rnd, set(buys), rng) for _ in range(5)]
                crafts = _find_craftables_from_entries(entries, rec_by_fused, max_groups=8)
                obs_d, owned_list, _ = encoder.encode(
                    round_num=rnd, hearts=hearts, wins=prior_wins, gold=gold,
                    reroll_cost=1 if rerolls < 4 else 2, rerolls=rerolls, survival=(prior_wins >= 10),
                    special_shop=None, subclass=cur_subclass,
                    offers=offers, board_items=entries, storage_items=[],
                    craftables=crafts, active_fusions=[], actions_this_round=act_step, last_won=last_won,
                )
                idx_s = next((i for i, e in enumerate(owned_list) if e["id"] == sk and obs_d["action_mask"][ACT_SELL_START + i]), -1)
                if idx_s >= 0:
                    _emit(obs_d, ACT_SELL_START + idx_s, win_w * 1.1, "SELL")
                work_counts[sk] -= 1
                if work_counts[sk] <= 0:
                    del work_counts[sk]
                gold += (pools["prices"].get(sk, 4) + 1) // 2
                act_step += 1

            # --- Event C: Buys & Rerolls ---
            rng.shuffle(buys)
            for bi, bk in enumerate(buys[:5]):
                bprice = pools["prices"].get(bk, 4)
                sale = (rng.random() < 0.12) and (bprice >= 2)
                eff_price = (bprice + 1) // 2 if sale else bprice
                if gold < eff_price:
                    gold = eff_price

                # Synthesize REROLL with 22% chance before a buy if gold permits
                rc = 1 if rerolls < 4 else 2
                if gold >= eff_price + rc and rng.random() < 0.22:
                    entries = _make_entries(work_counts, f"r{run_idx}_{rnd}_rr{act_step}")
                    excl = set(buys[bi:])
                    offers = [_sample_distractor(pools, rnd, excl, rng) for _ in range(5)]
                    crafts = _find_craftables_from_entries(entries, rec_by_fused, max_groups=8)
                    obs_d, _, _ = encoder.encode(
                        round_num=rnd, hearts=hearts, wins=prior_wins, gold=gold,
                        reroll_cost=rc, rerolls=rerolls, survival=(prior_wins >= 10),
                        special_shop=None, subclass=cur_subclass,
                        offers=offers, board_items=entries, storage_items=[],
                        craftables=crafts, active_fusions=[], actions_this_round=act_step, last_won=last_won,
                    )
                    _emit(obs_d, ACT_REROLL, win_w * 0.9, "REROLL")
                    gold -= rc
                    rerolls += 1
                    act_step += 1

                # Synthesize BUY target
                entries = _make_entries(work_counts, f"r{run_idx}_{rnd}_b{act_step}")
                slot_star = rng.randrange(5)
                excl = set(buys[bi:])
                offers = [_sample_distractor(pools, rnd, excl, rng) for _ in range(5)]
                offers[slot_star] = {"id": bk, "price": eff_price, "sale": sale, "locked": False}
                crafts = _find_craftables_from_entries(entries, rec_by_fused, max_groups=8)
                obs_d, _, _ = encoder.encode(
                    round_num=rnd, hearts=hearts, wins=prior_wins, gold=gold,
                    reroll_cost=1 if rerolls < 4 else 2, rerolls=rerolls, survival=(prior_wins >= 10),
                    special_shop=None, subclass=cur_subclass,
                    offers=offers, board_items=entries, storage_items=[],
                    craftables=crafts, active_fusions=[], actions_this_round=act_step, last_won=last_won,
                )
                _emit(obs_d, ACT_BUY_START + slot_star, win_w, "BUY")
                work_counts[bk] += 1
                gold = max(0, gold - eff_price)
                act_step += 1

            # --- Event D: Explicit Craft Toggle (Req 2) ---
            for fid, cid, ings in crafted_events[:2]:
                entries = _make_entries(work_counts, f"r{run_idx}_{rnd}_c{act_step}")
                crafts = _find_craftables_from_entries(entries, rec_by_fused, max_groups=8)
                c_idx = next((i for i, g in enumerate(crafts) if g["fused_id"] == fid), -1)
                if c_idx >= 0:
                    offers = [_sample_distractor(pools, rnd, set(), rng) for _ in range(5)]
                    obs_d, _, _ = encoder.encode(
                        round_num=rnd, hearts=hearts, wins=prior_wins, gold=gold,
                        reroll_cost=1 if rerolls < 4 else 2, rerolls=rerolls, survival=(prior_wins >= 10),
                        special_shop=None, subclass=cur_subclass,
                        offers=offers, board_items=entries, storage_items=[],
                        craftables=crafts, active_fusions=[], actions_this_round=act_step, last_won=last_won,
                    )
                    _emit(obs_d, ACT_CRAFT_START + c_idx, win_w * 2.0, "TOGGLE_CRAFT")
                    act_step += 1

            # --- Event E: End Shop (with realistic low remaining gold) ---
            if rng.random() < 0.65:
                end_gold = min(gold, rng.randint(0, 3))
                entries = _make_entries(cur_counts, f"r{run_idx}_{rnd}_e")
                offers = [_sample_distractor(pools, rnd, set(), rng) for _ in range(5)]
                # Make offers mostly unaffordable or mediocre at end of shop
                crafts = _find_craftables_from_entries(entries, rec_by_fused, max_groups=8)
                obs_d, _, _ = encoder.encode(
                    round_num=rnd, hearts=hearts, wins=prior_wins, gold=end_gold,
                    reroll_cost=1 if rerolls < 4 else 2, rerolls=rerolls, survival=(prior_wins >= 10),
                    special_shop=None, subclass=cur_subclass,
                    offers=offers, board_items=entries, storage_items=[],
                    craftables=crafts, active_fusions=[], actions_this_round=act_step, last_won=last_won,
                )
                _emit(obs_d, ACT_END_SHOP, win_w * 0.85, "END_SHOP")

            prev_counts = cur_counts.copy()
            last_won = round_won
            if not round_won:
                hearts = max(0, hearts - 1)
            if hearts and (rnd == 7 or (round_won and prior_wins == 9)):
                hearts = min(5, hearts + 1)

    print(f"[pretrain] Synthesized train={len(train_samples):,} | val={len(val_samples):,} | by_cat={dict(act_cat_counts)}")
    return train_samples, val_samples


def _pack_split(samples: List[dict]) -> Dict[str, torch.Tensor]:
    keys = list(samples[0]["obs"].keys())
    packed = {k: torch.from_numpy(np.stack([s["obs"][k] for s in samples], axis=0)) for k in keys}
    packed["action"] = torch.tensor([s["action"] for s in samples], dtype=torch.long)
    packed["weight"] = torch.tensor([s["weight"] for s in samples], dtype=torch.float32)
    packed["round_won"] = torch.tensor([s["round_won"] for s in samples], dtype=torch.float32)
    packed["rem_wins"] = torch.tensor([s["rem_wins"] for s in samples], dtype=torch.float32)
    packed["final_wins"] = torch.tensor([s["final_wins"] for s in samples], dtype=torch.float32)
    packed["cat"] = [s["cat"] for s in samples]
    return packed


def train_bc(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = ShopEncoder("Reaper")
    train_s, val_s = build_bc_dataset(Path(args.runs), encoder, max_runs=args.max_runs, seed=args.seed)
    tr = _pack_split(train_s)
    va = _pack_split(val_s)
    del train_s, val_s

    model = BuyTransformerV1(
        encoder.cat.n_items,
        encoder.feat_table,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_model * 4,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[pretrain] BuyTransformerV1 params={n_params/1e6:.2f}M | device={device} | data_prep={time.perf_counter()-t0:.1f}s")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    n_tr = tr["action"].shape[0]
    n_va = va["action"].shape[0]
    steps_per_ep = max(1, (n_tr + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep, eta_min=args.lr * 0.05)

    obs_keys = [k for k in tr.keys() if k not in ("action", "weight", "round_won", "rem_wins", "final_wins", "cat")]
    best_val_loss = float("inf")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        tr_pol_loss = 0.0
        tr_aux_loss = 0.0
        tr_cnt = 0

        for start in range(0, n_tr, args.batch_size):
            idx = perm[start:start + args.batch_size]
            batch = {k: tr[k][idx].to(device, non_blocking=True) for k in obs_keys}
            act = tr["action"][idx].to(device, non_blocking=True)
            w = tr["weight"][idx].to(device, non_blocking=True)
            rw = tr["round_won"][idx].to(device, non_blocking=True)
            rem = tr["rem_wins"][idx].to(device, non_blocking=True)
            fw = tr["final_wins"][idx].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, val_pred, wr_logit, fw_pred = model(batch)
                # Label-smoothed CE over legal actions only
                log_p = F.log_softmax(logits.float(), dim=-1)
                nll = -log_p.gather(1, act.unsqueeze(1)).squeeze(1)
                legal_f = batch["action_mask"].float()
                smooth_nll = -(log_p * legal_f).sum(dim=-1) / legal_f.sum(dim=-1).clamp(min=1.0)
                pol_loss = (((1.0 - args.label_smoothing) * nll + args.label_smoothing * smooth_nll) * w).mean()

                val_loss = F.smooth_l1_loss(val_pred.float(), rem)
                wr_loss = F.binary_cross_entropy_with_logits(wr_logit.float(), rw)
                fw_loss = F.smooth_l1_loss(fw_pred.float(), fw)
                loss = pol_loss + 0.15 * val_loss + 0.25 * wr_loss + 0.10 * fw_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            bs = act.shape[0]
            tr_pol_loss += float(pol_loss.item()) * bs
            tr_aux_loss += float((val_loss + wr_loss + fw_loss).item()) * bs
            tr_cnt += bs

        # Validation
        model.eval()
        va_pol_loss = 0.0
        va_wr_acc = 0.0
        va_fw_mae = 0.0
        cat_ok = Counter()
        cat_tot = Counter()
        va_cats = va["cat"]
        with torch.no_grad():
            for start in range(0, n_va, args.batch_size):
                end = min(n_va, start + args.batch_size)
                batch = {k: va[k][start:end].to(device, non_blocking=True) for k in obs_keys}
                act = va["action"][start:end].to(device, non_blocking=True)
                rw = va["round_won"][start:end].to(device, non_blocking=True)
                fw = va["final_wins"][start:end].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits, val_pred, wr_logit, fw_pred = model(batch)
                nll = F.cross_entropy(logits.float(), act, reduction="sum")
                va_pol_loss += float(nll.item())
                pred = logits.argmax(dim=-1).cpu().tolist()
                truth = act.cpu().tolist()
                for j, (p, y) in enumerate(zip(pred, truth)):
                    c = va_cats[start + j]
                    cat_tot[c] += 1
                    if p == y:
                        cat_ok[c] += 1
                va_wr_acc += float(((wr_logit.float() > 0).float() == rw).float().sum().item())
                va_fw_mae += float((fw_pred.float() - fw).abs().sum().item())

        va_loss = va_pol_loss / max(n_va, 1)
        tot_acc = sum(cat_ok.values()) / max(n_va, 1)
        cat_str = " ".join(f"{c}={100*cat_ok[c]/max(cat_tot[c],1):.1f}%" for c in sorted(cat_tot))
        print(
            f"[BC ep {ep:02d}/{args.epochs}] tr_pol={tr_pol_loss/tr_cnt:.4f} | va_nll={va_loss:.4f} | "
            f"va_acc={100*tot_acc:.1f}% ({cat_str}) | wr_acc={100*va_wr_acc/n_va:.1f}% | fw_mae={va_fw_mae/n_va:.2f}"
        )
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": {
                        "num_items": encoder.cat.n_items,
                        "d_model": args.d_model,
                        "n_heads": args.n_heads,
                        "n_layers": args.n_layers,
                        "character": "Reaper",
                    },
                    "val_nll": va_loss,
                    "val_acc": tot_acc,
                    "epoch": ep,
                },
                out_path,
            )

    print(f"[pretrain] Saved best Reaper BC checkpoint -> {out_path} (best_val_nll={best_val_loss:.4f}, wall={time.perf_counter()-t0:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "output" / "backpack_v3" / "buy" / "reaper_runs_1110.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "output" / "backpack_v3" / "buy" / "checkpoints" / "buy_reaper_bc.pt"))
    ap.add_argument("--max-runs", type=int, default=4885)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    train_bc(ap.parse_args())


if __name__ == "__main__":
    main()
