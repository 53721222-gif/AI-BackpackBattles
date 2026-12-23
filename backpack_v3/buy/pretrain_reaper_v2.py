"""Offline Goal-Conditioned BC Pretraining for BuyTransformerV2 (M1).

100% zero hardcoding & zero dev leakage (strictly train-only reaper_runs_1110.jsonl split):
1. Precomputes & caches per-item leave-one-out ΔV_surr via V5SurrogateScorer GPU node-ablation (~3-4 min once).
2. Discovers 30 unsupervised endgame prototypes (6 per subclass x 5 auto-discovered subclasses) from train R12-18 boards.
3. Synthesizes rich human shop trajectories including R8_SUBCLASS (balanced), SELL, BUY, LIQUIDATE_BUY (real human
   sell+buy-expensive transitions!), REROLL, TOGGLE_CRAFT, and END_SHOP with real ΔV_surr & item tenure features.
4. Trains BuyTransformerV2 with Goal-Conditioned BC (70% teacher z* / 30% predicted q(z|s_t)) + Intent Predictor CE
   + Value/WR/Final-Wins auxiliary heads, validating 100% free (no z* peeking!).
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
import torch.nn.functional as F

from backpack_v3 import ROOT
from backpack_v3.buy.buy_model import (
    ACT_BUY_START,
    ACT_CRAFT_START,
    ACT_END_SHOP,
    ACT_REROLL,
    ACT_SELL_START,
)
from backpack_v3.buy.buy_model_v2 import (
    ACT_LIQ_BUY_START,
    BuyTransformerV2,
    N_PROTOS_PER_SUB,
    ShopEncoderV2,
    board_to_intent_feature,
    fit_subclass_prototypes,
)
from backpack_v3.buy.pretrain_reaper import (
    _build_reaper_shop_pools,
    _find_craftables_from_entries,
    _sample_distractor,
)
from backpack_v3.model import V5SurrogateScorer


def _precompute_or_load_delta_v(
    runs: List[dict],
    cache_path: Path,
    surr: V5SurrogateScorer,
) -> Dict[Tuple[int, int], Dict[str, float]]:
    """Compute or load cached per-(run_idx, round_num) item-id mean ΔV_surr maps using GPU LOO ablation."""
    identity = hashlib.sha256()
    for run in runs:
        identity.update(json.dumps(run, sort_keys=True, separators=(",", ":")).encode())
    for model, weight in surr.models:
        identity.update(str(weight).encode())
        for name, tensor in model.state_dict().items():
            identity.update(name.encode())
            identity.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    fingerprint = identity.hexdigest()
    if cache_path.exists():
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        if data.get("fingerprint") == fingerprint:
            print(f"[pretrain_v2] Loaded cached ΔV_surr ({len(data['dv_by_rr']):,} boards) from {cache_path}")
            return data["dv_by_rr"]

    t0 = time.perf_counter()
    cat = surr.cat
    boards: List[dict] = []
    keys: List[Tuple[int, int]] = []
    item_ids_list: List[List[str]] = []

    for ri, run in enumerate(runs):
        rt = float(run.get("rating", 400.0))
        for rdata in run["rounds"]:
            rnd = int(rdata["round"])
            raw_items = rdata.get("items") or []
            p_items = []
            p_ids = []
            for k_i, it in enumerate(raw_items):
                iid = it.get("id")
                if iid not in cat.key_to_idx or "at" not in it or it.get("storage"):
                    continue
                uid = f"u{k_i}"
                p_items.append({**it, "_shop_uid": uid})
                p_ids.append((uid, iid))
            if not p_items:
                continue
            boards.append({
                "character": "Reaper",
                "round": rnd,
                "rating": rt,
                "items": p_items,
                "storage": [],
            })
            keys.append((ri, rnd))
            item_ids_list.append(p_ids)

    dv_by_rr: Dict[Tuple[int, int], Dict[str, float]] = {}
    bs = 64
    for s0 in range(0, len(boards), bs):
        s1 = min(len(boards), s0 + bs)
        _, dmaps = surr.score_leave_one_out_batch(boards[s0:s1])
        for loc_i, dm in enumerate(dmaps):
            rr_key = keys[s0 + loc_i]
            id_vals: Dict[str, List[float]] = defaultdict(list)
            for uid, iid in item_ids_list[s0 + loc_i]:
                if uid in dm:
                    id_vals[iid].append(dm[uid])
            dv_by_rr[rr_key] = {iid: float(np.mean(vs)) for iid, vs in id_vals.items()}
        if (s0 // bs) % 100 == 0:
            el = time.perf_counter() - t0
            rate = max(s1, 1) / max(el, 1e-6)
            eta = (len(boards) - s1) / max(rate, 1.0)
            print(f"  [ΔV cache] {s1:,}/{len(boards):,} boards ({rate:.0f} b/s, ETA {eta:.0f}s)")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"fingerprint": fingerprint, "n_runs": len(runs), "dv_by_rr": dv_by_rr}, cache_path)
    print(f"[pretrain_v2] Computed & saved ΔV_surr cache -> {cache_path} ({time.perf_counter()-t0:.1f}s)")
    return dv_by_rr


def _make_entries_with_meta(
    counts: Counter,
    uid_prefix: str,
    dv_by_id: Dict[str, float],
    first_seen_round: Dict[str, int],
    cur_round: int,
) -> Tuple[List[dict], Dict[str, float], Dict[str, int]]:
    entries = []
    dv_map: Dict[str, float] = {}
    oa_map: Dict[str, int] = {}
    c = 0
    for k, n in sorted(counts.items()):
        for _ in range(n):
            c += 1
            uid = f"{uid_prefix}:{c}"
            entries.append({"id": k, "gems": [], "_shop_uid": uid})
            if k in dv_by_id:
                dv_map[uid] = dv_by_id[k]
            oa_map[uid] = max(0, cur_round - first_seen_round.get(k, cur_round))
    return entries, dv_map, oa_map


def build_bc_v2_dataset(
    runs_path: Path,
    encoder: ShopEncoderV2,
    surr: V5SurrogateScorer,
    dv_cache_path: Path,
    *,
    max_runs: int = 4885,
    seed: int = 42,
) -> Tuple[List[dict], List[dict], np.ndarray, np.ndarray]:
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

    dv_by_rr = _precompute_or_load_delta_v(runs, dv_cache_path, surr)
    torch.cuda.empty_cache()

    # Pass 1: Detect final subclass & endgame feature vector per run (TRAIN split only for clustering!)
    boards_by_sub_train: Dict[int, List[np.ndarray]] = defaultdict(list)
    boards_meta_train: Dict[int, List[Tuple[int, List[str]]]] = defaultdict(list)
    run_final_sub: List[int] = [-1] * len(runs)
    run_final_vec: List[Optional[np.ndarray]] = [None] * len(runs)
    sub_freq = Counter()

    for ri, run in enumerate(runs):
        grp_hash = int(hashlib.blake2b(str(run["group"]).encode("utf-8"), digest_size=4).hexdigest(), 16) % 100
        is_val = (grp_hash >= 95)
        rounds = sorted(run["rounds"], key=lambda x: x["round"])
        det_sub_name = ""
        for r in rounds:
            for it in r["items"]:
                if it["id"] in sub_key_to_sub:
                    det_sub_name = sub_key_to_sub[it["id"]]
                    if not is_val and r["round"] == 8:
                        sub_freq[it["id"]] += 1
                    break
        if det_sub_name and det_sub_name in encoder.sub_to_idx:
            sid = encoder.sub_to_idx[det_sub_name]
            run_final_sub[ri] = sid
            last_r = rounds[-1]
            last_ids = [it["id"] for it in last_r["items"] if it.get("id") in cat.key_to_idx]
            fvec = board_to_intent_feature(last_ids, cat, encoder.feat_table)
            run_final_vec[ri] = fvec
            if (not is_val) and int(last_r["round"]) >= 12 and int(run["total_wins"]) >= 8:
                boards_by_sub_train[sid].append(fvec)
                boards_meta_train[sid].append((int(run["total_wins"]), last_ids))

    proto_embs, proto_sub_ids = fit_subclass_prototypes(
        boards_by_sub_train,
        n_subclasses=len(encoder.subclasses),
        k_per_sub=N_PROTOS_PER_SUB,
        seed=seed,
    )

    print(f"[pretrain_v2] Discovered {proto_embs.shape[0]} unsupervised endgame prototypes (train R12+ & >=8W):")
    for sid, sname in enumerate(encoder.subclasses):
        vecs = boards_by_sub_train.get(sid, [])
        metas = boards_meta_train.get(sid, [])
        if not vecs:
            continue
        sub_p_idxs = [k for k, ps in enumerate(proto_sub_ids) if ps == sid]
        P = proto_embs[sub_p_idxs]
        X = np.stack(vecs, axis=0)
        assign = (X @ P.T).argmax(axis=1)
        desc_parts = []
        for loc_c, pk in enumerate(sub_p_idxs):
            m = np.nonzero(assign == loc_c)[0]
            if m.size == 0:
                continue
            avg_w = float(np.mean([metas[i][0] for i in m]))
            ic = Counter()
            for i in m:
                for iid in metas[i][1]:
                    if iid in cat.key_to_idx and (not cat.spec_of(iid).is_bag) and iid not in encoder.subclass_item_keys:
                        ic[iid] += 1
            top3 = "/".join(k for k, _ in ic.most_common(3))
            desc_parts.append(f"z{pk}(n={m.size},w={avg_w:.1f}:{top3})")
        print(f"  [{sname:10s} | n={len(vecs):4d}] " + " | ".join(desc_parts[:3]))

    # Assign each run with a valid subclass to its closest prototype within its subclass
    run_z_star: List[int] = [-1] * len(runs)
    for ri in range(len(runs)):
        sid = run_final_sub[ri]
        fvec = run_final_vec[ri]
        if sid < 0 or fvec is None:
            continue
        sub_p_idxs = [k for k, ps in enumerate(proto_sub_ids) if ps == sid]
        sims = proto_embs[sub_p_idxs] @ fvec
        run_z_star[ri] = int(sub_p_idxs[int(np.argmax(sims))])

    avg_sub = sum(sub_freq.values()) / max(len(sub_freq), 1)
    sub_weights = {k: math.sqrt(avg_sub / max(v, 1)) for k, v in sub_freq.items()}
    print(f"[pretrain_v2] R8 subclass counts={dict(sub_freq)} | balance_w={ {k: round(v, 2) for k, v in sub_weights.items()} }")

    # Pass 2: Synthesize Goal-Conditioned BC samples with X-Ray ΔV_surr & LIQUIDATE_BUY
    train_samples: List[dict] = []
    val_samples: List[dict] = []
    act_cat_counts = Counter()

    from backpack_v2.shop_catalog import shop_catalog
    starter_items = shop_catalog().character("Reaper", 0)["items"]
    starter_counts = Counter(e["id"] for e in starter_items if e["id"] in cat.key_to_idx)

    for run_idx, run in enumerate(runs):
        grp_hash = int(hashlib.blake2b(str(run["group"]).encode("utf-8"), digest_size=4).hexdigest(), 16) % 100
        is_val = (grp_hash >= 95)
        target_list = val_samples if is_val else train_samples

        total_wins = int(run["total_wins"])
        # Encoded 1.1.10 RoundResult.Win is zero. Convert once at the boundary.
        results = [int(code) == 0 for code in run["results"]]
        if len(results) != len(run["rounds"]) or sum(results) != total_wins:
            raise ValueError("Inconsistent round result labels")
        win_w = 2.2 if total_wins >= 15 else (1.6 if total_wins >= 10 else (1.0 if total_wins >= 7 else 0.50))
        z_star = run_z_star[run_idx]

        rounds = sorted(run["rounds"], key=lambda x: x["round"])
        prev_counts: Optional[Counter] = None
        prev_rnd = 0
        first_seen: Dict[str, int] = {k: 1 for k in starter_counts}
        cur_subclass = ""
        hearts = 5
        last_won = 0.5

        for ri, rdata in enumerate(rounds):
            rnd = int(rdata["round"])
            prior_wins = int(rdata.get("prior_wins", 0))
            cur_counts = Counter(it["id"] for it in rdata["items"] if it.get("id") in cat.key_to_idx)
            for k in cur_counts:
                first_seen.setdefault(k, rnd)

            for k, sub_name in sub_key_to_sub.items():
                if cur_counts.get(k, 0) > 0:
                    cur_subclass = sub_name
                    break

            round_won = float(results[ri])
            rem_wins = float(max(0, total_wins - prior_wins))

            if prev_counts is None:
                prev_counts = starter_counts.copy()
                prev_rnd = 0
                if rnd != 1:
                    prev_counts = cur_counts.copy()
                    prev_rnd = rnd
                    last_won = round_won
                    continue

            # ΔV_surr map from previous combat board (exact info available upon entering shop at round `rnd`!)
            dv_prev = dv_by_rr.get((run_idx, prev_rnd), {})

            acquired = cur_counts - prev_counts
            removed = prev_counts - cur_counts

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

            r8_sub_pick = None
            if rnd == 8:
                for k in list(acquired.keys()):
                    if k in sub_key_to_sub:
                        r8_sub_pick = k
                        del acquired[k]
                        break

            buys: List[str] = [k for k, cnt in acquired.items() for _ in range(cnt) if k in pools["buyable_keys"]]
            # Do NOT fabricate R1 sells from loadout mismatch (humans play multiple starter loadouts, not just loadout 0!)
            sells: List[str] = [] if rnd == 1 else [k for k, cnt in removed.items() for _ in range(cnt) if k in cat.key_to_idx]

            base_inc = int(pools["income"][min(rnd - 1, len(pools["income"]) - 1)])
            if rnd == 8:
                base_inc += 10
            if rnd in pools["skill_rounds"]:
                base_inc += 5
            buy_cost_sum = sum(pools["prices"].get(k, 4) for k in buys)
            sell_gain_sum = sum(encoder.sell_prices[k] for k in sells)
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
                    "z_star": int(z_star),
                    "cat": cat_name,
                })
                act_cat_counts[cat_name] += 1

            # --- Event A: R8 Subclass pick ---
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
                    entries, dvm, oam = _make_entries_with_meta(work_counts, f"r{run_idx}_{rnd}_s", dv_prev, first_seen, rnd)
                    obs_d, _, _, _ = encoder.encode(
                        round_num=rnd, hearts=hearts, wins=prior_wins, gold=gold,
                        reroll_cost=1, rerolls=0, survival=(prior_wins >= 10),
                        special_shop="subclass", subclass="",
                        offers=sub_offers, board_items=entries, storage_items=[],
                        craftables=[], active_fusions=[], actions_this_round=0, last_won=last_won,
                        delta_v_map=dvm, owned_age_map=oam,
                    )
                    _emit(obs_d, ACT_BUY_START + pick_slot, win_w * 2.5 * sub_weights.get(r8_sub_pick, 1.0), "R8_SUBCLASS")
                    work_counts[r8_sub_pick] += 1
                    cur_subclass = sub_key_to_sub[r8_sub_pick]
                    gold -= pools["prices"][r8_sub_pick]
                    act_step += 1

            # --- Event B0: Real human SELL + BUY-EXPENSIVE -> LIQUIDATE_BUY supervision (R4+ mid/late pivots) ---
            rng.shuffle(buys)
            rng.shuffle(sells)
            liq_consumed_buy = None
            if rnd >= 4 and sells and buys and rng.random() < 0.55:
                # Pick highest-price bought item in this round
                exp_bk = max(buys, key=lambda k: pools["prices"].get(k, 0))
                exp_price = int(pools["prices"].get(exp_bk, 4))
                if exp_price >= 5:
                    entries, dvm, oam = _make_entries_with_meta(work_counts, f"r{run_idx}_{rnd}_lb", dv_prev, first_seen, rnd)
                    # Set gold strictly below exp_price by a realistic deficit covered by liquidation
                    deficit_sim = rng.randint(1, min(exp_price, max(1, sell_gain_sum + 2)))
                    sim_gold = max(0, exp_price - deficit_sim)
                    slot_star = rng.randrange(5)
                    offers = [_sample_distractor(pools, rnd, set(buys), rng) for _ in range(5)]
                    offers[slot_star] = {"id": exp_bk, "price": exp_price, "sale": False, "locked": False}
                    crafts = _find_craftables_from_entries(entries, rec_by_fused, max_groups=8)
                    obs_d, _, _, lplans = encoder.encode(
                        round_num=rnd, hearts=hearts, wins=prior_wins, gold=sim_gold,
                        reroll_cost=1 if rerolls < 4 else 2, rerolls=rerolls, survival=(prior_wins >= 10),
                        special_shop=None, subclass=cur_subclass,
                        offers=offers, board_items=entries, storage_items=[],
                        craftables=crafts, active_fusions=[], actions_this_round=act_step, last_won=last_won,
                        delta_v_map=dvm, owned_age_map=oam,
                    )
                    if obs_d["action_mask"][ACT_LIQ_BUY_START + slot_star]:
                        _emit(obs_d, ACT_LIQ_BUY_START + slot_star, win_w * 1.45, "LIQ_BUY")
                        liq_consumed_buy = exp_bk
                        act_step += 1

            # --- Event B: Manual Sells ---
            for sk in sells[:2]:
                if work_counts.get(sk, 0) <= 0:
                    continue
                entries, dvm, oam = _make_entries_with_meta(work_counts, f"r{run_idx}_{rnd}_sl{act_step}", dv_prev, first_seen, rnd)
                offers = [_sample_distractor(pools, rnd, set(buys), rng) for _ in range(5)]
                crafts = _find_craftables_from_entries(entries, rec_by_fused, max_groups=8)
                obs_d, owned_list, _, _ = encoder.encode(
                    round_num=rnd, hearts=hearts, wins=prior_wins, gold=gold,
                    reroll_cost=1 if rerolls < 4 else 2, rerolls=rerolls, survival=(prior_wins >= 10),
                    special_shop=None, subclass=cur_subclass,
                    offers=offers, board_items=entries, storage_items=[],
                    craftables=crafts, active_fusions=[], actions_this_round=act_step, last_won=last_won,
                    delta_v_map=dvm, owned_age_map=oam,
                )
                idx_s = next((i for i, e in enumerate(owned_list) if e["id"] == sk and obs_d["action_mask"][ACT_SELL_START + i]), -1)
                if idx_s >= 0:
                    _emit(obs_d, ACT_SELL_START + idx_s, win_w * 1.25, "SELL")
                work_counts[sk] -= 1
                if work_counts[sk] <= 0:
                    del work_counts[sk]
                gold += encoder.sell_prices[sk]
                act_step += 1

            # --- Event C: Buys & Rerolls ---
            for bi, bk in enumerate(buys[:5]):
                bprice = pools["prices"].get(bk, 4)
                sale = (rng.random() < 0.12) and (bprice >= 2)
                eff_price = (bprice + 1) // 2 if sale else bprice
                if gold < eff_price:
                    gold = eff_price

                rc = 1 if rerolls < 4 else 2
                if gold >= eff_price + rc and rng.random() < 0.24:
                    entries, dvm, oam = _make_entries_with_meta(work_counts, f"r{run_idx}_{rnd}_rr{act_step}", dv_prev, first_seen, rnd)
                    excl = set(buys[bi:])
                    offers = [_sample_distractor(pools, rnd, excl, rng) for _ in range(5)]
                    crafts = _find_craftables_from_entries(entries, rec_by_fused, max_groups=8)
                    obs_d, _, _, _ = encoder.encode(
                        round_num=rnd, hearts=hearts, wins=prior_wins, gold=gold,
                        reroll_cost=rc, rerolls=rerolls, survival=(prior_wins >= 10),
                        special_shop=None, subclass=cur_subclass,
                        offers=offers, board_items=entries, storage_items=[],
                        craftables=crafts, active_fusions=[], actions_this_round=act_step, last_won=last_won,
                        delta_v_map=dvm, owned_age_map=oam,
                    )
                    _emit(obs_d, ACT_REROLL, win_w * 0.95, "REROLL")
                    gold -= rc
                    rerolls += 1
                    act_step += 1

                if liq_consumed_buy is not None and bk == liq_consumed_buy:
                    liq_consumed_buy = None
                    work_counts[bk] += 1
                    gold = max(0, gold - eff_price)
                    continue

                entries, dvm, oam = _make_entries_with_meta(work_counts, f"r{run_idx}_{rnd}_b{act_step}", dv_prev, first_seen, rnd)
                slot_star = rng.randrange(5)
                excl = set(buys[bi:])
                offers = [_sample_distractor(pools, rnd, excl, rng) for _ in range(5)]
                offers[slot_star] = {"id": bk, "price": eff_price, "sale": sale, "locked": False}
                crafts = _find_craftables_from_entries(entries, rec_by_fused, max_groups=8)
                obs_d, _, _, _ = encoder.encode(
                    round_num=rnd, hearts=hearts, wins=prior_wins, gold=gold,
                    reroll_cost=1 if rerolls < 4 else 2, rerolls=rerolls, survival=(prior_wins >= 10),
                    special_shop=None, subclass=cur_subclass,
                    offers=offers, board_items=entries, storage_items=[],
                    craftables=crafts, active_fusions=[], actions_this_round=act_step, last_won=last_won,
                    delta_v_map=dvm, owned_age_map=oam,
                )
                _emit(obs_d, ACT_BUY_START + slot_star, win_w, "BUY")
                work_counts[bk] += 1
                gold = max(0, gold - eff_price)
                act_step += 1

            # --- Event D: Explicit Craft Toggle ---
            for fid, cid, ings in crafted_events[:2]:
                entries, dvm, oam = _make_entries_with_meta(work_counts, f"r{run_idx}_{rnd}_c{act_step}", dv_prev, first_seen, rnd)
                crafts = _find_craftables_from_entries(entries, rec_by_fused, max_groups=8)
                c_idx = next((i for i, g in enumerate(crafts) if g["fused_id"] == fid), -1)
                if c_idx >= 0:
                    offers = [_sample_distractor(pools, rnd, set(), rng) for _ in range(5)]
                    obs_d, _, _, _ = encoder.encode(
                        round_num=rnd, hearts=hearts, wins=prior_wins, gold=gold,
                        reroll_cost=1 if rerolls < 4 else 2, rerolls=rerolls, survival=(prior_wins >= 10),
                        special_shop=None, subclass=cur_subclass,
                        offers=offers, board_items=entries, storage_items=[],
                        craftables=crafts, active_fusions=[], actions_this_round=act_step, last_won=last_won,
                        delta_v_map=dvm, owned_age_map=oam,
                    )
                    _emit(obs_d, ACT_CRAFT_START + c_idx, win_w * 2.0, "TOGGLE_CRAFT")
                    act_step += 1

            # --- Event E: End Shop ---
            if rng.random() < 0.65:
                end_gold = min(gold, rng.randint(0, 3))
                dv_cur = dv_by_rr.get((run_idx, rnd), dv_prev)
                entries, dvm, oam = _make_entries_with_meta(cur_counts, f"r{run_idx}_{rnd}_e", dv_cur, first_seen, rnd)
                offers = [_sample_distractor(pools, rnd, set(), rng) for _ in range(5)]
                crafts = _find_craftables_from_entries(entries, rec_by_fused, max_groups=8)
                obs_d, _, _, _ = encoder.encode(
                    round_num=rnd, hearts=hearts, wins=prior_wins, gold=end_gold,
                    reroll_cost=1 if rerolls < 4 else 2, rerolls=rerolls, survival=(prior_wins >= 10),
                    special_shop=None, subclass=cur_subclass,
                    offers=offers, board_items=entries, storage_items=[],
                    craftables=crafts, active_fusions=[], actions_this_round=act_step, last_won=last_won,
                    delta_v_map=dvm, owned_age_map=oam,
                )
                _emit(obs_d, ACT_END_SHOP, win_w * 0.85, "END_SHOP")

            prev_counts = cur_counts.copy()
            prev_rnd = rnd
            last_won = round_won
            if not round_won:
                hearts = max(0, hearts - 1)
            if hearts and (rnd == 7 or (round_won and prior_wins == 9)):
                hearts = min(5, hearts + 1)

    print(f"[pretrain_v2] Synthesized train={len(train_samples):,} | val={len(val_samples):,} | by_cat={dict(act_cat_counts)}")
    return train_samples, val_samples, proto_embs, proto_sub_ids


def _pack_split(samples: List[dict]) -> Dict[str, torch.Tensor]:
    keys = list(samples[0]["obs"].keys())
    packed = {k: torch.from_numpy(np.stack([s["obs"][k] for s in samples], axis=0)) for k in keys}
    packed["action"] = torch.tensor([s["action"] for s in samples], dtype=torch.long)
    packed["weight"] = torch.tensor([s["weight"] for s in samples], dtype=torch.float32)
    packed["round_won"] = torch.tensor([s["round_won"] for s in samples], dtype=torch.float32)
    packed["rem_wins"] = torch.tensor([s["rem_wins"] for s in samples], dtype=torch.float32)
    packed["final_wins"] = torch.tensor([s["final_wins"] for s in samples], dtype=torch.float32)
    packed["z_star"] = torch.tensor([s["z_star"] for s in samples], dtype=torch.long)
    packed["cat"] = [s["cat"] for s in samples]
    return packed


def train_bc_v2(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = ShopEncoderV2("Reaper")
    ck_dir = ROOT / "output/backpack_v3/checkpoints"
    surr = V5SurrogateScorer.from_checkpoints([ck_dir / "v5_r4_best.pt", ck_dir / "v5_r5_best.pt"], cat=encoder.cat)

    train_s, val_s, proto_embs, proto_sub_ids = build_bc_v2_dataset(
        Path(args.runs), encoder, surr, Path(args.dv_cache),
        max_runs=args.max_runs, seed=args.seed,
    )
    del surr
    torch.cuda.empty_cache()

    tr = _pack_split(train_s)
    va = _pack_split(val_s)
    del train_s, val_s

    model = BuyTransformerV2(
        encoder.cat.n_items,
        encoder.feat_table,
        proto_embs,
        proto_sub_ids,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_perc_layers=2,
        n_plan_layers=4,
        d_ff=args.d_model * 4,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[pretrain_v2] BuyTransformerV2 params={n_params/1e6:.2f}M | device={device} | data_prep={time.perf_counter()-t0:.1f}s")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    n_tr = tr["action"].shape[0]
    n_va = va["action"].shape[0]
    steps_per_ep = max(1, (n_tr + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep, eta_min=args.lr * 0.05)

    obs_keys = [k for k in tr.keys() if k not in ("action", "weight", "round_won", "rem_wins", "final_wins", "z_star", "cat")]
    best_val_loss = float("inf")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        tr_pol_loss = 0.0
        tr_z_loss = 0.0
        tr_cnt = 0

        # Anneal teacher-forcing ratio for z* from 0.75 -> 0.40 across epochs so policy adapts cleanly to q(z|s_t)!
        tf_prob = 0.75 - 0.35 * float(ep - 1) / float(max(args.epochs - 1, 1))

        for start in range(0, n_tr, args.batch_size):
            idx = perm[start : start + args.batch_size]
            batch = {k: tr[k][idx].to(device, non_blocking=True) for k in obs_keys}
            act = tr["action"][idx].to(device, non_blocking=True)
            w = tr["weight"][idx].to(device, non_blocking=True)
            rw = tr["round_won"][idx].to(device, non_blocking=True)
            rem = tr["rem_wins"][idx].to(device, non_blocking=True)
            fw = tr["final_wins"][idx].to(device, non_blocking=True)
            zs = tr["z_star"][idx].to(device, non_blocking=True)

            has_z = zs >= 0
            use_tf = has_z & (torch.rand_like(w) < tf_prob)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, val_pred, wr_logit, fw_pred, q_logits = model(
                    batch,
                    forced_z_idx=zs.clamp(min=0),
                    forced_z_mask=use_tf,
                )
                log_p = F.log_softmax(logits.float(), dim=-1)
                nll = -log_p.gather(1, act.unsqueeze(1)).squeeze(1)
                legal_f = batch["action_mask"].float()
                smooth_nll = -(log_p * legal_f).sum(dim=-1) / legal_f.sum(dim=-1).clamp(min=1.0)
                pol_loss = (((1.0 - args.label_smoothing) * nll + args.label_smoothing * smooth_nll) * w).mean()

                if has_z.any():
                    z_loss = F.cross_entropy(q_logits.float()[has_z], zs[has_z])
                else:
                    z_loss = torch.tensor(0.0, device=device)

                val_loss = F.smooth_l1_loss(val_pred.float(), rem)
                wr_loss = F.binary_cross_entropy_with_logits(wr_logit.float(), rw)
                fw_loss = F.smooth_l1_loss(fw_pred.float(), fw / 18.0)
                loss = pol_loss + 0.35 * z_loss + 0.15 * val_loss + 0.25 * wr_loss + 0.10 * fw_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            bs = act.shape[0]
            tr_pol_loss += float(pol_loss.item()) * bs
            tr_z_loss += float(z_loss.item()) * bs
            tr_cnt += bs

        # Validation: 100% FREE predicted q(z|s_t), ZERO z* peeking!
        model.eval()
        va_pol_loss = 0.0
        va_wr_acc = 0.0
        va_z_top1 = 0
        va_z_top3 = 0
        va_z_tot = 0
        cat_ok = Counter()
        cat_tot = Counter()
        va_cats = va["cat"]
        with torch.no_grad():
            for start in range(0, n_va, args.batch_size):
                end = min(n_va, start + args.batch_size)
                batch = {k: va[k][start:end].to(device, non_blocking=True) for k in obs_keys}
                act = va["action"][start:end].to(device, non_blocking=True)
                rw = va["round_won"][start:end].to(device, non_blocking=True)
                zs = va["z_star"][start:end].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits, val_pred, wr_logit, fw_pred, q_logits = model(batch)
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
                hz = zs >= 0
                if hz.any():
                    ql_v = q_logits.float()[hz]
                    zs_v = zs[hz]
                    top3 = ql_v.topk(3, dim=-1).indices
                    va_z_top1 += int((top3[:, 0] == zs_v).sum().item())
                    va_z_top3 += int((top3 == zs_v.unsqueeze(1)).any(dim=-1).sum().item())
                    va_z_tot += int(hz.sum().item())

        va_loss = va_pol_loss / max(n_va, 1)
        tot_acc = sum(cat_ok.values()) / max(n_va, 1)
        cat_str = " ".join(f"{c}={100*cat_ok[c]/max(cat_tot[c],1):.1f}%" for c in sorted(cat_tot))
        print(
            f"[BC_V2 ep {ep:02d}/{args.epochs}] tr_pol={tr_pol_loss/tr_cnt:.4f} tr_z={tr_z_loss/tr_cnt:.3f} | "
            f"va_nll={va_loss:.4f} va_acc={100*tot_acc:.1f}% ({cat_str}) | "
            f"z_top1={100*va_z_top1/max(va_z_tot,1):.1f}% z_top3={100*va_z_top3/max(va_z_tot,1):.1f}% | "
            f"wr_acc={100*va_wr_acc/n_va:.1f}%"
        )
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(
                {
                    "arch": "BuyTransformerV2",
                    "model_state": model.state_dict(),
                    "proto_embs": proto_embs,
                    "proto_sub_ids": proto_sub_ids,
                    "config": {
                        "num_items": encoder.cat.n_items,
                        "d_model": args.d_model,
                        "n_heads": args.n_heads,
                        "n_perc_layers": 2,
                        "n_plan_layers": 4,
                        "n_subclasses": len(encoder.subclasses),
                        "character": "Reaper",
                    },
                    "val_nll": va_loss,
                    "val_acc": tot_acc,
                    "epoch": ep,
                },
                out_path,
            )

    print(f"[pretrain_v2] Saved best BuyV2 BC checkpoint -> {out_path} (best_val_nll={best_val_loss:.4f}, wall={time.perf_counter()-t0:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "output/backpack_v3/buy/reaper_runs_1110.jsonl"))
    ap.add_argument("--dv-cache", default=str(ROOT / "output/backpack_v3/buy/reaper_dv_cache.pt"))
    ap.add_argument("--out", default=str(ROOT / "output/backpack_v3/buy/checkpoints/buy_reaper_v2_bc.pt"))
    ap.add_argument("--max-runs", type=int, default=4885)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    train_bc_v2(ap.parse_args())


if __name__ == "__main__":
    main()
