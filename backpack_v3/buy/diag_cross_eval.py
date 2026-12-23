"""Step A + Step B Cross-Diagnostic Loss Attribution Suite (A / B / C / D / E) on v0.7.8.

Scientifically isolates EXACTLY where points are lost between current Buy+Place AI (ladder_v2 & ladder_v3)
and Master+ human performance, with zero hardcoding and zero test/seed leakage:
- E: Authentic RunDatabase.gd matchmaking (prior_wins + rating) & Official Game.gd Net Rating (350 / 400 start)
- A: Fixed Buy, Fast vs Slow Placement WR gap (PPO-Fast vs FastDirect-v2 vs Online-Rerank)
- B: Fixed Plans, Buy-Selection Loss caused by Fast Placement: Q_slow(aS)-Q_slow(aF) AND Q_fast(aS)-Q_fast(aF)
- C: Candidate Recall Gap: P_old (policy plans) vs P_old U P_aug (+ cross-policy, R8 all-subclasses, recipe,
     sale/econ/bag, sell-old-buy-rare, reroll, human train-corpus transition retrieval)
- D: Myopic Current-Round WR vs 3-Round Continuation Horizon Value (paired fresh independent rollouts)
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from backpack_v3 import ROOT
from backpack_v3.affinity_placer import FastAffinityPlacer
from backpack_v3.batch_direct import BatchDirectPlacer
from backpack_v3.buy.buy_model import (
    ACT_BUY_START,
    ACT_CRAFT_START,
    ACT_END_SHOP,
    ACT_LOCK_START,
    ACT_REROLL,
    ACT_SELL_START,
    ACT_SHOPMOD_START,
    BuyTransformerV1,
    ShopEncoder,
    collate_shop_obs,
    recipe_offer_signals,
)
from backpack_v3.buy.fast_shop import FastShopEnv
from backpack_v3.buy.ladder_rules import AuthenticMatchmaker, episode_rating_deltas
from backpack_v3.buy.train_ppo import _subclass_entropy
from backpack_v3.buy.vec_env import LadderOpponentBank
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.model import V5SurrogateScorer
from backpack_v3.sim_backend import assemble_for_sim_v3, get_v3_simulator
from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy

ROUND_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("R1-2", 1, 2),
    ("R3-5", 3, 5),
    ("R6-7", 6, 7),
    ("R8", 8, 8),
    ("R9-12", 9, 12),
    ("R13-18", 13, 18),
)


def bucket_of(rnd: int) -> str:
    for name, lo, hi in ROUND_BUCKETS:
        if lo <= rnd <= hi:
            return name
    return "R13-18"


def load_buy_model(ckpt_path: Path, encoder: ShopEncoder, device: torch.device) -> BuyTransformerV1:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {"d_model": 256, "n_heads": 8, "n_layers": 6})
    net = BuyTransformerV1(
        encoder.cat.n_items, encoder.feat_table,
        d_model=int(cfg["d_model"]), n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]), d_ff=int(cfg["d_model"]) * 4,
    ).to(device)
    net.load_state_dict(ck["model_state"])
    net.eval()
    return net


class HumanTransitionRetriever:
    """Zero-hardcoding train-only transition index P(future_item | current_items, round_bucket)."""

    def __init__(self, jsonl_path: Path, dev_bank: LadderOpponentBank, cat):
        # Strictly exclude any run ID appearing in dev_bank!
        dev_runs = set()
        for tmap in dev_bank.opps.values():
            for boards in tmap.values():
                for b in boards:
                    if b.get("run"):
                        dev_runs.add(b["run"])

        # Count P(future_key in r+1..r+3) and P(future_key | cur_key) by round bucket
        self.bucket_total: Dict[str, int] = Counter()
        self.future_marg: Dict[str, Counter] = defaultdict(Counter)
        self.cur_count: Dict[str, Counter] = defaultdict(Counter)
        self.co_occur: Dict[str, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))

        n_used = 0
        if jsonl_path.exists():
            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    if rec.get("run") in dev_runs:
                        continue
                    if float(rec.get("rating", 0.0)) < 300.0:
                        continue
                    n_used += 1
                    rounds = rec.get("rounds") or []
                    by_r = {}
                    for rd in rounds:
                        r = int(rd.get("round", 0))
                        its = {
                            it["id"] for it in (rd.get("items") or [])
                            if it.get("id") in cat.key_to_idx and not cat.spec_of(it["id"]).is_bag
                        }
                        if its:
                            by_r[r] = its
                    for r, cur_set in by_r.items():
                        bkt = bucket_of(r)
                        fut_set = set()
                        for fr in (r + 1, r + 2, r + 3):
                            if fr in by_r:
                                fut_set |= by_r[fr]
                        if not fut_set:
                            continue
                        self.bucket_total[bkt] += 1
                        for fk in fut_set:
                            self.future_marg[bkt][fk] += 1
                        for ck in cur_set:
                            self.cur_count[bkt][ck] += 1
                            co_c = self.co_occur[bkt][ck]
                            for fk in fut_set:
                                co_c[fk] += 1
        self.n_runs_used = n_used

    def score_offer(self, rnd: int, owned_keys: Sequence[str], offer_key: str) -> float:
        bkt = bucket_of(rnd)
        tot = float(self.bucket_total.get(bkt, 0))
        if tot < 20:
            return 0.0
        marg = (self.future_marg[bkt].get(offer_key, 0) + 1.0) / (tot + 20.0)
        uniq = list(set(owned_keys))
        if not uniq:
            return math.log(marg + 1e-6)
        lifts = []
        for ck in uniq:
            cc = self.cur_count[bkt].get(ck, 0)
            if cc < 10:
                continue
            p_cond = (self.co_occur[bkt][ck].get(offer_key, 0) + 1.0) / (cc + 10.0)
            lifts.append(math.log((p_cond + 1e-6) / (marg + 1e-6)))
        if not lifts:
            return math.log(marg + 1e-6)
        # Top-3 strongest synergy lifts + marginal log-prob
        lifts.sort(reverse=True)
        return float(np.mean(lifts[:3])) + 0.35 * math.log(marg + 1e-6)


def encode_single(
    env: FastShopEnv,
    encoder: ShopEncoder,
    *,
    actions_this_round: int = 0,
    last_won: float = 0.5,
    locked_toggled: Sequence[int] = (),
    smod_toggled: Sequence[str] = (),
    craft_toggled: int = 0,
):
    offers = [
        None if o is None else {"id": o.item, "price": o.price, "sale": o.sale, "locked": o.locked}
        for o in env.offers
    ]
    craftables = env.list_craftable_recipes(max_groups=8)
    obs, owned_list, craft_list = encoder.encode(
        round_num=env.progress.round,
        hearts=env.progress.hearts,
        wins=env.progress.wins,
        gold=env.progress.gold,
        reroll_cost=env.reroll_cost(),
        rerolls=env.rerolls,
        survival=env.progress.survival,
        special_shop=env.special,
        subclass=env.subclass,
        offers=offers,
        board_items=env.items,
        storage_items=env.storage,
        craftables=craftables,
        active_fusions=env.active_fusions,
        actions_this_round=actions_this_round,
        last_won=last_won,
        board_wr_est=0.5,
        locked_toggled_slots=locked_toggled,
        shop_mod_toggled_uids=smod_toggled,
        craft_toggled_count=craft_toggled,
    )
    return obs, owned_list, craft_list


def apply_shop_action(
    env: FastShopEnv,
    act: int,
    owned_list: List[dict],
    craft_list: List[dict],
    locked_toggled: set,
    smod_toggled: set,
) -> Tuple[bool, int]:
    """Execute one legal shop action on FastShopEnv. Returns (ended_shop, craft_toggled_delta)."""
    if act == ACT_END_SHOP:
        return True, 0
    if ACT_BUY_START <= act < ACT_LOCK_START:
        env.buy(act - ACT_BUY_START)
        return False, 0
    if ACT_LOCK_START <= act < ACT_REROLL:
        slot = act - ACT_LOCK_START
        env.lock(slot)
        locked_toggled.add(slot)
        return False, 0
    if act == ACT_REROLL:
        env.reroll()
        locked_toggled.clear()
        return False, 0
    if ACT_SELL_START <= act < ACT_CRAFT_START:
        idx = act - ACT_SELL_START
        if idx < len(owned_list):
            env.sell_uid(owned_list[idx]["_shop_uid"])
            smod_toggled.clear()
        return False, 0
    if ACT_CRAFT_START <= act < ACT_SHOPMOD_START:
        idx = act - ACT_CRAFT_START
        if idx < len(craft_list):
            env.toggle_craft(craft_list[idx])
            return False, 1
        return False, 0
    if ACT_SHOPMOD_START <= act < ACT_SHOPMOD_START + 48:
        idx = act - ACT_SHOPMOD_START
        if idx < len(owned_list):
            uid = owned_list[idx]["_shop_uid"]
            env.toggle_shop_mod(uid)
            smod_toggled.add(uid)
        return False, 0
    return True, 0


@torch.no_grad()
def finish_shop_with_policy(
    env: FastShopEnv,
    model: BuyTransformerV1,
    encoder: ShopEncoder,
    device: torch.device,
    *,
    temperature: float = 0.0,
    max_steps: int = 32,
    rng: Optional[random.Random] = None,
    last_won: float = 0.5,
) -> None:
    """Drive a FastShopEnv to END_SHOP using `model`."""
    locked_t = set()
    smod_t = set()
    craft_c = 0
    for step in range(max_steps):
        obs, owned_l, craft_l = encode_single(
            env, encoder,
            actions_this_round=step, last_won=last_won,
            locked_toggled=locked_t, smod_toggled=smod_t, craft_toggled=craft_c,
        )
        batch = collate_shop_obs([obs], device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _, _, _ = model(batch)
        lf = logits[0].float()
        if temperature <= 1e-4:
            act = int(lf.argmax().item())
        else:
            probs = F.softmax(lf / float(temperature), dim=-1).cpu().numpy()
            if rng is not None:
                u = rng.random()
                acc = 0.0
                act = len(probs) - 1
                for i, p in enumerate(probs):
                    acc += float(p)
                    if u <= acc:
                        act = i
                        break
            else:
                act = int(torch.multinomial(F.softmax(lf / float(temperature), dim=-1), 1).item())
        ended, dc = apply_shop_action(env, act, owned_l, craft_l, locked_t, smod_t)
        craft_c += dc
        if ended:
            break


def state_signature(env: FastShopEnv) -> tuple:
    """Signature for deduplicating identical post-shopping plans."""
    items_sig = tuple(sorted(e["id"] for e in env.items + env.storage))
    fus_sig = tuple(sorted(
        (g.get("center_uid", ""), tuple(sorted(g.get("ingredient_uids", ()))))
        for g in env.active_fusions
    ))
    lock_sig = tuple(sorted((i, o.item) for i, o in enumerate(env.offers) if o is not None and o.locked))
    return (items_sig, env.progress.gold, env.subclass, len(fus_sig), lock_sig)


def place_and_score_boards(
    env_or_snaps: Sequence,
    placer: BatchDirectPlacer,
    sim,
    cat,
    opp_lists: List[List[dict]],
    opp_cache,
    *,
    mode: str,
    below_master: bool,
    rng: random.Random,
    rerank_train_opps: Optional[List[List[dict]]] = None,
    rerank_train_cache=None,
    battle_seeds_lists: Optional[List[List[int]]] = None,
    placement_only: bool = False,
) -> Tuple[List[dict], List[float]]:
    """Place a batch of FastShopEnvs or snapshot dicts with `mode` and return (placed, mean_WRs)."""
    raw_boards = []
    af_list, ks_list, ra_list = [], [], []
    meta_hs = []
    for e in env_or_snaps:
        if isinstance(e, dict):
            rnd = int(e["progress"].round)
            ch_name = "Reaper"
            items = e["items"]
            storage = e["storage"]
            af = e["active_fusions"]
            ks = e["keep_storage_uids"]
            ra = e["require_active_uids"]
            bh = int(e["base_health"])
            bs = float(e["base_stamina"])
        else:
            rnd = int(e.progress.round)
            ch_name = e.character
            items = e.items
            storage = e.storage
            af = e.active_fusions
            ks = e.keep_storage_uids
            ra = e.require_active_uids
            bh = int(e.base_health)
            bs = float(e.base_stamina)
        raw_boards.append({
            "character": ch_name,
            "round": rnd,
            "rating": 400.0 if not below_master else 350.0,
            "items": items,
            "storage": storage,
        })
        af_list.append(af)
        ks_list.append(ks)
        ra_list.append(ra)
        meta_hs.append((ch_name, rnd, bh, bs))

    if mode == "ppo_fast":
        placed = placer.place_batch(
            raw_boards, k_per_state=6, lns_waves=1, repairs_per_wave=4,
            do_bag_polish=False, do_gem_polish=False,
            active_fusions_list=af_list, keep_storage_uids_list=ks_list, require_active_uids_list=ra_list,
            seed=rng.randrange(1 << 30),
        )
    elif mode == "fast_direct_v2":
        placed = placer.place_batch(
            raw_boards, k_per_state=16, lns_waves=2, repairs_per_wave=8,
            do_bag_polish=True, do_gem_polish=True,
            active_fusions_list=af_list, keep_storage_uids_list=ks_list, require_active_uids_list=ra_list,
            seed=rng.randrange(1 << 30),
        )
    elif mode == "online_rerank":
        # Match eval_transfer.py: 4 independent diverse seeds -> rerank with TRAIN CRN fights!
        cand_lists = [[] for _ in raw_boards]
        for _si in range(4):
            pr = placer.place_batch(
                raw_boards, k_per_state=8, lns_waves=2, repairs_per_wave=6,
                do_bag_polish=True, do_gem_polish=True,
                active_fusions_list=af_list, keep_storage_uids_list=ks_list, require_active_uids_list=ra_list,
                seed=rng.randrange(1 << 30),
            )
            for bi, res_b in enumerate(pr):
                cand_lists[bi].append(res_b)
        placed = [cands[0] for cands in cand_lists]
        rr_pairs = []
        rr_meta = []
        for bi, ((ch_name, rnd, bh, bs), cands) in enumerate(zip(meta_hs, cand_lists)):
            max_sat = max(c["satisfied_fusions"] for c in cands)
            elig = [c for c in cands if c["satisfied_fusions"] == max_sat]
            tr_opps = rerank_train_opps[bi]
            opts = [
                sim.make_options(
                    seed=rng.randrange(1 << 30), round_id=rnd, below_master=below_master,
                    formal_ev_gate=500000, max_time=90.0,
                )
                for _ in tr_opps
            ]
            for c in elig:
                cb = c["board"]
                cb_full = {
                    "schema": 2, "character": ch_name, "round": rnd,
                    "health_override": bh, "base_max_stamina": 5, "snapshot_stamina": bs,
                    "class_modifiers": {"stamina": bs},
                    "items": cb.get("items") or [], "storage": cb.get("storage") or [],
                }
                ca = assemble_for_sim_v3(cb_full, cat.bag_keys)
                ch = sim.pack_side(ca, strict=True)
                for opp, opt in zip(tr_opps, opts):
                    oh = rerank_train_cache.get(opp)
                    rr_pairs.append((ch, oh, opt))
                rr_meta.append((bi, len(tr_opps), c))
        if rr_pairs:
            rr_out = sim.run_batch(rr_pairs, n_threads=18, training=True)
            best_by_b: Dict[int, Tuple[float, dict]] = {}
            off = 0
            for bi, n_op, c in rr_meta:
                wins_c = sum(int(r.player_wins) for r in rr_out[off : off + n_op]) / float(max(n_op, 1))
                off += n_op
                if bi not in best_by_b or wins_c > best_by_b[bi][0]:
                    best_by_b[bi] = (wins_c, c)
            for bi, (_, best_c) in best_by_b.items():
                placed[bi] = best_c
    else:
        raise ValueError(mode)

    if placement_only:
        return placed, []
    pairs = []
    counts = []
    for bi, ((ch_name, rnd, bh, bs), pr, opps) in enumerate(zip(meta_hs, placed, opp_lists)):
        cb = {
            "schema": 2,
            "character": ch_name,
            "round": rnd,
            "health_override": bh,
            "base_max_stamina": 5,
            "snapshot_stamina": bs,
            "class_modifiers": {"stamina": bs},
            "items": pr["board"].get("items") or [],
            "storage": pr["board"].get("storage") or [],
        }
        ca = assemble_for_sim_v3(cb, cat.bag_keys)
        ch = sim.pack_side(ca, strict=True)
        bseeds = battle_seeds_lists[bi] if battle_seeds_lists is not None else None
        for oi, opp in enumerate(opps):
            oh = opp_cache.get(opp)
            bsd = bseeds[oi] if bseeds is not None else rng.randrange(1 << 30)
            opt = sim.make_options(
                seed=bsd, round_id=rnd, below_master=below_master,
                formal_ev_gate=500000, max_time=90.0,
            )
            pairs.append((ch, oh, opt))
        counts.append(len(opps))

    sim_out = sim.run_batch(pairs, n_threads=18, training=True)
    wrs = []
    off = 0
    for c in counts:
        w = sum(int(r.player_wins) for r in sim_out[off : off + c]) / float(max(c, 1))
        wrs.append(w)
        off += c
    return placed, wrs


@torch.no_grad()
def run_experiment_e(
    models: Dict[str, BuyTransformerV1],
    placer: BatchDirectPlacer,
    dev_bank: LadderOpponentBank,
    dev_mm: AuthenticMatchmaker,
    cat,
    encoder: ShopEncoder,
    device: torch.device,
    *,
    n_games: int = 200,
    seed: int = 31000,
) -> dict:
    """Experiment E: Uniform vs Authentic RunDatabase.gd Matching + Official Game.gd Net Rating on v0.7.8."""
    sim = get_v3_simulator()
    configs = [
        ("diamond_auth_350", 350.0, True, "authentic", "ppo_fast"),
        ("master_auth_400_fast", 400.0, False, "authentic", "ppo_fast"),
        ("master_auth_400_v2pl", 400.0, False, "authentic", "fast_direct_v2"),
        ("master_strict_400_fast", 400.0, False, "strict_uniform", "ppo_fast"),
    ]
    out = {}
    print("\n=== EXPERIMENT E: AUTHENTIC MATCHMAKING & OFFICIAL LADDER NET RATING (v0.7.8) ===")
    for cname, start_rt, bm, mm_mode, pmode in configs:
        out[cname] = {}
        for mname, model in models.items():
            rng = random.Random(seed + hash(cname) % 10000)
            envs = [FastShopEnv("Reaper", seed=seed + i * 17) for i in range(n_games)]
            done = [False] * n_games
            ep_results: List[List[bool]] = [[] for _ in range(n_games)]
            recent_cls: List[List[str]] = [[] for _ in range(n_games)]
            wr_by_rnd: Dict[int, List[int]] = defaultdict(list)
            subclasses = Counter()

            while not all(done):
                alive = [i for i in range(n_games) if not done[i]]
                # Batch shop phase
                in_shop = list(alive)
                step_c = [0] * n_games
                locked_s = [set() for _ in range(n_games)]
                smod_s = [set() for _ in range(n_games)]
                craft_s = [0] * n_games
                while in_shop:
                    obs_l, own_l, cr_l = [], [], []
                    for ei in in_shop:
                        lw = (1.0 if ep_results[ei][-1] else 0.0) if ep_results[ei] else 0.5
                        ob, ow, cr = encode_single(
                            envs[ei], encoder, actions_this_round=step_c[ei], last_won=lw,
                            locked_toggled=locked_s[ei], smod_toggled=smod_s[ei], craft_toggled=craft_s[ei],
                        )
                        obs_l.append(ob); own_l.append(ow); cr_l.append(cr)
                    batch = collate_shop_obs(obs_l, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        logits, _, _, _ = model(batch)
                    acts = logits.float().argmax(dim=-1).cpu().tolist()
                    still = []
                    for ei, act, ow, cr in zip(in_shop, acts, own_l, cr_l):
                        ended, dc = apply_shop_action(envs[ei], int(act), ow, cr, locked_s[ei], smod_s[ei])
                        step_c[ei] += 1
                        craft_s[ei] += dc
                        if not ended and step_c[ei] < 36:
                            still.append(ei)
                    in_shop = still

                # Place alive boards
                alive_envs = [envs[i] for i in alive]
                opp_lists = []
                for ei in alive:
                    e = envs[ei]
                    rnd = int(e.progress.round)
                    pw = int(e.progress.wins)
                    if mm_mode == "authentic":
                        opps = dev_mm.sample_matched(
                            cur_rating=start_rt, round_num=rnd, player_wins=pw, k=1, rng=rng,
                            recent_classes=recent_cls[ei],
                        )
                    else:
                        opps = dev_bank.sample_opponents(5, rnd, 1, rng, prior_mix=0.0)
                    opp_lists.append(opps)

                placed, _ = place_and_score_boards(
                    alive_envs, placer, sim, cat, opp_lists, dev_bank.cache,
                    mode=pmode, below_master=bm, rng=rng,
                )
                # Adopt layout, end_shop, run 1 authentic combat fight, settle
                pairs = []
                for ei, pr, opps in zip(alive, placed, opp_lists):
                    e = envs[ei]
                    e.adopt_layout(pr["board"])
                    cb = e.end_shop()
                    ca = assemble_for_sim_v3(cb, cat.bag_keys)
                    ch = sim.pack_side(ca, strict=True)
                    oh = dev_bank.cache.get(opps[0])
                    opt = sim.make_options(
                        seed=rng.randrange(1 << 30), round_id=int(e.progress.round),
                        below_master=bm, formal_ev_gate=500000, max_time=90.0,
                    )
                    pairs.append((ch, oh, opt))
                sim_out = sim.run_batch(pairs, n_threads=18, training=True)

                for ei, rsim, opps in zip(alive, sim_out, opp_lists):
                    e = envs[ei]
                    rnd = int(e.progress.round)
                    won = bool(rsim.player_wins)
                    wr_by_rnd[rnd].append(int(won))
                    ep_results[ei].append(won)
                    recent_cls[ei].append(opps[0].get("character", ""))
                    _, _, is_done = e.settle(won)
                    if is_done:
                        done[ei] = True
                        subclasses[e.subclass or "None"] += 1

            # Aggregate official Game.gd rating metrics & band WRs
            deltas = [episode_rating_deltas(start_rt, rseq, bonus=False) for rseq in ep_results]
            wins_arr = [sum(rseq) for rseq in ep_results]
            cont_arr = [d["continue_all"] for d in deltas]
            stop_arr = [d["stop_at_10"] for d in deltas]
            orac_arr = [d["oracle_10"] for d in deltas]
            def _bwr(lo, hi):
                vs = [v for r in range(lo, hi + 1) for v in wr_by_rnd.get(r, ())]
                return 100.0 * float(np.mean(vs)) if vs else 0.0
            sh, sstr = _subclass_entropy(subclasses)
            res = {
                "n_games": n_games,
                "avg_wins": float(np.mean(wins_arr)),
                "surv18_pct": 100.0 * float(np.mean([d["survived_18"] for d in deltas])),
                "c10_pct": 100.0 * float(np.mean([d["reached_10"] for d in deltas])),
                "net_rt_continue": float(np.mean(cont_arr)),
                "net_rt_continue_se": float(np.std(cont_arr) / math.sqrt(n_games)),
                "net_rt_stop10": float(np.mean(stop_arr)),
                "net_rt_stop10_se": float(np.std(stop_arr) / math.sqrt(n_games)),
                "net_rt_oracle10": float(np.mean(orac_arr)),
                "wr_r1_5": _bwr(1, 5),
                "wr_r6_10": _bwr(6, 10),
                "wr_r11_14": _bwr(11, 14),
                "wr_r15_18": _bwr(15, 18),
                "sub_entropy": sh,
                "sub_str": sstr,
            }
            out[cname][mname] = res
            print(
                f"[{cname:22s} | {mname:3s}] wins={res['avg_wins']:5.2f} s18={res['surv18_pct']:4.1f}% c10={res['c10_pct']:4.1f}% | "
                f"netRt(cont={res['net_rt_continue']:+5.2f}±{res['net_rt_continue_se']:.2f}, stop10={res['net_rt_stop10']:+5.2f}) | "
                f"WR={res['wr_r1_5']:4.1f}/{res['wr_r6_10']:4.1f}/{res['wr_r11_14']:4.1f}/{res['wr_r15_18']:4.1f}% | H={sh:.2f} {sstr}"
            )
    return out


@torch.no_grad()
def collect_stratified_roots(
    models: Dict[str, BuyTransformerV1],
    placer: BatchDirectPlacer,
    dev_mm: AuthenticMatchmaker,
    dev_bank: LadderOpponentBank,
    cat,
    encoder: ShopEncoder,
    device: torch.device,
    *,
    per_bucket_per_model: int = 30,
    seed: int = 44000,
) -> List[dict]:
    """Step 3: Collect 6 buckets x 2 models x per_bucket_per_model real reachable root shop states."""
    sim = get_v3_simulator()
    roots: List[dict] = []
    for mname, model in models.items():
        buckets_collected: Dict[str, List[dict]] = {b[0]: [] for b in ROUND_BUCKETS}
        rng = random.Random(seed + (0 if mname == "v2" else 5000))
        ep_seed = seed + (0 if mname == "v2" else 50000)

        while any(len(v) < per_bucket_per_model for v in buckets_collected.values()):
            batch_n = 32
            envs = [FastShopEnv("Reaper", seed=ep_seed + i) for i in range(batch_n)]
            ep_seed += batch_n
            done = [False] * batch_n
            last_w = [0.5] * batch_n
            while not all(done):
                alive = [i for i in range(batch_n) if not done[i]]
                # Snapshot roots BEFORE shopping on needed buckets (max 1 root per episode per bucket)
                for ei in alive:
                    e = envs[ei]
                    bkt = bucket_of(int(e.progress.round))
                    if len(buckets_collected[bkt]) < per_bucket_per_model and rng.random() < 0.35:
                        buckets_collected[bkt].append({
                            "owner": mname,
                            "bucket": bkt,
                            "round": int(e.progress.round),
                            "wins": int(e.progress.wins),
                            "hearts": int(e.progress.hearts),
                            "last_won": float(last_w[ei]),
                            "snap": e.snapshot(),
                        })
                # Shop with owning policy
                for ei in alive:
                    finish_shop_with_policy(envs[ei], model, encoder, device, temperature=0.0, last_won=last_w[ei])
                # Place fast & resolve 1 matched combat (use immortal_18 only if R13-18 bucket still needs samples after other buckets are full)
                need_late_only = all(
                    len(buckets_collected[b[0]]) >= per_bucket_per_model
                    for b in ROUND_BUCKETS[:-1]
                )
                opp_lists = [
                    dev_mm.sample_matched(cur_rating=400.0, round_num=int(envs[i].progress.round), player_wins=int(envs[i].progress.wins), k=1, rng=rng)
                    for i in alive
                ]
                placed, _ = place_and_score_boards(
                    [envs[i] for i in alive], placer, sim, cat, opp_lists, dev_bank.cache,
                    mode="ppo_fast", below_master=False, rng=rng,
                )
                pairs = []
                for ei, pr, opps in zip(alive, placed, opp_lists):
                    e = envs[ei]
                    e.adopt_layout(pr["board"])
                    cb = e.end_shop()
                    ch = sim.pack_side(assemble_for_sim_v3(cb, cat.bag_keys), strict=True)
                    oh = dev_bank.cache.get(opps[0])
                    opt = sim.make_options(seed=rng.randrange(1 << 30), round_id=int(e.progress.round), below_master=False, formal_ev_gate=500000, max_time=90.0)
                    pairs.append((ch, oh, opt))
                sim_out = sim.run_batch(pairs, n_threads=18, training=True)
                for ei, rsim in zip(alive, sim_out):
                    won = bool(rsim.player_wins)
                    last_w[ei] = 1.0 if won else 0.0
                    _, _, is_d = envs[ei].settle(won, immortal_18=need_late_only)
                    if is_d:
                        done[ei] = True
            if all(len(v) >= per_bucket_per_model for v in buckets_collected.values()):
                break
        for bname, _, _ in ROUND_BUCKETS:
            roots.extend(buckets_collected[bname][:per_bucket_per_model])
    print(f"Collected {len(roots)} stratified roots ({per_bucket_per_model}/bucket/model x 6 buckets x 2 models).")
    return roots


def generate_plans_for_root(
    root: dict,
    models: Dict[str, BuyTransformerV1],
    encoder: ShopEncoder,
    retriever: HumanTransitionRetriever,
    cat,
    device: torch.device,
    rng: random.Random,
    scratch_env: FastShopEnv,
) -> List[dict]:
    """Generate deduplicated legal shopping plans partitioned into P_old ('policy') and P_aug ('augmented')."""
    owner = root["owner"]
    other = "v3" if owner == "v2" else "v2"
    snap = root["snap"]
    lw = root["last_won"]
    plans: List[dict] = []
    seen_sigs = set()

    def _add_plan(env_obj: FastShopEnv, group: str, src: str):
        sig = state_signature(env_obj)
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)
        plans.append({"group": group, "source": src, "snap_end": env_obj.snapshot()})

    e = scratch_env

    # ── P_old: Owning policy greedy + 4 stochastic rollouts ──
    e.restore(snap, reseed=rng.randrange(1 << 30))
    finish_shop_with_policy(e, models[owner], encoder, device, temperature=0.0, last_won=lw)
    _add_plan(e, "old", "owner_greedy")

    for si in range(4):
        e.restore(snap, reseed=rng.randrange(1 << 30))
        finish_shop_with_policy(e, models[owner], encoder, device, temperature=0.65, rng=rng, last_won=lw)
        _add_plan(e, "old", f"owner_temp_{si}")

    # ── P_aug: Zero-hardcoding structured & cross-specialist candidates ──
    # 1. Cross-specialist greedy (v3 on v2 root or v2 on v3 root)
    e.restore(snap, reseed=rng.randrange(1 << 30))
    finish_shop_with_policy(e, models[other], encoder, device, temperature=0.0, last_won=lw)
    _add_plan(e, "aug", "other_policy")

    # 2. Immediate END_SHOP (save gold / do not buy weak offers)
    e.restore(snap, reseed=rng.randrange(1 << 30))
    if e.special is None:
        _add_plan(e, "aug", "end_now")

    # 3. R8 Subclass enumeration (all 5 subclasses) or R3/R10 Skill enumeration
    e.restore(snap, reseed=rng.randrange(1 << 30))
    if e.special in ("subclass", "skill"):
        for slot in range(len(e.offers)):
            e.restore(snap, reseed=rng.randrange(1 << 30))
            off = e.offers[slot]
            if off is not None and e.progress.gold >= off.price:
                e.buy(slot)
                finish_shop_with_policy(e, models[owner], encoder, device, temperature=0.0, last_won=lw)
                _add_plan(e, "aug", f"special_slot_{slot}")

    # 4. Recipe-completion / force craft
    e.restore(snap, reseed=rng.randrange(1 << 30))
    if e.special is None:
        owned_c = Counter(it["id"] for it in e.items + e.storage)
        bought = False
        for slot, off in enumerate(e.offers):
            if off is None or e.progress.gold < off.price:
                continue
            comp, _, _ = recipe_offer_signals(off.item, owned_c)
            if comp > 0.5:
                e.buy(slot)
                bought = True
                break
        cr_list = e.list_craftable_recipes(max_groups=8)
        if cr_list and not cr_list[0].get("active"):
            e.toggle_craft(cr_list[0])
            bought = True
        if bought:
            finish_shop_with_policy(e, models[owner], encoder, device, temperature=0.0, last_won=lw)
            _add_plan(e, "aug", "recipe_craft")

    # 5. Sale / Economy (shop_mod) / Bag priority
    e.restore(snap, reseed=rng.randrange(1 << 30))
    if e.special is None:
        acted = False
        for slot, off in enumerate(e.offers):
            if off is None or e.progress.gold < off.price:
                continue
            sp = cat.spec_of(off.item) if off.item in cat.key_to_idx else None
            if off.sale or (off.item in e.shop_mod_keys) or (sp is not None and sp.is_bag):
                e.buy(slot)
                acted = True
        if acted:
            finish_shop_with_policy(e, models[owner], encoder, device, temperature=0.0, last_won=lw)
            _add_plan(e, "aug", "sale_econ_bag")

    # 6. Sell lowest-price common non-bag item(s) to buy an affordable-after-selling high-rarity (rarity >= 2) offer
    e.restore(snap, reseed=rng.randrange(1 << 30))
    if e.special is None and int(e.progress.round) >= 5:
        high_slots = [
            (slot, off, cat.spec_of(off.item).rarity)
            for slot, off in enumerate(e.offers)
            if off is not None and off.item in cat.key_to_idx and cat.spec_of(off.item).rarity >= 2 and off.price > e.progress.gold
        ]
        if high_slots:
            high_slots.sort(key=lambda x: (-x[2], x[1].price))
            slot, off, _ = high_slots[0]
            sellable = [
                it for it in (e.storage + e.items)
                if it["id"] in cat.key_to_idx and not cat.spec_of(it["id"]).is_bag and cat.spec_of(it["id"]).rarity <= 1
            ]
            sellable.sort(key=lambda it: (cat.spec_of(it["id"]).rarity, cat.spec_of(it["id"]).price))
            sold_any = False
            for it in sellable[:3]:
                if e.progress.gold >= off.price:
                    break
                e.sell_uid(it["_shop_uid"])
                sold_any = True
            if sold_any and e.progress.gold >= off.price:
                e.buy(slot)
                finish_shop_with_policy(e, models[owner], encoder, device, temperature=0.0, last_won=lw)
                _add_plan(e, "aug", "sell_upgrade")

    # 7. Forced 1-reroll (independent RNG!) + policy finish
    e.restore(snap, reseed=rng.randrange(1 << 30))
    if e.special is None and e.progress.gold >= e.reroll_cost():
        e.reroll()
        finish_shop_with_policy(e, models[owner], encoder, device, temperature=0.0, last_won=lw)
        _add_plan(e, "aug", "reroll_1")

    # 8. Human high-rank transition retrieval (train-only co-occurrence lift!)
    e.restore(snap, reseed=rng.randrange(1 << 30))
    if e.special is None:
        owned_keys = [it["id"] for it in e.items + e.storage if it["id"] in cat.key_to_idx and not cat.spec_of(it["id"]).is_bag]
        best_s, best_sc = -1, -1e9
        for slot, off in enumerate(e.offers):
            if off is None or e.progress.gold < off.price or off.item not in cat.key_to_idx:
                continue
            sc = retriever.score_offer(int(e.progress.round), owned_keys, off.item)
            if sc > best_sc:
                best_sc = sc
                best_s = slot
        if best_s >= 0:
            e.buy(best_s)
            finish_shop_with_policy(e, models[owner], encoder, device, temperature=0.0, last_won=lw)
            _add_plan(e, "aug", "human_retrieval")

    return plans


@torch.no_grad()
def run_experiments_abc(
    roots: List[dict],
    models: Dict[str, BuyTransformerV1],
    placer: BatchDirectPlacer,
    train_mm: AuthenticMatchmaker,
    train_bank: LadderOpponentBank,
    dev_mm: AuthenticMatchmaker,
    dev_bank: LadderOpponentBank,
    retriever: HumanTransitionRetriever,
    cat,
    encoder: ShopEncoder,
    device: torch.device,
    *,
    n_train_opps: int = 64,
    n_dev_opps: int = 64,
    seed: int = 77000,
) -> Tuple[dict, List[List[dict]]]:
    """Run Experiments A, B, C cleanly with strict Paired-CRN TRAIN selection vs independent UNSEEN DEV verification."""
    sim = get_v3_simulator()
    rng = random.Random(seed)
    all_root_plans: List[List[dict]] = []

    print(f"\nGenerating legal shopping plans for {len(roots)} stratified roots...")
    scratch_env = FastShopEnv("Reaper", seed=1)
    for r in roots:
        all_root_plans.append(generate_plans_for_root(r, models, encoder, retriever, cat, device, rng, scratch_env))
    avg_p = float(np.mean([len(ps) for ps in all_root_plans]))
    avg_old = float(np.mean([sum(1 for p in ps if p["group"] == "old") for ps in all_root_plans]))
    print(f"Generated avg {avg_p:.1f} unique plans/root (old={avg_old:.1f}, aug={avg_p - avg_old:.1f}).")

    # ── EXPERIMENT A: Fixed Buy (owner greedy), PPO-Fast vs FastDirect-v2 vs Online-Rerank on 64 Paired-CRN UNSEEN dev opps ──
    print(f"\n=== EXPERIMENT A: FIXED BUY, FAST vs SLOW PLACEMENT GAP ({n_dev_opps} CRN unseen dev opps/root) ===")
    a_snaps = [ps[0]["snap_end"] for ps in all_root_plans]
    a_dev_opps = [
        dev_mm.sample_matched(cur_rating=400.0, round_num=r["round"], player_wins=r["wins"], k=n_dev_opps, rng=rng)
        for r in roots
    ]
    a_dev_seeds = [[rng.randrange(1 << 30) for _ in range(n_dev_opps)] for _ in roots]
    a_tr_opps = [
        train_mm.sample_matched(cur_rating=400.0, round_num=r["round"], player_wins=r["wins"], k=16, rng=rng)
        for r in roots
    ]

    _, wr_fast = place_and_score_boards(a_snaps, placer, sim, cat, a_dev_opps, dev_bank.cache, mode="ppo_fast", below_master=False, rng=rng, battle_seeds_lists=a_dev_seeds)
    _, wr_v2pl = place_and_score_boards(a_snaps, placer, sim, cat, a_dev_opps, dev_bank.cache, mode="fast_direct_v2", below_master=False, rng=rng, battle_seeds_lists=a_dev_seeds)
    _, wr_rrnk = place_and_score_boards(
        a_snaps, placer, sim, cat, a_dev_opps, dev_bank.cache,
        mode="online_rerank", below_master=False, rng=rng,
        rerank_train_opps=a_tr_opps, rerank_train_cache=train_bank.cache,
        battle_seeds_lists=a_dev_seeds,
    )

    exp_a = {"overall": {}, "by_bucket": {}, "by_owner": {}}
    def _summ_a(idxs):
        df = np.array([wr_fast[i] for i in idxs]) * 100.0
        dv = np.array([wr_v2pl[i] for i in idxs]) * 100.0
        dr = np.array([wr_rrnk[i] for i in idxs]) * 100.0
        return {
            "n": len(idxs),
            "ppo_fast": float(df.mean()),
            "fast_direct_v2": float(dv.mean()),
            "online_rerank": float(dr.mean()),
            "gain_v2pl_pp": float((dv - df).mean()),
            "gain_rrnk_pp": float((dr - df).mean()),
            "gain_rrnk_se": float((dr - df).std() / math.sqrt(max(len(idxs), 1))),
        }
    exp_a["overall"] = _summ_a(list(range(len(roots))))
    print(
        f"[A OVERALL n={len(roots)}] fast={exp_a['overall']['ppo_fast']:.2f}% | "
        f"v2pl={exp_a['overall']['fast_direct_v2']:.2f}% ({exp_a['overall']['gain_v2pl_pp']:+.2f}pp) | "
        f"rerank={exp_a['overall']['online_rerank']:.2f}% ({exp_a['overall']['gain_rrnk_pp']:+.2f}±{exp_a['overall']['gain_rrnk_se']:.2f}pp)"
    )
    for bname, _, _ in ROUND_BUCKETS:
        idxs = [i for i, r in enumerate(roots) if r["bucket"] == bname]
        s = _summ_a(idxs)
        exp_a["by_bucket"][bname] = s
        print(f"  [A {bname:6s} n={s['n']:3d}] fast={s['ppo_fast']:5.2f}% | v2pl={s['fast_direct_v2']:5.2f}% ({s['gain_v2pl_pp']:+5.2f}pp) | rerank={s['online_rerank']:5.2f}% ({s['gain_rrnk_pp']:+5.2f}±{s['gain_rrnk_se']:.2f}pp)")
    for own in ("v2", "v3"):
        idxs = [i for i, r in enumerate(roots) if r["owner"] == own]
        s = _summ_a(idxs)
        exp_a["by_owner"][own] = s
        print(f"  [A owner={own}] fast={s['ppo_fast']:5.2f}% | v2pl={s['fast_direct_v2']:5.2f}% ({s['gain_v2pl_pp']:+5.2f}pp) | rerank={s['online_rerank']:5.2f}% ({s['gain_rrnk_pp']:+5.2f}±{s['gain_rrnk_se']:.2f}pp)")

    # ── EXPERIMENTS B & C: Score ALL candidate plans with fast & slow placers on TRAIN opps, then independently verify selections on FRESH UNSEEN DEV opps! ──
    print("\n=== EXPERIMENTS B & C: BUY-SELECTION LOSS (FAST vs SLOW) & CANDIDATE RECALL GAP ===")
    flat_snaps = []
    flat_tr_opps = []
    flat_tr_seeds = []
    flat_meta = []  # (root_idx, plan_idx)
    root_tr_opps = [
        train_mm.sample_matched(cur_rating=400.0, round_num=r["round"], player_wins=r["wins"], k=n_train_opps, rng=rng)
        for r in roots
    ]
    root_tr_seeds = [[rng.randrange(1 << 30) for _ in range(n_train_opps)] for _ in roots]
    for ri, ps in enumerate(all_root_plans):
        for pi, p in enumerate(ps):
            flat_snaps.append(p["snap_end"])
            flat_tr_opps.append(root_tr_opps[ri])
            flat_tr_seeds.append(root_tr_seeds[ri])
            flat_meta.append((ri, pi))

    tr_wr_fast = np.zeros(len(flat_snaps), dtype=np.float64)
    tr_wr_slow = np.zeros(len(flat_snaps), dtype=np.float64)
    chunk = 256
    for s0 in range(0, len(flat_snaps), chunk):
        s1 = min(len(flat_snaps), s0 + chunk)
        _, wf = place_and_score_boards(flat_snaps[s0:s1], placer, sim, cat, flat_tr_opps[s0:s1], train_bank.cache, mode="ppo_fast", below_master=False, rng=rng, battle_seeds_lists=flat_tr_seeds[s0:s1])
        _, ws = place_and_score_boards(flat_snaps[s0:s1], placer, sim, cat, flat_tr_opps[s0:s1], train_bank.cache, mode="fast_direct_v2", below_master=False, rng=rng, battle_seeds_lists=flat_tr_seeds[s0:s1])
        tr_wr_fast[s0:s1] = wf
        tr_wr_slow[s0:s1] = ws

    # Organize train scores per root
    by_root: List[List[Tuple[int, str, str, float, float]]] = [[] for _ in range(len(roots))]
    for fi, (ri, pi) in enumerate(flat_meta):
        p = all_root_plans[ri][pi]
        by_root[ri].append((pi, p["group"], p["source"], float(tr_wr_fast[fi]), float(tr_wr_slow[fi])))

    # Select:
    # - a_greedy = plan 0 (owner greedy)
    # - a_F = argmax_all tr_wr_fast
    # - a_S = argmax_all tr_wr_slow
    # - a_old = argmax_{group=='old'} tr_wr_slow
    # - a_aug = a_S (= argmax_{old U aug} tr_wr_slow)
    sel_indices = []
    win_src_counts = Counter()
    disagree_bf = 0
    for ri, rows in enumerate(by_root):
        idx_F = max(rows, key=lambda x: x[3])[0]
        idx_S = max(rows, key=lambda x: x[4])[0]
        old_rows = [x for x in rows if x[1] == "old"]
        idx_old = max(old_rows, key=lambda x: x[4])[0]
        if idx_F != idx_S:
            disagree_bf += 1
        win_src_counts[all_root_plans[ri][idx_S]["source"]] += 1
        sel_indices.append((0, idx_F, idx_S, idx_old))

    # Independent UNSEEN DEV verification (64 fresh Paired-CRN unseen dev matched opponents per root!)
    ver_dev_opps = [
        dev_mm.sample_matched(cur_rating=400.0, round_num=r["round"], player_wins=r["wins"], k=n_dev_opps, rng=rng)
        for r in roots
    ]
    ver_dev_seeds = [[rng.randrange(1 << 30) for _ in range(n_dev_opps)] for _ in roots]
    # Collect unique (ri, pi) pairs needed for verification
    need_pairs = sorted({(ri, pi) for ri, tup in enumerate(sel_indices) for pi in tup})
    ver_snaps = [all_root_plans[ri][pi]["snap_end"] for ri, pi in need_pairs]
    ver_opps = [ver_dev_opps[ri] for ri, _ in need_pairs]
    ver_seeds = [ver_dev_seeds[ri] for ri, _ in need_pairs]

    dev_fast_map: Dict[Tuple[int, int], float] = {}
    dev_slow_map: Dict[Tuple[int, int], float] = {}
    for s0 in range(0, len(ver_snaps), chunk):
        s1 = min(len(ver_snaps), s0 + chunk)
        _, wf = place_and_score_boards(ver_snaps[s0:s1], placer, sim, cat, ver_opps[s0:s1], dev_bank.cache, mode="ppo_fast", below_master=False, rng=rng, battle_seeds_lists=ver_seeds[s0:s1])
        _, ws = place_and_score_boards(ver_snaps[s0:s1], placer, sim, cat, ver_opps[s0:s1], dev_bank.cache, mode="fast_direct_v2", below_master=False, rng=rng, battle_seeds_lists=ver_seeds[s0:s1])
        for k, (ri, pi) in enumerate(need_pairs[s0:s1]):
            dev_fast_map[(ri, pi)] = float(wf[k])
            dev_slow_map[(ri, pi)] = float(ws[k])

    def _summ_bc(idxs):
        # B: Q_slow(aS) - Q_slow(aF) AND Q_fast(aS) - Q_fast(aF)
        b_slow = np.array([dev_slow_map[(i, sel_indices[i][2])] - dev_slow_map[(i, sel_indices[i][1])] for i in idxs]) * 100.0
        b_fast = np.array([dev_fast_map[(i, sel_indices[i][2])] - dev_fast_map[(i, sel_indices[i][1])] for i in idxs]) * 100.0
        # C: Q_slow(a_aug) - Q_slow(a_old), AND Q_slow(a_old) - Q_slow(a_greedy), AND Q_slow(a_aug) - Q_slow(a_greedy)
        c_rec = np.array([dev_slow_map[(i, sel_indices[i][2])] - dev_slow_map[(i, sel_indices[i][3])] for i in idxs]) * 100.0
        c_pol_s = np.array([dev_slow_map[(i, sel_indices[i][3])] - dev_slow_map[(i, sel_indices[i][0])] for i in idxs]) * 100.0
        c_tot = np.array([dev_slow_map[(i, sel_indices[i][2])] - dev_slow_map[(i, sel_indices[i][0])] for i in idxs]) * 100.0
        n = max(len(idxs), 1)
        return {
            "n": len(idxs),
            "B_Qslow_aS_minus_aF_pp": float(b_slow.mean()),
            "B_Qslow_se": float(b_slow.std() / math.sqrt(n)),
            "B_Qfast_aS_minus_aF_pp": float(b_fast.mean()),
            "B_Qfast_se": float(b_fast.std() / math.sqrt(n)),
            "C_recall_aug_minus_old_pp": float(c_rec.mean()),
            "C_recall_se": float(c_rec.std() / math.sqrt(n)),
            "C_old_search_minus_greedy_pp": float(c_pol_s.mean()),
            "C_total_teacher_minus_greedy_pp": float(c_tot.mean()),
            "C_total_se": float(c_tot.std() / math.sqrt(n)),
        }

    exp_bc = {
        "overall": _summ_bc(list(range(len(roots)))),
        "disagree_rate_pct": 100.0 * disagree_bf / max(len(roots), 1),
        "winning_sources": dict(win_src_counts.most_common()),
        "by_bucket": {},
    }
    ov = exp_bc["overall"]
    print(
        f"[B OVERALL n={ov['n']}] disagree={exp_bc['disagree_rate_pct']:.1f}% | "
        f"Q_slow(aS-aF)={ov['B_Qslow_aS_minus_aF_pp']:+.2f}±{ov['B_Qslow_se']:.2f}pp | "
        f"Q_fast(aS-aF)={ov['B_Qfast_aS_minus_aF_pp']:+.2f}±{ov['B_Qfast_se']:.2f}pp"
    )
    print(
        f"[C OVERALL n={ov['n']}] old_search-greedy={ov['C_old_search_minus_greedy_pp']:+.2f}pp | "
        f"aug_recall(aug-old)={ov['C_recall_aug_minus_old_pp']:+.2f}±{ov['C_recall_se']:.2f}pp | "
        f"TOTAL(teacher-greedy)={ov['C_total_teacher_minus_greedy_pp']:+.2f}±{ov['C_total_se']:.2f}pp"
    )
    print(f"  [C winning sources] {exp_bc['winning_sources']}")
    for bname, _, _ in ROUND_BUCKETS:
        idxs = [i for i, r in enumerate(roots) if r["bucket"] == bname]
        s = _summ_bc(idxs)
        exp_bc["by_bucket"][bname] = s
        print(
            f"  [B/C {bname:6s} n={s['n']:3d}] B_slow={s['B_Qslow_aS_minus_aF_pp']:+5.2f}pp B_fast={s['B_Qfast_aS_minus_aF_pp']:+5.2f}pp | "
            f"C_old={s['C_old_search_minus_greedy_pp']:+5.2f}pp C_recall={s['C_recall_aug_minus_old_pp']:+5.2f}pp C_total={s['C_total_teacher_minus_greedy_pp']:+5.2f}pp"
        )
    return {"A": exp_a, "BC": exp_bc}, all_root_plans


@torch.no_grad()
def run_experiment_d(
    roots: List[dict],
    all_root_plans: List[List[dict]],
    models: Dict[str, BuyTransformerV1],
    placer: BatchDirectPlacer,
    train_mm: AuthenticMatchmaker,
    train_bank: LadderOpponentBank,
    dev_mm: AuthenticMatchmaker,
    dev_bank: LadderOpponentBank,
    cat,
    encoder: ShopEncoder,
    device: torch.device,
    *,
    n_rollouts_sel: int = 6,
    n_rollouts_ver: int = 6,
    horizon_rounds: int = 3,
    aux_fights_d: int = 8,
    max_d_roots: int = 120,
    seed: int = 99000,
) -> dict:
    """Experiment D: Myopic Current-Round WR vs 3-Round Horizon Continuation Value (Paired CRN + 8-fight/round)."""
    sim = get_v3_simulator()
    rng = random.Random(seed)
    by_bkt_d: Dict[str, List] = defaultdict(list)
    for ri, r in enumerate(roots):
        if r["round"] <= 12 and len(all_root_plans[ri]) >= 2:
            by_bkt_d[r["bucket"]].append((ri, r, all_root_plans[ri]))
    per_b = max(1, max_d_roots // 5)
    d_roots = []
    for bname, _, hi in ROUND_BUCKETS:
        if hi <= 12:
            d_roots.extend(by_bkt_d[bname][:per_b])
    # Up to 4 diverse plans per root: owner_greedy + diverse aug/old plans (sale_econ_bag, recipe/sell, other/reroll/special)
    priority_srcs = ["owner_greedy", "sale_econ_bag", "end_now", "recipe_craft", "sell_upgrade", "other_policy", "human_retrieval", "reroll_1"]
    chosen_plans: List[List[dict]] = []
    for _, _, ps in d_roots:
        sel = [ps[0]]
        for src in priority_srcs[1:]:
            if len(sel) >= 4:
                break
            for p in ps[1:]:
                if p["source"].startswith(src) and p not in sel:
                    sel.append(p)
                    break
        for p in ps[1:]:
            if len(sel) >= 4:
                break
            if p not in sel:
                sel.append(p)
        chosen_plans.append(sel)

    # Reusable 64-env pool for Experiment D (zero repeated ShopRuntime init!)
    pool_size = 64
    env_pool = [FastShopEnv("Reaper", seed=1 + i) for i in range(pool_size)]

    def _rollout_3r(
        env_snaps: List[dict],
        owners: List[str],
        root_ids: List[int],
        mm: AuthenticMatchmaker,
        bank: LadderOpponentBank,
        n_rep: int,
        base_sd: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run `n_rep` paired CRN 3-round continuations with 8-fight expected WR per round."""
        n_items = len(env_snaps)
        jobs = [(idx, rep) for idx in range(n_items) for rep in range(n_rep)]
        r0_wins = np.zeros(len(jobs), dtype=np.float64)
        scores = np.zeros(len(jobs), dtype=np.float64)
        local_rng = random.Random(base_sd ^ 0x55AA)

        for j0 in range(0, len(jobs), pool_size):
            batch_jobs = jobs[j0 : j0 + pool_size]
            bsz = len(batch_jobs)
            envs = env_pool[:bsz]
            item_owner = []
            for bi, (idx, rep) in enumerate(batch_jobs):
                envs[bi].restore(env_snaps[idx], reseed=base_sd + rep * 7919 + root_ids[idx] * 97)
                item_owner.append(owners[idx])

            alive_mask = [True] * bsz
            b_r0 = np.zeros(bsz, dtype=np.float64)
            b_tot = np.zeros(bsz, dtype=np.float64)
            last_w = [0.5] * bsz

            for step_r in range(horizon_rounds):
                alive = [i for i in range(bsz) if alive_mask[i]]
                if not alive:
                    break
                if step_r > 0:
                    for mname in ("v2", "v3"):
                        sub = [i for i in alive if item_owner[i] == mname]
                        if not sub:
                            continue
                        in_s = list(sub)
                        sc = {i: 0 for i in sub}
                        lk = {i: set() for i in sub}
                        sm = {i: set() for i in sub}
                        cr_c = {i: 0 for i in sub}
                        while in_s:
                            obs_l, ow_l, cr_l = [], [], []
                            for i in in_s:
                                ob, ow, cr = encode_single(
                                    envs[i], encoder, actions_this_round=sc[i], last_won=last_w[i],
                                    locked_toggled=lk[i], smod_toggled=sm[i], craft_toggled=cr_c[i],
                                )
                                obs_l.append(ob); ow_l.append(ow); cr_l.append(cr)
                            batch = collate_shop_obs(obs_l, device=device)
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                                logits, _, _, _ = models[mname](batch)
                            acts = logits.float().argmax(dim=-1).cpu().tolist()
                            nxt = []
                            for i, act, ow, cr in zip(in_s, acts, ow_l, cr_l):
                                ended, dc = apply_shop_action(envs[i], int(act), ow, cr, lk[i], sm[i])
                                sc[i] += 1; cr_c[i] += dc
                                if not ended and sc[i] < 32:
                                    nxt.append(i)
                            in_s = nxt

                opp_lists = [
                    mm.sample_matched(cur_rating=400.0, round_num=int(envs[i].progress.round), player_wins=int(envs[i].progress.wins), k=aux_fights_d, rng=local_rng)
                    for i in alive
                ]
                placed_all, _ = place_and_score_boards(
                    [envs[i] for i in alive], placer, sim, cat, [[ol[0]] for ol in opp_lists], bank.cache,
                    mode="ppo_fast", below_master=False, rng=local_rng,
                )
                pairs = []
                for i, pr, opps in zip(alive, placed_all, opp_lists):
                    e = envs[i]
                    e.adopt_layout(pr["board"])
                    cb = e.end_shop()
                    ch = sim.pack_side(assemble_for_sim_v3(cb, cat.bag_keys), strict=True)
                    for opp in opps:
                        oh = bank.cache.get(opp)
                        opt = sim.make_options(seed=local_rng.randrange(1 << 30), round_id=int(e.progress.round), below_master=False, formal_ev_gate=500000, max_time=90.0)
                        pairs.append((ch, oh, opt))
                sim_out = sim.run_batch(pairs, n_threads=18, training=True)
                for pos, i in enumerate(alive):
                    chunk_r = sim_out[pos * aux_fights_d : (pos + 1) * aux_fights_d]
                    wr_r = sum(int(r.player_wins) for r in chunk_r) / float(aux_fights_d)
                    won = bool(chunk_r[0].player_wins)
                    if step_r == 0:
                        b_r0[i] = wr_r
                    b_tot[i] += wr_r
                    last_w[i] = 1.0 if won else 0.0
                    _, _, is_d = envs[i].settle(won)
                    if is_d:
                        alive_mask[i] = False

            r0_wins[j0 : j0 + bsz] = b_r0
            scores[j0 : j0 + bsz] = b_tot + 0.5 * np.array([1.0 if a else 0.0 for a in alive_mask])

        r0_m = r0_wins.reshape(n_items, n_rep).mean(axis=1)
        sc_m = scores.reshape(n_items, n_rep).mean(axis=1)
        return r0_m, sc_m

    print(f"\n=== EXPERIMENT D: MYOPIC (R0 WR) vs 3-ROUND HORIZON VALUE ({len(d_roots)} R1-12 roots, {n_rollouts_sel}+{n_rollouts_ver} CRN rollouts x {aux_fights_d}f) ===")
    flat_snaps, flat_owners, flat_rids, slices = [], [], [], []
    for di, ((_, r, _), ps) in enumerate(zip(d_roots, chosen_plans)):
        s0 = len(flat_snaps)
        for p in ps:
            flat_snaps.append(p["snap_end"])
            flat_owners.append(r["owner"])
            flat_rids.append(di)
        slices.append((s0, len(flat_snaps)))

    sel_r0, sel_3r = _rollout_3r(flat_snaps, flat_owners, flat_rids, train_mm, train_bank, n_rollouts_sel, seed + 1000)

    ver_snaps, ver_owners, ver_rids = [], [], []
    root_sel_meta = []
    disagree_d = 0
    hor_win_src = Counter()
    for di, ((ri, r, _), ps, (s0, s1)) in enumerate(zip(d_roots, chosen_plans, slices)):
        idx_m = int(np.argmax(sel_r0[s0:s1]))
        idx_h = int(np.argmax(sel_3r[s0:s1]))
        if idx_m != idx_h:
            disagree_d += 1
        hor_win_src[ps[idx_h]["source"]] += 1
        v_base = len(ver_snaps)
        ver_snaps.extend([ps[0]["snap_end"], ps[idx_m]["snap_end"], ps[idx_h]["snap_end"]])
        ver_owners.extend([r["owner"]] * 3)
        ver_rids.extend([di] * 3)
        root_sel_meta.append((r["bucket"], v_base))

    ver_r0, ver_3r = _rollout_3r(ver_snaps, ver_owners, ver_rids, dev_mm, dev_bank, n_rollouts_ver, seed + 50000)

    def _summ_d(idxs):
        h_minus_m = np.array([ver_3r[root_sel_meta[i][1] + 2] - ver_3r[root_sel_meta[i][1] + 1] for i in idxs])
        h_minus_g = np.array([ver_3r[root_sel_meta[i][1] + 2] - ver_3r[root_sel_meta[i][1] + 0] for i in idxs])
        m_minus_g = np.array([ver_3r[root_sel_meta[i][1] + 1] - ver_3r[root_sel_meta[i][1] + 0] for i in idxs])
        r0_h_minus_m = np.array([ver_r0[root_sel_meta[i][1] + 2] - ver_r0[root_sel_meta[i][1] + 1] for i in idxs]) * 100.0
        n = max(len(idxs), 1)
        return {
            "n": len(idxs),
            "D_3r_horizon_minus_myopic": float(h_minus_m.mean()),
            "D_3r_hm_se": float(h_minus_m.std() / math.sqrt(n)),
            "D_3r_horizon_minus_greedy": float(h_minus_g.mean()),
            "D_3r_hg_se": float(h_minus_g.std() / math.sqrt(n)),
            "D_3r_myopic_minus_greedy": float(m_minus_g.mean()),
            "D_r0_wr_horizon_minus_myopic_pp": float(r0_h_minus_m.mean()),
        }

    exp_d = {
        "overall": _summ_d(list(range(len(d_roots)))),
        "disagree_rate_pct": 100.0 * disagree_d / max(len(d_roots), 1),
        "horizon_winning_sources": dict(hor_win_src.most_common()),
        "by_bucket": {},
    }
    ov = exp_d["overall"]
    print(
        f"[D OVERALL n={ov['n']}] disagree={exp_d['disagree_rate_pct']:.1f}% | "
        f"3r_score(horizon-myopic)={ov['D_3r_horizon_minus_myopic']:+.3f}±{ov['D_3r_hm_se']:.3f} | "
        f"3r_score(horizon-greedy)={ov['D_3r_horizon_minus_greedy']:+.3f}±{ov['D_3r_hg_se']:.3f} | "
        f"3r_score(myopic-greedy)={ov['D_3r_myopic_minus_greedy']:+.3f} | "
        f"R0_WR(h-m)={ov['D_r0_wr_horizon_minus_myopic_pp']:+.2f}pp"
    )
    print(f"  [D horizon winning sources] {exp_d['horizon_winning_sources']}")
    for bname, _, hi in ROUND_BUCKETS:
        if hi > 12:
            continue
        idxs = [i for i, (bk, _) in enumerate(root_sel_meta) if bk == bname]
        s = _summ_d(idxs)
        exp_d["by_bucket"][bname] = s
        print(
            f"  [D {bname:6s} n={s['n']:3d}] 3r(h-m)={s['D_3r_horizon_minus_myopic']:+.3f}±{s['D_3r_hm_se']:.3f} | "
            f"3r(h-greedy)={s['D_3r_horizon_minus_greedy']:+.3f} | R0_WR(h-m)={s['D_r0_wr_horizon_minus_myopic_pp']:+5.2f}pp"
        )
    return exp_d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-ckpt", default=str(ROOT / "output/backpack_v3/buy/checkpoints/ladder_v2/best_master_plus.pt"))
    ap.add_argument("--v3-ckpt", default=str(ROOT / "output/backpack_v3/buy/checkpoints/ladder_v3/phase2/best_surv18_master.pt"))
    ap.add_argument("--out", default=str(ROOT / "output/backpack_v3/buy/diag_cross_eval_v078.json"))
    ap.add_argument("--e-games", type=int, default=160)
    ap.add_argument("--roots-per-bucket", type=int, default=30, help="per bucket per model (30 -> 360 total roots)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cat = get_catalog_v3()
    pm, pd, _ = load_spatial_policy(ROOT / "output/backpack_v3/checkpoints/spatial_policy_v5_fast.pt")
    pol = SpatialPolicyRunner(pm, pd, cat)
    aff = FastAffinityPlacer.from_checkpoint(ROOT / "output/backpack_v3/checkpoints/affinity_r5_best.pt", cat=cat, use_causal_physics=True)
    surr = V5SurrogateScorer.from_checkpoints([
        ROOT / "output/backpack_v3/checkpoints/v5_r4_best.pt",
        ROOT / "output/backpack_v3/checkpoints/v5_r5_best.pt",
    ], cat=cat)
    placer = BatchDirectPlacer(pol, surr, aff, cat=cat, chunk_b=64)

    train_bank = LadderOpponentBank("train")
    dev_bank = LadderOpponentBank("dev")
    train_mm = AuthenticMatchmaker(train_bank, cache_size=500)
    dev_mm = AuthenticMatchmaker(dev_bank, cache_size=500)
    encoder = ShopEncoder("Reaper", cat=cat)

    models = {
        "v2": load_buy_model(Path(args.v2_ckpt), encoder, device),
        "v3": load_buy_model(Path(args.v3_ckpt), encoder, device),
    }
    retriever = HumanTransitionRetriever(ROOT / "output/backpack_v3/buy/reaper_runs_1110.jsonl", dev_bank, cat)
    print(f"Built train-only HumanTransitionRetriever from {retriever.n_runs_used} Diamond+/Master+ runs (zero dev leakage).")

    res_e = run_experiment_e(models, placer, dev_bank, dev_mm, cat, encoder, device, n_games=args.e_games)
    roots = collect_stratified_roots(models, placer, dev_mm, dev_bank, cat, encoder, device, per_bucket_per_model=args.roots_per_bucket)
    res_abc, all_plans = run_experiments_abc(roots, models, placer, train_mm, train_bank, dev_mm, dev_bank, retriever, cat, encoder, device)
    res_d = run_experiment_d(roots, all_plans, models, placer, train_mm, train_bank, dev_mm, dev_bank, cat, encoder, device)

    report = {
        "sim_version": "0.7.8",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "n_roots": len(roots),
        "E": res_e,
        "A": res_abc["A"],
        "BC": res_abc["BC"],
        "D": res_d,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full A/B/C/D/E diagnostic report to {out_p} in {report['elapsed_s']}s")


if __name__ == "__main__":
    main()
