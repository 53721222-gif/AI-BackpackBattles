"""Strong-Placement Transfer & Diagnostic Exam for Reaper Shop-Buying AI (Step 6B).

Compares the EXACT SAME Buy AI checkpoint (best_master_plus.pt) on identical unseen Diamond & Master+
games paired with 3 progressively stronger Placement AI tiers (zero dev opponent leakage!):
  1. PPO-Fast      (K=6,  LNS=1x4, zero-sim, ~28 ms/b)
  2. FastDirect-v2 (K=16, LNS=2x8 + bag/gem polish, zero-sim, ~190 ms/b)
  3. Online-Rerank (K=20, LNS=2x8 + Top-12 v0.7.6 real-battle rerank on TRAIN opps, ~0.45 s/b)

Also prints round-by-round win-rate curve (R1..R18) and top late-game builds to diagnose exact strengths/gaps!
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time
from typing import Dict, List

import numpy as np
import torch

from backpack_v3 import ROOT
from backpack_v3.affinity_placer import FastAffinityPlacer
from backpack_v3.batch_direct import BatchDirectPlacer, count_satisfied_fusions
from backpack_v3.buy.buy_model import BuyTransformerV1, ShopEncoder, collate_shop_obs
from backpack_v3.buy.vec_env import LADDER_TIERS, LadderOpponentBank, VecReaperShopEnv
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.model import V5SurrogateScorer
from backpack_v3.sim_backend import assemble_for_sim_v3, get_v3_simulator
from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy


@torch.no_grad()
def run_transfer_tier(
    model: BuyTransformerV1,
    placer: BatchDirectPlacer,
    dev_bank: LadderOpponentBank,
    train_bank: LadderOpponentBank,
    tier_idx: int,
    *,
    mode: str,
    n_games: int = 48,
    seed: int = 300000,
    device: torch.device = torch.device("cuda"),
) -> dict:
    model.eval()
    cat = get_catalog_v3()
    sim = get_v3_simulator()
    rng = random.Random(seed ^ 0x13579)

    if mode == "ppo_fast":
        K, W, R, bag_p, gem_p, rerank_k = 6, 1, 4, False, False, 0
    elif mode == "fast_direct_v2":
        K, W, R, bag_p, gem_p, rerank_k = 16, 2, 8, True, True, 0
    elif mode == "online_rerank":
        K, W, R, bag_p, gem_p, rerank_k = 20, 2, 8, True, True, 10
    else:
        raise ValueError(mode)

    env_vec = VecReaperShopEnv(
        n_envs=n_games,
        placer=placer,
        opp_bank=dev_bank,
        tier_idx=tier_idx,
        prior_mix=0.0,
        k_per_state=K,
        lns_waves=W,
        repairs_per_wave=R,
        aux_fights=1,
        alpha_pbrs=0.0,
        base_seed=seed,
    )

    done_flags = [False] * n_games
    completed: List[dict] = []
    wr_by_round: Dict[int, List[int]] = {}
    t_place_tot = 0.0
    n_boards_tot = 0
    t_start = time.perf_counter()

    while len(completed) < n_games:
        alive_idx = [i for i in range(n_games) if not done_flags[i]]
        if not alive_idx:
            break
        in_shop = list(alive_idx)
        while in_shop:
            obs_list = [env_vec.encode_env(i) for i in in_shop]
            batch = collate_shop_obs(obs_list, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, _, _, _ = model(batch)
            actions = logits.float().argmax(dim=-1).cpu().tolist()
            still = []
            for ei, act in zip(in_shop, actions):
                if not env_vec.step_shop_action(ei, int(act)):
                    still.append(ei)
            in_shop = still

        # Place alive boards (with optional online v0.7.6 Top-K reranking using TRAIN opps!)
        t0 = time.perf_counter()
        raw_boards = []
        af_list, ks_list, ra_list = [], [], []
        for ei in alive_idx:
            e = env_vec.envs[ei]
            raw_boards.append({
                "character": e.character,
                "round": e.progress.round,
                "rating": 400.0 if tier_idx >= 5 else 200.0,
                "items": e.items,
                "storage": e.storage,
            })
            af_list.append(e.active_fusions)
            ks_list.append(e.keep_storage_uids)
            ra_list.append(e.require_active_uids)

        if rerank_k <= 0:
            placed_results = placer.place_batch(
                raw_boards, k_per_state=K, lns_waves=W, repairs_per_wave=R,
                do_bag_polish=bag_p, do_gem_polish=gem_p,
                active_fusions_list=af_list, keep_storage_uids_list=ks_list,
                require_active_uids_list=ra_list, seed=rng.randrange(1 << 30),
            )
            chosen_boards = [p["board"] for p in placed_results]
        else:
            # Generate 2 diverse batches (different seeds) -> collect multiple top candidates per env and rerank with v0.7.6!
            # Cleanest: run 3 independent fast_direct_v2 seeds + bag/gem polish -> pick top by 16-fight TRAIN-opp CRN!
            cand_lists = [[] for _ in alive_idx]
            for s_i in range(4):
                pr = placer.place_batch(
                    raw_boards, k_per_state=8, lns_waves=2, repairs_per_wave=6,
                    do_bag_polish=True, do_gem_polish=True,
                    active_fusions_list=af_list, keep_storage_uids_list=ks_list,
                    require_active_uids_list=ra_list, seed=rng.randrange(1 << 30),
                )
                for idx_a, res_a in enumerate(pr):
                    cand_lists[idx_a].append(res_a)
            # Batch-simulate all 4 candidates × 16 TRAIN opponents in ONE 18-thread C++ call!
            pairs = []
            meta_slices = []
            below_master = (tier_idx < 5)
            n_rr_fights = 16
            for idx_a, ei in enumerate(alive_idx):
                e = env_vec.envs[ei]
                rnd = int(e.progress.round)
                # Keep only candidates maximizing satisfied_fusions (strict Req 2!)
                max_sat = max(c["satisfied_fusions"] for c in cand_lists[idx_a])
                elig = [c for c in cand_lists[idx_a] if c["satisfied_fusions"] == max_sat]
                search_opps = train_bank.sample_opponents(tier_idx, rnd, n_rr_fights, rng, prior_mix=0.0)
                opp_hs = [train_bank.get_handle(o) for o in search_opps]
                opts = [
                    sim.make_options(seed=rng.randrange(1 << 30), round_id=rnd, below_master=below_master, formal_ev_gate=500000, max_time=90.0)
                    for _ in range(n_rr_fights)
                ]
                start_p = len(pairs)
                for c in elig:
                    cb = {
                        "character": e.character, "round": rnd, "rating": 400.0 if tier_idx >= 5 else 200.0,
                        "health_override": int(e.base_health), "base_max_stamina": 5, "snapshot_stamina": float(e.base_stamina),
                        "class_modifiers": {"stamina": float(e.base_stamina)}, "prior_wins": int(e.progress.wins),
                        "items": c["board"]["items"], "storage": c["board"].get("storage", []),
                    }
                    ch = sim.pack_side(assemble_for_sim_v3(cb, cat.bag_keys), strict=True)
                    for oh, opt in zip(opp_hs, opts):
                        pairs.append((ch, oh, opt))
                meta_slices.append((elig, start_p, n_rr_fights))

            rr_out = sim.run_batch(pairs, n_threads=18, training=True) if pairs else []
            chosen_boards = []
            placed_results = []
            for elig, start_p, nf in meta_slices:
                best_c = elig[0]
                best_wr = -1.0
                for ci, c in enumerate(elig):
                    seg = rr_out[start_p + ci * nf : start_p + (ci + 1) * nf]
                    wr = sum(int(r.player_wins) for r in seg) / float(nf)
                    if wr > best_wr + 1e-9 or (abs(wr - best_wr) <= 1e-9 and c["surr_score"] > best_c["surr_score"]):
                        best_wr = wr
                        best_c = c
                chosen_boards.append(best_c["board"])
                placed_results.append(best_c)

        t_place_tot += time.perf_counter() - t0
        n_boards_tot += len(alive_idx)

        # Adopt + fight UNSEEN DEV opponents!
        combat_boards = []
        for ei, pres, cb_placed in zip(alive_idx, placed_results, chosen_boards):
            e = env_vec.envs[ei]
            st = env_vec.ep_stats[ei]
            st["craft_req"] += int(pres["total_fusions"])
            st["craft_sat"] += int(pres["satisfied_fusions"])
            e.adopt_layout(cb_placed)
            combat_boards.append(e.end_shop())

        pairs_ev = []
        below_master = (tier_idx < 5)
        for ei, cb in zip(alive_idx, combat_boards):
            e = env_vec.envs[ei]
            rnd = int(e.progress.round)
            ch = sim.pack_side(assemble_for_sim_v3(cb, cat.bag_keys), strict=True)
            opp = dev_bank.sample_opponents(tier_idx, rnd, 1, rng, prior_mix=0.0)[0]
            oh = dev_bank.get_handle(opp)
            opt = sim.make_options(seed=rng.randrange(1 << 30), round_id=rnd, below_master=below_master, formal_ev_gate=500000, max_time=90.0)
            pairs_ev.append((ch, oh, opt))
        ev_out = sim.run_batch(pairs_ev, n_threads=18, training=True)

        for ei, rsim in zip(alive_idx, ev_out):
            e = env_vec.envs[ei]
            rnd = int(e.progress.round)
            won = bool(rsim.player_wins)
            wr_by_round.setdefault(rnd, []).append(int(won))
            _, _, done = e.settle(won)
            env_vec.last_won[ei] = 1.0 if won else 0.0
            env_vec.actions_this_round[ei] = 0
            env_vec.locked_toggled_slots[ei].clear()
            env_vec.shop_mod_toggled_uids[ei].clear()
            env_vec.craft_toggled_count[ei] = 0
            env_vec.cached_craftables[ei] = e.list_craftable_recipes(max_groups=8)
            if done:
                done_flags[ei] = True
                st = env_vec.ep_stats[ei]
                completed.append({
                    "wins": int(e.progress.wins),
                    "c10": int(e.progress.wins >= 10),
                    "w15": int(e.progress.wins >= 15),
                    "s18": int(e.progress.rounds_played == 18 and e.progress.hearts > 0),
                    "subclass": e.subclass or "None",
                    "craft_req": st["craft_req"],
                    "craft_sat": st["craft_sat"],
                })

    wins = [c["wins"] for c in completed]
    c_req = sum(c["craft_req"] for c in completed)
    c_sat = sum(c["craft_sat"] for c in completed)
    r_curve = {r: round(100.0 * np.mean(v), 1) for r, v in sorted(wr_by_round.items()) if len(v) >= 5}
    return {
        "tier": LADDER_TIERS[tier_idx],
        "mode": mode,
        "n_games": len(wins),
        "avg_wins": float(np.mean(wins)),
        "survive_18_pct": 100.0 * float(np.mean([c["s18"] for c in completed])),
        "clear_10_pct": 100.0 * float(np.mean([c["c10"] for c in completed])),
        "wins_15_pct": 100.0 * float(np.mean([c["w15"] for c in completed])),
        "craft_sat": c_sat,
        "craft_req": c_req,
        "place_ms_per_board": 1000.0 * t_place_tot / max(n_boards_tot, 1),
        "wall_s": time.perf_counter() - t_start,
        "round_wr_pct": r_curve,
        "subclasses": dict(Counter(c["subclass"] for c in completed)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "output/backpack_v3/buy/checkpoints/ladder_v1/best_master_plus.pt"))
    ap.add_argument("--n-games", type=int, default=64)
    ap.add_argument("--tiers", default="4,5")
    ap.add_argument("--out", default=str(ROOT / "output/backpack_v3/buy/eval_transfer_v1.json"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cat = get_catalog_v3()
    ck_dir = ROOT / "output/backpack_v3/checkpoints"
    pm, pd, _ = load_spatial_policy(ck_dir / "spatial_policy_v5_fast.pt")
    pol = SpatialPolicyRunner(pm, pd, cat)
    aff = FastAffinityPlacer.from_checkpoint(ck_dir / "affinity_r5_best.pt", cat=cat, use_causal_physics=True)
    surr = V5SurrogateScorer.from_checkpoints([ck_dir / "v5_r4_best.pt", ck_dir / "v5_r5_best.pt"], cat=cat)
    placer = BatchDirectPlacer(pol, surr, aff, cat=cat, chunk_b=64)

    dev_bank = LadderOpponentBank("dev")
    train_bank = LadderOpponentBank("train")
    enc = ShopEncoder("Reaper", cat=cat)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {"d_model": 256, "n_heads": 8, "n_layers": 6})
    model = BuyTransformerV1(
        enc.cat.n_items, enc.feat_table,
        d_model=int(cfg["d_model"]), n_heads=int(cfg["n_heads"]), n_layers=int(cfg["n_layers"]), d_ff=int(cfg["d_model"]) * 4,
    ).to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()

    all_res = []
    for ti in [int(x) for x in args.tiers.split(",") if x.strip()]:
        for mode in ("ppo_fast", "fast_direct_v2", "online_rerank"):
            r = run_transfer_tier(model, placer, dev_bank, train_bank, ti, mode=mode, n_games=args.n_games, seed=310000 + ti * 1000, device=device)
            all_res.append(r)
            r_early = np.mean([v for k, v in r["round_wr_pct"].items() if k <= 5]) if r["round_wr_pct"] else 0.0
            r_mid = np.mean([v for k, v in r["round_wr_pct"].items() if 6 <= k <= 10]) if r["round_wr_pct"] else 0.0
            r_late = np.mean([v for k, v in r["round_wr_pct"].items() if k >= 11]) if any(k >= 11 for k in r["round_wr_pct"]) else 0.0
            print(
                f"[{r['tier'].upper():11s} | {mode:14s}] wins={r['avg_wins']:5.2f} | c10={r['clear_10_pct']:5.1f}% | "
                f"w15+={r['wins_15_pct']:4.1f}% | craft={r['craft_sat']}/{r['craft_req']} | "
                f"place={r['place_ms_per_board']:5.1f}ms/b | R1-5={r_early:4.1f}% R6-10={r_mid:4.1f}% R11+={r_late:4.1f}%"
            )

    Path(args.out).write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[TRANSFER] Saved -> {args.out}")


if __name__ == "__main__":
    main()
