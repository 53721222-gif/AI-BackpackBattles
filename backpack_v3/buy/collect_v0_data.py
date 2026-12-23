"""Collect natural v0.7.8 authentic-matchmaking trajectories to train Post-Combat Value Network V0.

Runs 64-way vectorized episodes strictly against TRAIN opponents (zero dev leakage!), mixing:
- ladder_v2 & ladder_v3 (greedy T=0.0 + exploratory T=0.35..0.45)
- Both Master (start_rating=400, bm=False) and Diamond (start_rating=350, bm=True)
so V0 covers all 5 subclasses, economy states, brink-of-death states, 10-win decisions, and R11-18 survival.
Saves compact numpy arrays to `output/backpack_v3/buy/v0_dataset.npz`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from backpack_v3 import ROOT
from backpack_v3.affinity_placer import FastAffinityPlacer
from backpack_v3.batch_direct import BatchDirectPlacer
from backpack_v3.buy.buy_model import BuyTransformerV1, ShopEncoder, collate_shop_obs
from backpack_v3.buy.diag_cross_eval import apply_shop_action, encode_single, load_buy_model
from backpack_v3.buy.fast_shop import FastShopEnv
from backpack_v3.buy.ladder_rules import AuthenticMatchmaker, episode_rating_deltas, rating_change
from backpack_v3.buy.value_net import ValueStateEncoder
from backpack_v3.buy.vec_env import LadderOpponentBank
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.model import V5SurrogateScorer
from backpack_v3.sim_backend import assemble_for_sim_v3, get_v3_simulator
from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy


@torch.no_grad()
def collect_batch_episodes(
    n_games: int,
    policy_name: str,
    models: Dict[str, BuyTransformerV1],
    placer: BatchDirectPlacer,
    train_mm: AuthenticMatchmaker,
    train_bank: LadderOpponentBank,
    cat,
    shop_enc: ShopEncoder,
    val_enc: ValueStateEncoder,
    device: torch.device,
    *,
    start_rating: float,
    temperature: float,
    base_ep_id: int,
    seed: int,
    env_pool: List[FastShopEnv],
) -> Tuple[List[Dict[str, np.ndarray]], List[np.ndarray], List[int], List[int], dict]:
    """Run `n_games` episodes in parallel chunks of len(env_pool), returning encoded non-terminal post-combat states + targets."""
    sim = get_v3_simulator()
    bm = start_rating < 400.0
    rng = random.Random(seed)
    pool_n = len(env_pool)

    obs_all: List[Dict[str, np.ndarray]] = []
    tgt_all: List[np.ndarray] = []
    ep_ids: List[int] = []
    rnd_ids: List[int] = []
    wins_log: List[int] = []
    s18_log: List[int] = []
    c10_log: List[int] = []
    rt_opt_log: List[float] = []
    rt_cont_log: List[float] = []
    sub_counts = Counter()
    total_rounds = 0

    done_games = 0
    while done_games < n_games:
        bsz = min(pool_n, n_games - done_games)
        envs = env_pool[:bsz]
        ep_pol = []
        for i in range(bsz):
            envs[i].reset(seed=seed + (done_games + i) * 31 + 7)
            if policy_name == "mix":
                ep_pol.append("v2" if rng.random() < 0.5 else "v3")
            else:
                ep_pol.append(policy_name)

        done_f = [False] * bsz
        ep_res: List[List[bool]] = [[] for _ in range(bsz)]
        ep_rec_cls: List[List[str]] = [[] for _ in range(bsz)]
        # Per-episode step buffers: (encoded_obs_dict, wins_so_far_after_round, round_num)
        ep_steps: List[List[tuple]] = [[] for _ in range(bsz)]

        while not all(done_f):
            alive = [i for i in range(bsz) if not done_f[i]]
            total_rounds += len(alive)
            # Batch shop phase grouped by policy
            for pname in ("v2", "v3"):
                sub = [i for i in alive if ep_pol[i] == pname]
                if not sub:
                    continue
                in_s = list(sub)
                sc = {i: 0 for i in sub}
                lk = {i: set() for i in sub}
                sm = {i: set() for i in sub}
                cr_c = {i: 0 for i in sub}
                model = models[pname]
                while in_s:
                    obs_l, ow_l, cr_l = [], [], []
                    for i in in_s:
                        lw = (1.0 if ep_res[i][-1] else 0.0) if ep_res[i] else 0.5
                        ob, ow, cr = encode_single(
                            envs[i], shop_enc, actions_this_round=sc[i], last_won=lw,
                            locked_toggled=lk[i], smod_toggled=sm[i], craft_toggled=cr_c[i],
                        )
                        obs_l.append(ob); ow_l.append(ow); cr_l.append(cr)
                    batch = collate_shop_obs(obs_l, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        logits, _, _, _ = model(batch)
                    lf = logits.float()
                    if temperature <= 1e-4:
                        acts = lf.argmax(dim=-1).cpu().tolist()
                    else:
                        probs = F.softmax(lf / float(temperature), dim=-1)
                        acts = torch.multinomial(probs, num_samples=1).squeeze(-1).cpu().tolist()
                    nxt = []
                    for i, act, ow, cr in zip(in_s, acts, ow_l, cr_l):
                        ended, dc = apply_shop_action(envs[i], int(act), ow, cr, lk[i], sm[i])
                        sc[i] += 1; cr_c[i] += dc
                        if not ended and sc[i] < 36:
                            nxt.append(i)
                    in_s = nxt

            # Place all alive boards fast (PPO-Fast)
            raw_boards = []
            af_l, ks_l, ra_l = [], [], []
            for i in alive:
                e = envs[i]
                raw_boards.append({
                    "character": e.character, "round": int(e.progress.round),
                    "rating": start_rating, "items": e.items, "storage": e.storage,
                })
                af_l.append(e.active_fusions)
                ks_l.append(e.keep_storage_uids)
                ra_l.append(e.require_active_uids)
            placed = placer.place_batch(
                raw_boards, k_per_state=6, lns_waves=1, repairs_per_wave=4,
                do_bag_polish=False, do_gem_polish=False,
                active_fusions_list=af_l, keep_storage_uids_list=ks_l, require_active_uids_list=ra_l,
                seed=rng.randrange(1 << 30),
            )

            # Snapshot pre-combat post-shopping state (after layout adoption) + run 1 matched v0.7.8 fight
            pre_snaps = []
            pairs = []
            opp_chars = []
            for i, pr in zip(alive, placed):
                e = envs[i]
                rnd = int(e.progress.round)
                pw = int(e.progress.wins)
                e.adopt_layout(pr["board"])
                pre_snaps.append((
                    list(e.items), list(e.storage), list(e.offers), list(e.active_fusions),
                    e.subclass, int(e.progress.gold), rnd,
                ))
                cb = e.end_shop()
                ch = sim.pack_side(assemble_for_sim_v3(cb, cat.bag_keys), strict=True)
                opp = train_mm.sample_matched(
                    cur_rating=start_rating, round_num=rnd, player_wins=pw, k=1, rng=rng,
                    recent_classes=ep_rec_cls[i],
                )[0]
                opp_chars.append(opp.get("character", ""))
                oh = train_bank.cache.get(opp)
                opt = sim.make_options(
                    seed=rng.randrange(1 << 30), round_id=rnd, below_master=bm,
                    formal_ev_gate=500000, max_time=90.0,
                )
                pairs.append((ch, oh, opt))

            sim_out = sim.run_batch(pairs, n_threads=18, training=True)
            for i, rsim, ocls, psnap in zip(alive, sim_out, opp_chars, pre_snaps):
                e = envs[i]
                won = bool(rsim.player_wins)
                ep_res[i].append(won)
                ep_rec_cls[i].append(ocls)
                _, _, is_d = e.settle(won)
                if not is_d:
                    # Encode exact (pre-combat board + active_fusions, deterministic post-combat progress)
                    b_it, st_it, offs, afus, subc, ugold, prev_r = psnap
                    prog = e.progress
                    perfect10 = bool(prog.survival and (sum(1 for x in ep_res[i][:10] if not x) == 0))
                    v_obs = val_enc.encode_branch(
                        board_items=b_it, storage_items=st_it, offers=offs, active_fusions=afus,
                        subclass=subc, unspent_gold=ugold,
                        next_round=int(prog.round), next_wins=int(prog.wins), next_losses=int(prog.losses),
                        next_hearts=int(prog.hearts), next_survival=bool(prog.survival),
                        next_perfect10=perfect10, prev_won=(1.0 if won else 0.0),
                        start_rating=start_rating,
                    )
                    ep_steps[i].append((v_obs, int(prog.wins), prev_r))
                else:
                    done_f[i] = True
                    sub_counts[e.subclass or "None"] += 1

        # Backfill exact terminal Game.gd targets for each completed episode
        for i in range(bsz):
            gid = base_ep_id + done_games + i
            rseq = ep_res[i]
            tot_w = sum(rseq)
            dl = episode_rating_deltas(start_rating, rseq, bonus=False)
            rt_cont = dl["continue_all"]
            rt_opt = dl["oracle_10"]
            s18 = dl["survived_18"]
            c10 = dl["reached_10"]
            wins_log.append(tot_w)
            s18_log.append(int(s18 > 0.5))
            c10_log.append(int(c10 > 0.5))
            rt_opt_log.append(rt_opt)
            rt_cont_log.append(rt_cont)

            for v_obs, w_after, prev_r in ep_steps[i]:
                rem_w = float(tot_w - w_after)
                obs_all.append(v_obs)
                tgt_all.append(np.array([rt_opt, rt_cont, rem_w, s18, c10], dtype=np.float32))
                ep_ids.append(gid)
                rnd_ids.append(prev_r)

        done_games += bsz

    stats = {
        "n_games": n_games,
        "n_states": len(obs_all),
        "total_rounds": total_rounds,
        "avg_wins": float(np.mean(wins_log)),
        "s18_pct": 100.0 * float(np.mean(s18_log)),
        "c10_pct": 100.0 * float(np.mean(c10_log)),
        "net_rt_cont": float(np.mean(rt_cont_log)),
        "net_rt_opt": float(np.mean(rt_opt_log)),
        "subs": dict(sub_counts),
    }
    return obs_all, tgt_all, ep_ids, rnd_ids, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-ckpt", default=str(ROOT / "output/backpack_v3/buy/checkpoints/ladder_v2/best_master_plus.pt"))
    ap.add_argument("--v3-ckpt", default=str(ROOT / "output/backpack_v3/buy/checkpoints/ladder_v3/phase2/best_surv18_master.pt"))
    ap.add_argument("--out", default=str(ROOT / "output/backpack_v3/buy/v0_dataset.npz"))
    ap.add_argument("--scale", type=float, default=1.0, help="1.0 = 3200 games; 0.05 = quick smoke")
    ap.add_argument("--seed", type=int, default=61000)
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
    train_mm = AuthenticMatchmaker(train_bank, cache_size=500)
    shop_enc = ShopEncoder("Reaper", cat=cat)
    val_enc = ValueStateEncoder("Reaper", cat=cat)
    models = {
        "v2": load_buy_model(Path(args.v2_ckpt), shop_enc, device),
        "v3": load_buy_model(Path(args.v3_ckpt), shop_enc, device),
    }

    # Diverse training mix covering Master 400 + Diamond 350, v2 + v3 + mix, greedy + exploratory temperatures
    plan = [
        ("v2_m400_T0",   "v2",  400.0, 0.00, max(8, int(round(500 * args.scale)))),
        ("v2_m400_T035", "v2",  400.0, 0.35, max(8, int(round(500 * args.scale)))),
        ("v3_m400_T0",   "v3",  400.0, 0.00, max(8, int(round(500 * args.scale)))),
        ("v3_m400_T035", "v3",  400.0, 0.35, max(8, int(round(500 * args.scale)))),
        ("mix_m400_T05", "mix", 400.0, 0.50, max(8, int(round(400 * args.scale)))),
        ("v2_d350_T025", "v2",  350.0, 0.25, max(8, int(round(400 * args.scale)))),
        ("v3_d350_T025", "v3",  350.0, 0.25, max(8, int(round(400 * args.scale)))),
    ]

    env_pool = [FastShopEnv("Reaper", seed=1 + i) for i in range(64)]
    all_obs: List[Dict[str, np.ndarray]] = []
    all_tgt: List[np.ndarray] = []
    all_ep: List[int] = []
    all_rnd: List[int] = []
    base_ep = 0
    tot_rounds = 0

    for idx, (tag, pol_n, rt, temp, ng) in enumerate(plan):
        ts = time.perf_counter()
        ob, tg, eids, rids, st = collect_batch_episodes(
            ng, pol_n, models, placer, train_mm, train_bank, cat, shop_enc, val_enc, device,
            start_rating=rt, temperature=temp, base_ep_id=base_ep, seed=args.seed + idx * 100000,
            env_pool=env_pool,
        )
        all_obs.extend(ob); all_tgt.extend(tg); all_ep.extend(eids); all_rnd.extend(rids)
        base_ep += ng
        tot_rounds += st["total_rounds"]
        dt = time.perf_counter() - ts
        print(
            f"[{tag:13s}] games={ng:4d} states={st['n_states']:5d} | wins={st['avg_wins']:5.2f} "
            f"s18={st['s18_pct']:4.1f}% c10={st['c10_pct']:4.1f}% netRt(cont={st['net_rt_cont']:+5.2f}, opt={st['net_rt_opt']:+5.2f}) | "
            f"{st['total_rounds']/max(dt,0.1):.1f}r/s ({dt:.1f}s)"
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.stack([o[k] for o in all_obs], axis=0) for k in all_obs[0].keys()}
    arrays["targets"] = np.stack(all_tgt, axis=0)
    arrays["ep_ids"] = np.asarray(all_ep, dtype=np.int32)
    arrays["rounds"] = np.asarray(all_rnd, dtype=np.int16)
    np.savez_compressed(out_p, **arrays)
    dt_tot = time.perf_counter() - t0
    print(f"\nSaved {len(all_obs)} post-combat states from {base_ep} games to {out_p} ({out_p.stat().st_size/1e6:.1f} MB) in {dt_tot:.1f}s ({tot_rounds/max(dt_tot,0.1):.1f} r/s)")


if __name__ == "__main__":
    main()
