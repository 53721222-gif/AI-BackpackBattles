"""Unseen Verification Exam for PlanSearch-v1 (Master 400 Authentic, Diamond 350 Authentic, & Strict >=400).

Compares strictly on UNSEEN dev opponents (v0.7.8, zero leakage, zero future shop seed peeking):
- PlanSearch-v1 (myopic p(a) only) vs PlanSearch-v1 (full Q = p*V0_win + (1-p)*V0_loss)
- Final placement polish: FastDirect-v2 vs Online-Rerank
- Reports official Game.gd Net Rating (continue_all, stop_at_10, v0_decided_10, oracle_10),
  avg_wins, survive_18%, clear_10%, 4-band WR, subclass diversity, economy, craft_exec%, and sec/round.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from backpack_v3 import ROOT
from backpack_v3.affinity_placer import FastAffinityPlacer
from backpack_v3.batch_direct import BatchDirectPlacer
from backpack_v3.buy.buy_model import ShopEncoder
from backpack_v3.buy.diag_cross_eval import HumanTransitionRetriever, load_buy_model
from backpack_v3.buy.fast_shop import FastShopEnv
from backpack_v3.buy.ladder_rules import AuthenticMatchmaker, episode_rating_deltas, rating_change
from backpack_v3.buy.plan_search import PlanSearcherV1
from backpack_v3.buy.train_ppo import _subclass_entropy
from backpack_v3.buy.value_net import BuyValueNetV1, ValueStateEncoder, collate_value_obs
from backpack_v3.buy.vec_env import LadderOpponentBank
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.model import V5SurrogateScorer
from backpack_v3.sim_backend import assemble_for_sim_v3, get_v3_simulator
from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy


def load_value_net(ckpt_path: Path, val_enc: ValueStateEncoder, device: torch.device) -> BuyValueNetV1:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {"d_model": 192, "n_heads": 6, "n_layers": 4, "d_ff": 768})
    net = BuyValueNetV1(
        val_enc.cat.n_items, val_enc.feat_table,
        d_model=int(cfg["d_model"]), n_heads=int(cfg["n_heads"]),
        n_layers=int(cfg["n_layers"]), d_ff=int(cfg.get("d_ff", int(cfg["d_model"]) * 4)),
    ).to(device)
    net.load_state_dict(ck["model_state"])
    net.eval()
    return net


@torch.no_grad()
def eval_searcher_suite(
    tag: str,
    searcher: PlanSearcherV1,
    dev_mm: AuthenticMatchmaker,
    dev_bank: LadderOpponentBank,
    cat,
    *,
    start_rating: float,
    mm_mode: str,  # "authentic" | "strict_uniform"
    n_games: int,
    seed: int,
) -> dict:
    sim = get_v3_simulator()
    bm = start_rating < 400.0
    eval_rng = random.Random(seed)
    search_rng = random.Random(seed ^ 0x9E3779B9)
    env = FastShopEnv("Reaper", seed=seed)

    t0 = time.perf_counter()
    ep_results: List[List[bool]] = []
    v0_decided_deltas: List[float] = []
    v0_continued_at_10 = 0
    v0_stopped_at_10 = 0
    wr_by_rnd: Dict[int, List[int]] = defaultdict(list)
    subclasses = Counter()
    src_counts = Counter()
    final_items = Counter()
    r10_vals, r16_vals, r10_econs = [], [], []
    tot_craft_req = 0
    tot_craft_sat = 0
    tot_rounds = 0
    tot_search_sec = 0.0
    tot_rerolls_taken = 0

    for gi in range(n_games):
        env.reset(seed=seed + gi * 17)
        rseq: List[bool] = []
        rec_cls: List[str] = []
        v0_chose_stop_delta: Optional[float] = None

        while True:
            rnd = int(env.progress.round)
            pw = int(env.progress.wins)
            lw = (1.0 if rseq[-1] else 0.0) if rseq else 0.5
            perf10_so_far = (int(env.progress.losses) == 0)

            placed, info = searcher.decide_and_place_round(
                env, start_rating=start_rating, search_rng=search_rng,
                last_won=lw, perfect10_so_far=perf10_so_far,
            )
            src_counts[info["source"]] += 1
            tot_search_sec += float(info["sec"])
            tot_rerolls_taken += int(info["rerolls_taken"])
            tot_rounds += 1
            tot_craft_req += int(placed.get("total_fusions", 0))
            tot_craft_sat += int(placed.get("satisfied_fusions", 0))

            env.adopt_layout(placed["board"])
            if rnd == 10:
                r10_vals.append(float(sum(cat.spec_of(e["id"]).price for e in env.items if e["id"] in cat.key_to_idx)))
                r10_econs.append(int(sum(1 for e in env.items if e["id"] in env.shop_mod_keys)))
            elif rnd == 16:
                r16_vals.append(float(sum(cat.spec_of(e["id"]).price for e in env.items if e["id"] in cat.key_to_idx)))

            pre_items = list(env.items)
            pre_storage = list(env.storage)
            pre_offers = list(env.offers)
            pre_af = list(env.active_fusions)
            pre_sub = env.subclass
            pre_gold = int(env.progress.gold)
            pre_surv = bool(env.progress.survival)
            pre_hearts = int(env.progress.hearts)

            cb = env.end_shop()
            ch = sim.pack_side(assemble_for_sim_v3(cb, cat.bag_keys), strict=True)
            if mm_mode == "authentic":
                opp = dev_mm.sample_matched(
                    cur_rating=start_rating, round_num=rnd, player_wins=pw, k=1, rng=eval_rng,
                    recent_classes=rec_cls,
                )[0]
            else:
                opp = dev_bank.sample_opponents(5, rnd, 1, eval_rng, prior_mix=0.0)[0]
            oh = dev_bank.cache.get(opp)
            opt = sim.make_options(
                seed=eval_rng.randrange(1 << 30), round_id=rnd, below_master=bm,
                formal_ev_gate=500000, max_time=90.0,
            )
            rsim = sim.run_batch([(ch, oh, opt)], n_threads=4, training=True)[0]
            won = bool(rsim.player_wins)
            wr_by_rnd[rnd].append(int(won))
            rseq.append(won)
            rec_cls.append(opp.get("character", ""))

            _, _, is_d = env.settle(won)

            # Check V0 10-win stop vs continue decision right upon first reaching 10 wins!
            if (not is_d) and (not pre_surv) and int(env.progress.wins) == 10 and v0_chose_stop_delta is None:
                stop_d = rating_change(
                    start_rating, 10, int(env.progress.losses), pre_hearts,
                    False, bool(env.progress.losses == 0), bonus=False,
                )
                if searcher.value_net is not None:
                    v_ob = searcher.val_enc.encode_branch(
                        board_items=pre_items, storage_items=pre_storage, offers=pre_offers,
                        active_fusions=pre_af, subclass=pre_sub, unspent_gold=pre_gold,
                        next_round=int(env.progress.round), next_wins=10, next_losses=int(env.progress.losses),
                        next_hearts=int(env.progress.hearts), next_survival=True,
                        next_perfect10=bool(env.progress.losses == 0), prev_won=1.0, start_rating=start_rating,
                    )
                    vb = collate_value_obs([v_ob], device=searcher.device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(searcher.device.type == "cuda")):
                        cont_pred = float(searcher.value_net(vb).float()[0, 1].item())
                    if stop_d >= cont_pred:
                        v0_chose_stop_delta = stop_d
                        v0_stopped_at_10 += 1
                    else:
                        v0_continued_at_10 += 1
                else:
                    v0_continued_at_10 += 1

            if is_d:
                subclasses[env.subclass or "None"] += 1
                for e in env.items:
                    if e["id"] in cat.key_to_idx and not cat.spec_of(e["id"]).is_bag:
                        final_items[e["id"]] += 1
                break

        ep_results.append(rseq)
        dl = episode_rating_deltas(start_rating, rseq, bonus=False)
        v0_decided_deltas.append(v0_chose_stop_delta if v0_chose_stop_delta is not None else dl["continue_all"])

        if (gi + 1) % 20 == 0 or (gi + 1) == n_games:
            cur_w = float(np.mean([sum(x) for x in ep_results]))
            cur_d = [episode_rating_deltas(start_rating, x, bonus=False) for x in ep_results]
            cur_rt = float(np.mean([d["continue_all"] for d in cur_d]))
            cur_v0 = float(np.mean(v0_decided_deltas))
            cur_s18 = 100.0 * float(np.mean([d["survived_18"] for d in cur_d]))
            print(
                f"  [{tag:24s} {gi+1:3d}/{n_games}] wins={cur_w:5.2f} s18={cur_s18:4.1f}% "
                f"netRt(cont={cur_rt:+5.2f}, v0_10={cur_v0:+5.2f}) | {tot_search_sec/max(tot_rounds,1):.2f}s/rnd"
            )

    deltas = [episode_rating_deltas(start_rating, x, bonus=False) for x in ep_results]
    wins_a = [sum(x) for x in ep_results]
    cont_a = [d["continue_all"] for d in deltas]
    stop_a = [d["stop_at_10"] for d in deltas]
    orac_a = [d["oracle_10"] for d in deltas]

    def _bwr(lo, hi):
        vs = [v for r in range(lo, hi + 1) for v in wr_by_rnd.get(r, ())]
        return 100.0 * float(np.mean(vs)) if vs else 0.0

    sh, sstr = _subclass_entropy(subclasses)
    res = {
        "tag": tag,
        "n_games": n_games,
        "avg_wins": float(np.mean(wins_a)),
        "avg_wins_se": float(np.std(wins_a) / math.sqrt(n_games)),
        "surv18_pct": 100.0 * float(np.mean([d["survived_18"] for d in deltas])),
        "c10_pct": 100.0 * float(np.mean([d["reached_10"] for d in deltas])),
        "w15_pct": 100.0 * float(np.mean([1.0 if w >= 15 else 0.0 for w in wins_a])),
        "net_rt_continue": float(np.mean(cont_a)),
        "net_rt_continue_se": float(np.std(cont_a) / math.sqrt(n_games)),
        "net_rt_stop10": float(np.mean(stop_a)),
        "net_rt_v0_10": float(np.mean(v0_decided_deltas)),
        "net_rt_v0_10_se": float(np.std(v0_decided_deltas) / math.sqrt(n_games)),
        "net_rt_oracle10": float(np.mean(orac_a)),
        "v0_stop_vs_cont_at_10": [v0_stopped_at_10, v0_continued_at_10],
        "wr_r1_5": _bwr(1, 5),
        "wr_r6_10": _bwr(6, 10),
        "wr_r11_14": _bwr(11, 14),
        "wr_r15_18": _bwr(15, 18),
        "r10_val": float(np.mean(r10_vals)) if r10_vals else 0.0,
        "r16_val": float(np.mean(r16_vals)) if r16_vals else 0.0,
        "r10_econ": float(np.mean(r10_econs)) if r10_econs else 0.0,
        "craft_pct": 100.0 * tot_craft_sat / max(tot_craft_req, 1),
        "sub_entropy": sh,
        "sub_str": sstr,
        "top_sources": dict(src_counts.most_common(10)),
        "top_items": dict(final_items.most_common(10)),
        "sec_per_round": tot_search_sec / max(tot_rounds, 1),
        "rerolls_per_game": tot_rerolls_taken / max(n_games, 1),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(
        f">>> [{tag:24s}] wins={res['avg_wins']:5.2f}±{res['avg_wins_se']:.2f} s18={res['surv18_pct']:4.1f}% c10={res['c10_pct']:4.1f}% "
        f"w15={res['w15_pct']:4.1f}% | netRt(cont={res['net_rt_continue']:+5.2f}±{res['net_rt_continue_se']:.2f}, "
        f"stop10={res['net_rt_stop10']:+5.2f}, v0_10={res['net_rt_v0_10']:+5.2f}) | "
        f"WR={res['wr_r1_5']:4.1f}/{res['wr_r6_10']:4.1f}/{res['wr_r11_14']:4.1f}/{res['wr_r15_18']:4.1f}% | "
        f"H={sh:.2f} {sstr} | cr={res['craft_pct']:.1f}% | {res['sec_per_round']:.2f}s/rnd"
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-ckpt", default=str(ROOT / "output/backpack_v3/buy/checkpoints/ladder_v2/best_master_plus.pt"))
    ap.add_argument("--v3-ckpt", default=str(ROOT / "output/backpack_v3/buy/checkpoints/ladder_v3/phase2/best_surv18_master.pt"))
    ap.add_argument("--val-ckpt", default=str(ROOT / "output/backpack_v3/buy/checkpoints/value_v0.pt"))
    ap.add_argument("--out", default=str(ROOT / "output/backpack_v3/buy/eval_plan_search_v1.json"))
    ap.add_argument("--n-main", type=int, default=100)
    ap.add_argument("--n-ablate", type=int, default=64)
    ap.add_argument("--seed", type=int, default=75000)
    args = ap.parse_args()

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
    shop_enc = ShopEncoder("Reaper", cat=cat)
    val_enc = ValueStateEncoder("Reaper", cat=cat)

    models = {
        "v2": load_buy_model(Path(args.v2_ckpt), shop_enc, device),
        "v3": load_buy_model(Path(args.v3_ckpt), shop_enc, device),
    }
    val_net = load_value_net(Path(args.val_ckpt), val_enc, device)
    retriever = HumanTransitionRetriever(ROOT / "output/backpack_v3/buy/reaper_runs_1110.jsonl", dev_bank, cat)

    def _mk(vmode: str, fpmode: str) -> PlanSearcherV1:
        return PlanSearcherV1(
            models, val_net, placer, train_mm, train_bank, retriever, cat, shop_enc, val_enc, device,
            n_crn_opps=32, n_reroll_samples=3, max_reroll_depth=2,
            value_mode=vmode, final_placer_mode=fpmode,
        )

    report = {"sim_version": "0.7.8", "val_ckpt": args.val_ckpt, "suites": {}}
    suites = [
        ("m400_auth_myopic_v2pl",   400.0, "authentic",      "myopic", "fast_direct_v2", args.n_ablate, args.seed + 100),
        ("m400_auth_fullV0_v2pl",   400.0, "authentic",      "opt",    "fast_direct_v2", args.n_main,   args.seed + 100),
        ("m400_auth_fullV0_rrnk",   400.0, "authentic",      "opt",    "online_rerank",  args.n_ablate, args.seed + 100),
        ("d350_auth_fullV0_v2pl",   350.0, "authentic",      "opt",    "fast_direct_v2", args.n_main,   args.seed + 200),
        ("m400_strict_fullV0_v2pl", 400.0, "strict_uniform", "opt",    "fast_direct_v2", args.n_ablate, args.seed + 300),
    ]
    for tag, rt, mm_m, vm, fpm, ng, sd in suites:
        print(f"\n=== RUNNING {tag} (n={ng}, rt={rt}, mm={mm_m}, value={vm}, final_placer={fpm}) ===")
        res = eval_searcher_suite(tag, _mk(vm, fpm), dev_mm, dev_bank, cat, start_rating=rt, mm_mode=mm_m, n_games=ng, seed=sd)
        report["suites"][tag] = res
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSaved complete PlanSearch-v1 verification report to {args.out}")


if __name__ == "__main__":
    main()
