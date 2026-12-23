"""ladder_v4: Round-Boundary GAE + v0.7.8 Authentic RunDatabase.gd Matchmaking + Official Game.gd Net Rating RL.

Targets positive expected ranked rating at Mid-Diamond (start_rating=350 -> real Master 400 promotion!) with:
1. Exact Round-Boundary Macro-Step GAE (gamma=1.0, lambda_round=0.98): eliminates intra-round click discount
   dilution (0.995^180=0.40 -> 0.98^15=0.74) and intra-round TD bootstrap noise, restoring full credit from
   R11-18 endgame outcomes back to R1-5 economy/bag/sale decisions.
2. Authentic RunDatabase.gd prior_wins + rating + recent_classes matchmaking on v0.7.8 (37k fights/s).
3. Official Game.gd terminal net-rating reward + 8-fight unbiased WR shaping + 18-round survival alignment
   (100% zero hardcoding, zero dev opponent leakage).
4. Smooth 4-stage Authentic Ranked Ladder: AUTH_PLT_250 -> AUTH_DIA_300 -> AUTH_DIA_350 -> AUTH_DIA_385.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from backpack_v3 import ROOT
from backpack_v3.affinity_placer import FastAffinityPlacer
from backpack_v3.batch_direct import BatchDirectPlacer
from backpack_v3.buy.buy_model import BuyTransformerV1, ShopEncoder, collate_shop_obs
from backpack_v3.buy.train_ladder_v2 import ppo_update_v2
from backpack_v3.buy.train_ppo import _subclass_entropy
from backpack_v3.buy.vec_env import LadderOpponentBank, VecReaperShopEnv
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.model import V5SurrogateScorer
from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy


V4_STAGES = [
    {"name": "AUTH_PLT_250", "rating": 250.0, "promo_net_rt": 1.80, "max_iters": 12},
    {"name": "AUTH_DIA_300", "rating": 300.0, "promo_net_rt": 1.20, "max_iters": 14},
    {"name": "AUTH_DIA_350", "rating": 350.0, "promo_net_rt": 1.20, "max_iters": 24},
    {"name": "AUTH_DIA_385", "rating": 385.0, "promo_net_rt": 99.0, "max_iters": 30},
]


def collect_rollout_round_gae(
    vec_env: VecReaperShopEnv,
    model: BuyTransformerV1,
    n_rounds: int,
    device: torch.device,
    *,
    gamma: float = 1.0,
    gae_lambda_round: float = 0.98,
    on_round=None,
) -> Tuple[Dict[str, torch.Tensor], List[dict], dict]:
    """Collect `n_rounds` combat rounds across N envs with EXACT Round-Boundary Macro-Step GAE!

    In the round-level MDP, all shop actions within round r share the exact round-level advantage A_r
    computed against V(s_{r, start}) across combat boundaries (1..18 steps instead of ~180 click steps!).
    """
    model.eval()
    N = vec_env.n_envs
    trajs: List[List[dict]] = [[] for _ in range(N)]
    round_recs: List[List[dict]] = [[] for _ in range(N)]
    ep_start_idx = [0] * N
    completed_eps: List[dict] = []

    t_pol = t_shop = t_place = t_adopt = t_sim = t_settle = 0.0
    t_wall0 = time.perf_counter()

    late_rounds = 0
    for _r in range(n_rounds):
        late_rounds += sum(e.progress.round >= 13 for e in vec_env.envs)
        if on_round is not None:
            on_round(vec_env)
        round_start_idx = [len(trajs[i]) for i in range(N)]
        round_v_start = [0.0] * N
        in_shop = list(range(N))
        first_step_of_round = True

        while in_shop:
            t0 = time.perf_counter()
            obs_list = [vec_env.encode_env(i) for i in in_shop]
            t_shop += time.perf_counter() - t0

            t0 = time.perf_counter()
            batch = collate_shop_obs(obs_list, device=device)
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits, values, *_ = model(batch)
                logits_f = logits.float()
                log_probs_all = F.log_softmax(logits_f, dim=-1)
                probs = log_probs_all.exp()
                actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
                act_logp = log_probs_all.gather(1, actions.unsqueeze(1)).squeeze(1)

            act_cpu = actions.cpu().tolist()
            logp_cpu = act_logp.cpu().tolist()
            val_cpu = values.float().cpu().tolist()
            t_pol += time.perf_counter() - t0

            if first_step_of_round:
                for j, ei in enumerate(in_shop):
                    round_v_start[ei] = float(val_cpu[j])
                first_step_of_round = False

            t0 = time.perf_counter()
            still_shopping = []
            for j, ei in enumerate(in_shop):
                act_i = int(act_cpu[j])
                trajs[ei].append({
                    "obs": obs_list[j],
                    "action": act_i,
                    "logp": float(logp_cpu[j]),
                    "value": float(val_cpu[j]),
                    "wr_aux": 0.5,
                    "final_wins": -1.0,
                })
                ended = vec_env.step_shop_action(ei, act_i)
                if not ended:
                    still_shopping.append(ei)
            t_shop += time.perf_counter() - t0
            in_shop = still_shopping

        round_res, comp_eps, tm = vec_env.resolve_combat_batch(list(range(N)))
        t_place += tm["place_s"]
        t_adopt += tm["adopt_s"]
        t_sim += tm["sim_s"]
        t_settle += tm["settle_s"]
        completed_eps.extend(comp_eps)

        for ei in range(N):
            rr = round_res[ei]
            s0 = round_start_idx[ei]
            s1 = len(trajs[ei])
            round_recs[ei].append({
                "start_idx": s0,
                "end_idx": s1,
                "v_start": float(round_v_start[ei]),
                "reward": float(rr["reward"]),
                "done": bool(rr["done"]),
            })
            for ti in range(s0, s1):
                trajs[ei][ti]["wr_aux"] = float(rr["wr_aux"])
            if rr["done"]:
                fw = float(rr["final_wins_if_done"])
                for ti in range(ep_start_idx[ei], s1):
                    trajs[ei][ti]["final_wins"] = fw
                ep_start_idx[ei] = s1

    # Bootstrap V(s_{next_round, start}) for incomplete episodes at rollout boundary
    next_obs_list = [vec_env.encode_env(i) for i in range(N)]
    next_batch = collate_shop_obs(next_obs_list, device=device)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, next_vals, *_ = model(next_batch)
    next_vals_cpu = next_vals.float().cpu().tolist()

    flat_obs, flat_act, flat_logp, flat_val = [], [], [], []
    flat_adv, flat_ret, flat_wr, flat_fw, flat_fw_mask = [], [], [], [], []
    first_episode = []

    for ei in range(N):
        tr = trajs[ei]
        T = len(tr)
        adv = np.zeros(T, dtype=np.float32)
        ret = np.zeros(T, dtype=np.float32)
        next_v = float(next_vals_cpu[ei])
        gae = 0.0
        for rrec in reversed(round_recs[ei]):
            mask = 0.0 if rrec["done"] else 1.0
            delta = rrec["reward"] + gamma * next_v * mask - rrec["v_start"]
            gae = delta + gamma * gae_lambda_round * mask * gae
            ret_r = gae + rrec["v_start"]
            next_v = rrec["v_start"]
            adv[rrec["start_idx"] : rrec["end_idx"]] = gae
            ret[rrec["start_idx"] : rrec["end_idx"]] = ret_r

        first_end = next((r["end_idx"] for r in round_recs[ei] if r["done"]), T)
        for t in range(T):
            first_episode.append(t < first_end)
            row = tr[t]
            flat_obs.append(row["obs"])
            flat_act.append(row["action"])
            flat_logp.append(row["logp"])
            flat_val.append(row["value"])
            flat_adv.append(float(adv[t]))
            flat_ret.append(float(ret[t]))
            flat_wr.append(row["wr_aux"])
            fw = row["final_wins"]
            flat_fw.append(fw / 18.0 if fw >= 0.0 else 0.0)
            flat_fw_mask.append(1.0 if fw >= 0.0 else 0.0)

    rollout: Dict[str, torch.Tensor] = {}
    for k in flat_obs[0].keys():
        rollout[k] = torch.from_numpy(np.stack([o[k] for o in flat_obs], axis=0))
    rollout["action"] = torch.tensor(flat_act, dtype=torch.long)
    rollout["old_logp"] = torch.tensor(flat_logp, dtype=torch.float32)
    rollout["old_val"] = torch.tensor(flat_val, dtype=torch.float32)
    rollout["adv"] = torch.tensor(flat_adv, dtype=torch.float32)
    rollout["ret"] = torch.tensor(flat_ret, dtype=torch.float32)
    rollout["wr_aux"] = torch.tensor(flat_wr, dtype=torch.float32)
    rollout["final_wins"] = torch.tensor(flat_fw, dtype=torch.float32)
    rollout["fw_mask"] = torch.tensor(flat_fw_mask, dtype=torch.float32)
    rollout["first_episode"] = torch.tensor(first_episode, dtype=torch.bool)

    wall = time.perf_counter() - t_wall0
    tot_rounds = N * n_rounds
    perf = {
        "wall_s": wall,
        "late_rounds": late_rounds,
        "rounds_per_s": tot_rounds / max(wall, 1e-6),
        "n_steps": len(flat_act),
        "pol_s": t_pol,
        "shop_s": t_shop,
        "place_s": t_place,
        "adopt_s": t_adopt,
        "sim_s": t_sim,
        "settle_s": t_settle,
    }
    return rollout, completed_eps, perf


@torch.no_grad()
def eval_authentic_suite(
    model: BuyTransformerV1,
    placer: BatchDirectPlacer,
    dev_bank: LadderOpponentBank,
    *,
    start_rating: float,
    n_games: int = 64,
    temperature: float = 0.0,
    late_round: int = 13,
    late_k: int = 8,
    late_waves: int = 1,
    late_repairs: int = 6,
    seed: int = 91000,
    episodes=None,
    rerank_bank=None,
    use_v2_encoder=False,
    history=None,
    start_states=None,
    force_subclass=None,
    capture_roots=None,
    device: torch.device = torch.device("cuda"),
) -> dict:
    """Evaluate policy on unseen dev opponents under authentic RunDatabase.gd matchmaking (free subclass choice)."""
    model.eval()
    eval_env = VecReaperShopEnv(
        n_envs=n_games,
        placer=placer,
        opp_bank=dev_bank,
        authentic_rating=start_rating,
        force_symmetric=(start_rating >= 400.0),
        k_per_state=6,
        lns_waves=1,
        repairs_per_wave=4,
        late_placement_round=late_round,
        late_k=late_k,
        late_waves=late_waves,
        late_repairs=late_repairs,
        late_bag_polish=False,
        aux_fights=1,
        alpha_pbrs=0.0,
        forced_subclass_prob=0.0,
        use_v2_encoder=use_v2_encoder,
        base_seed=seed,
    )
    eval_env.rerank_bank = rerank_bank
    if history is not None:
        if n_games != 1:
            raise ValueError("One ladder path per history")
        eval_env.ep_stats[0]["opponent_names"] = list(history[-50:])
    if start_states is not None:
        if len(start_states) != n_games:
            raise ValueError("Missing branch roots")
        for i, root in enumerate(start_states):
            eval_env.restore_round(i, root, reseed=seed + i)
            eval_env.ep_stats[i]["branch_seed"] = seed + i
            if force_subclass is not None:
                eval_env.forced_subclass_idx[i] = eval_env.encoder.subclasses.index(force_subclass)
                if eval_env.encode_env(i)["action_mask"].sum() != 1:
                    raise ValueError("Forced subclass unavailable")
    done_flags = [False] * n_games
    completed: List[dict] = []
    while len(completed) < n_games:
        alive_idx = [i for i in range(n_games) if not done_flags[i]]
        if not alive_idx:
            break
        if capture_roots is not None:
            for i in alive_idx:
                if eval_env.envs[i].special == "subclass":
                    capture_roots.append(eval_env.round_snapshot(i))
        in_shop = list(alive_idx)
        while in_shop:
            obs_list = [eval_env.encode_env(i) for i in in_shop]
            batch = collate_shop_obs(obs_list, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, *_ = model(batch)
            lf = logits.float()
            if temperature <= 1e-4:
                actions = lf.argmax(dim=-1).cpu().tolist()
            else:
                probs = F.softmax(lf / float(temperature), dim=-1)
                actions = torch.multinomial(probs, num_samples=1).squeeze(-1).cpu().tolist()
            still = []
            for ei, act in zip(in_shop, actions):
                if not eval_env.step_shop_action(ei, int(act)):
                    still.append(ei)
            in_shop = still
        rr, comp, _ = eval_env.resolve_combat_batch(alive_idx)
        for ei in alive_idx:
            if rr[ei]["done"]:
                done_flags[ei] = True
        completed.extend(comp)

    if len(completed) != n_games:
        raise RuntimeError("Incomplete evaluation")
    ep = sorted(completed, key=lambda e: e["seed"])
    if force_subclass is not None and any(e["subclass"] != force_subclass for e in ep):
        raise ValueError("Inconsistent subclass execution")
    if episodes is not None:
        episodes.extend(ep)
    def _mv(k: str) -> float:
        vs = [e[k] for e in ep if e.get(k, -1.0) >= 0.0]
        return 100.0 * float(np.mean(vs)) if vs else 0.0

    subs = Counter(e["subclass"] for e in ep)
    sh, sstr = _subclass_entropy(subs)
    f_items = Counter()
    for e in ep:
        for k, v in (e.get("final_item_counts") or {}).items():
            f_items[k] += v
    c_req = sum(e["craft_req"] for e in ep)
    c_sat = sum(e["craft_sat"] for e in ep)
    cont_a = [e["net_rt_cont"] for e in ep]
    stop_a = [e["net_rt_stop10"] for e in ep]
    return {
        "n_games": len(ep),
        "avg_wins": float(np.mean([e["total_wins"] for e in ep])),
        "surv18_pct": 100.0 * float(np.mean([e["survived_18"] for e in ep])),
        "c10_pct": 100.0 * float(np.mean([e["cleared_10"] for e in ep])),
        "w15_pct": 100.0 * float(np.mean([e["wins_15plus"] for e in ep])),
        "net_rt_cont": float(np.mean(cont_a)),
        "net_rt_cont_se": float(np.std(cont_a) / math.sqrt(max(len(ep), 1))),
        "net_rt_stop10": float(np.mean(stop_a)),
        "net_rt_stop10_se": float(np.std(stop_a) / math.sqrt(max(len(ep), 1))),
        "net_rt_oracle10": float(np.mean([e["net_rt_oracle10"] for e in ep])),
        "r1_5_wr": _mv("wr_r1_5"),
        "r6_10_wr": _mv("wr_r6_10"),
        "r11_14_wr": _mv("wr_r11_14"),
        "r15_18_wr": _mv("wr_r15_18"),
        "r10_val": float(np.mean([e["r10_val"] for e in ep if e["r10_val"] > 0] or [0.0])),
        "r16_val": float(np.mean([e["r16_val"] for e in ep if e["r16_val"] > 0] or [0.0])),
        "r10_econ": float(np.mean([e["r10_econ_cnt"] for e in ep])),
        "sells_g": float(np.mean([e["sells"] for e in ep])),
        "rerolls_g": float(np.mean([e["rerolls"] for e in ep])),
        "sub_entropy": sh,
        "sub_str": sstr,
        "top_items": ", ".join(f"{k}:{v}" for k, v in f_items.most_common(6)),
        "craft_pct": 100.0 * c_sat / max(c_req, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=str(ROOT / "output/backpack_v3/buy/checkpoints/buy_reaper_bc.pt"))
    ap.add_argument("--bc-prior", default=str(ROOT / "output/backpack_v3/buy/checkpoints/buy_reaper_bc.pt"))
    ap.add_argument("--out-dir", default=str(ROOT / "output/backpack_v3/buy/checkpoints/ladder_v4"))
    ap.add_argument("--spatial-pol", default=str(ROOT / "output/backpack_v3/checkpoints/spatial_policy_v5_fast.pt"))
    ap.add_argument("--surrogate", default=str(ROOT / "output/backpack_v3/checkpoints/v5_r4_best.pt,output/backpack_v3/checkpoints/v5_r5_best.pt"))
    ap.add_argument("--affinity", default=str(ROOT / "output/backpack_v3/checkpoints/affinity_r5_best.pt"))
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--rounds-per-iter", type=int, default=40)
    ap.add_argument("--total-iters", type=int, default=60)
    ap.add_argument("--start-stage", type=int, default=0)
    ap.add_argument("--aux-fights", type=int, default=8)
    ap.add_argument("--late-round", type=int, default=13)
    ap.add_argument("--late-k", type=int, default=8)
    ap.add_argument("--late-waves", type=int, default=1)
    ap.add_argument("--late-repairs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=9.0e-5)
    ap.add_argument("--ent-coef", type=float, default=0.0025)
    ap.add_argument("--forced-sub-prob", type=float, default=0.25)
    ap.add_argument("--gae-lambda-round", type=float, default=0.98)
    ap.add_argument("--net-rt-coef", type=float, default=0.60)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--eval-games", type=int, default=64)
    ap.add_argument("--seed", type=int, default=41000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    cat = get_catalog_v3()
    pm, pd, _ = load_spatial_policy(Path(args.spatial_pol))
    pol = SpatialPolicyRunner(pm, pd, cat)
    aff = FastAffinityPlacer.from_checkpoint(Path(args.affinity), cat=cat, use_causal_physics=True)
    surr = V5SurrogateScorer.from_checkpoints([Path(p.strip()) for p in args.surrogate.split(",") if p.strip()], cat=cat)
    placer = BatchDirectPlacer(pol, surr, aff, cat=cat, chunk_b=64)

    train_bank = LadderOpponentBank("train")
    dev_bank = LadderOpponentBank("dev")
    encoder = ShopEncoder("Reaper", cat=cat)

    def _load_net(p: Path) -> Tuple[BuyTransformerV1, dict]:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck.get("config", {"d_model": 256, "n_heads": 8, "n_layers": 6})
        net = BuyTransformerV1(
            encoder.cat.n_items, encoder.feat_table,
            d_model=int(cfg["d_model"]), n_heads=int(cfg["n_heads"]),
            n_layers=int(cfg["n_layers"]), d_ff=int(cfg["d_model"]) * 4,
        ).to(device)
        net.load_state_dict(ck["model_state"])
        return net, cfg

    model, cfg = _load_net(Path(args.init))
    stage_anchor = copy.deepcopy(model).to(device)
    stage_anchor.eval()
    bc_prior, _ = _load_net(Path(args.bc_prior))
    bc_prior.eval()

    cur_stage = max(0, min(len(V4_STAGES) - 1, int(args.start_stage)))
    stage_iter = 0
    st0 = V4_STAGES[cur_stage]

    vec_env = VecReaperShopEnv(
        n_envs=args.n_envs,
        placer=placer,
        opp_bank=train_bank,
        authentic_rating=st0["rating"],
        force_symmetric=(st0["rating"] >= 400.0),
        k_per_state=6,
        lns_waves=1,
        repairs_per_wave=4,
        late_placement_round=args.late_round,
        late_k=args.late_k,
        late_waves=args.late_waves,
        late_repairs=args.late_repairs,
        late_bag_polish=False,
        aux_fights=args.aux_fights,
        alpha_pbrs=0.0,
        clear_10_bonus=0.0,
        surv_win_bonus=0.30,
        win_15_bonus=0.0,
        survive_18_bonus=2.0,
        use_wr_reward=True,
        late_wr_bonus=0.35,
        late_wr_start_round=11,
        immortal_18=False,
        forced_subclass_prob=args.forced_sub_prob,
        net_rt_reward_coef=args.net_rt_coef,
        base_seed=args.seed,
    )

    print(
        f"[ladder_v4] Init={Path(args.init).name} | Round-GAE(lam={args.gae_lambda_round}) | "
        f"net_rt_coef={args.net_rt_coef} | forced_sub={args.forced_sub_prob:.2f} | start={st0['name']} (rt={st0['rating']})"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_dia350 = -1e9
    best_m400 = -1e9

    ev0 = eval_authentic_suite(
        model, placer, dev_bank, start_rating=350.0, n_games=args.eval_games,
        late_round=args.late_round, late_k=args.late_k, late_waves=args.late_waves, late_repairs=args.late_repairs,
        seed=95000, device=device,
    )
    print(
        f"[INIT DIA_350] wins={ev0['avg_wins']:5.2f} s18={ev0['surv18_pct']:4.1f}% c10={ev0['c10_pct']:4.1f}% | "
        f"netRt(cont={ev0['net_rt_cont']:+5.2f}, stop10={ev0['net_rt_stop10']:+5.2f}) | "
        f"WR={ev0['r1_5_wr']:4.1f}/{ev0['r6_10_wr']:4.1f}/{ev0['r11_14_wr']:4.1f}/{ev0['r15_18_wr']:4.1f}% | "
        f"v10={ev0['r10_val']:.0f}g ec={ev0['r10_econ']:.1f} H={ev0['sub_entropy']:.2f}"
    )

    for it in range(1, args.total_iters + 1):
        stage_iter += 1
        st_cfg = V4_STAGES[cur_stage]
        prog = float(it - 1) / float(max(args.total_iters - 1, 1))
        cur_lr = args.lr * (1.0 - 0.65 * prog)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        cur_ent = args.ent_coef * (1.0 - 0.55 * prog)
        cur_bc_kl = 0.004 * max(0.0, 1.0 - (it - 1) / 10.0)
        cur_st_kl = (0.035 * max(0.0, 1.0 - (stage_iter - 1) / 5.0)) if cur_stage > 0 else 0.0

        rollout, comp_eps, perf = collect_rollout_round_gae(
            vec_env, model, args.rounds_per_iter, device,
            gamma=1.0, gae_lambda_round=args.gae_lambda_round,
        )
        upd = ppo_update_v2(
            model, stage_anchor, bc_prior, opt, rollout, device,
            minibatch_size=2048, ppo_epochs=2, clip_eps=0.15, target_kl=0.025,
            ent_coef=cur_ent, stage_kl_coef=cur_st_kl, bc_kl_coef=cur_bc_kl,
        )

        n_ep = len(comp_eps)
        avg_w = float(np.mean([e["total_wins"] for e in comp_eps])) if n_ep else 0.0
        s18 = 100.0 * float(np.mean([e["survived_18"] for e in comp_eps])) if n_ep else 0.0
        c10 = 100.0 * float(np.mean([e["cleared_10"] for e in comp_eps])) if n_ep else 0.0
        nrt_c = float(np.mean([e["net_rt_cont"] for e in comp_eps])) if n_ep else 0.0
        nrt_s = float(np.mean([e["net_rt_stop10"] for e in comp_eps])) if n_ep else 0.0
        def _tb(k):
            vs = [e[k] for e in comp_eps if e.get(k, -1.0) >= 0.0]
            return 100.0 * float(np.mean(vs)) if vs else 0.0
        r10v = float(np.mean([e["r10_val"] for e in comp_eps if e["r10_val"] > 0] or [0.0]))
        r16v = float(np.mean([e["r16_val"] for e in comp_eps if e["r16_val"] > 0] or [0.0]))
        econ_c = float(np.mean([e["r10_econ_cnt"] for e in comp_eps])) if n_ep else 0.0
        sell_g = float(np.mean([e["sells"] for e in comp_eps])) if n_ep else 0.0
        c_req = sum(e["craft_req"] for e in comp_eps)
        c_sat = sum(e["craft_sat"] for e in comp_eps)
        free_subs = Counter(e["subclass"] for e in comp_eps if not e.get("was_forced_sub", 0))
        sub_ent, sub_str = _subclass_entropy(free_subs)
        tag = f"{st_cfg['name']} s{stage_iter:02d}"

        print(
            f"[v4 {it:02d}/{args.total_iters} | {tag:16s}] eps={n_ep:3d} w={avg_w:5.2f} s18={s18:4.1f}% c10={c10:4.1f}% "
            f"nRt=({nrt_c:+5.2f}/{nrt_s:+5.2f}) | WR={_tb('wr_r1_5'):4.1f}/{_tb('wr_r6_10'):4.1f}/{_tb('wr_r11_14'):4.1f}/{_tb('wr_r15_18'):4.1f}% | "
            f"v10={r10v:3.0f}g v16={r16v:3.0f}g ec={econ_c:.1f} sl={sell_g:4.1f} | freeH={sub_ent:.2f} {sub_str} | "
            f"cr={c_sat}/{c_req} | kl={upd['approx_kl']:.4f} ent={upd['entropy']:.3f} vl={upd['val_loss']:.2f} | {perf['rounds_per_s']:.1f}r/s"
        )

        row_log = {
            "iter": it, "stage": st_cfg["name"], "stage_idx": cur_stage, "stage_iter": stage_iter,
            "eps": n_ep, "train_wins": avg_w, "train_s18": s18, "train_c10": c10,
            "train_net_rt_cont": nrt_c, "train_net_rt_stop10": nrt_s,
            "r10_val": r10v, "r16_val": r16v, "econ_cnt": econ_c, "sells_g": sell_g,
            "free_sub_ent": sub_ent, **upd, **perf,
        }

        if (it % args.eval_every == 0) or (it == args.total_iters):
            ev_cur = eval_authentic_suite(
                model, placer, dev_bank, start_rating=st_cfg["rating"], n_games=args.eval_games,
                late_round=args.late_round, late_k=args.late_k, late_waves=args.late_waves, late_repairs=args.late_repairs,
                seed=91000 + cur_stage * 100, device=device,
            )
            ev_d350 = ev_cur if abs(st_cfg["rating"] - 350.0) < 1e-3 else eval_authentic_suite(
                model, placer, dev_bank, start_rating=350.0, n_games=args.eval_games,
                late_round=args.late_round, late_k=args.late_k, late_waves=args.late_waves, late_repairs=args.late_repairs,
                seed=95000, device=device,
            )
            ev_m400 = eval_authentic_suite(
                model, placer, dev_bank, start_rating=400.0, n_games=args.eval_games,
                late_round=args.late_round, late_k=args.late_k, late_waves=args.late_waves, late_repairs=args.late_repairs,
                seed=96000, device=device,
            )
            print(
                f"  >>> [DEV {st_cfg['name']}] wins={ev_cur['avg_wins']:5.2f} s18={ev_cur['surv18_pct']:4.1f}% c10={ev_cur['c10_pct']:4.1f}% "
                f"netRt(cont={ev_cur['net_rt_cont']:+5.2f}±{ev_cur['net_rt_cont_se']:.2f}, stop10={ev_cur['net_rt_stop10']:+5.2f}) | "
                f"WR={ev_cur['r1_5_wr']:4.1f}/{ev_cur['r6_10_wr']:4.1f}/{ev_cur['r11_14_wr']:4.1f}/{ev_cur['r15_18_wr']:4.1f}%\n"
                f"  >>> [DEV DIA_350   ] wins={ev_d350['avg_wins']:5.2f} s18={ev_d350['surv18_pct']:4.1f}% c10={ev_d350['c10_pct']:4.1f}% "
                f"netRt(cont={ev_d350['net_rt_cont']:+5.2f}±{ev_d350['net_rt_cont_se']:.2f}, stop10={ev_d350['net_rt_stop10']:+5.2f}) | "
                f"v10={ev_d350['r10_val']:.0f}g v16={ev_d350['r16_val']:.0f}g ec={ev_d350['r10_econ']:.1f} sl={ev_d350['sells_g']:.1f} | "
                f"H={ev_d350['sub_entropy']:.2f} {ev_d350['sub_str']} | top=[{ev_d350['top_items']}]\n"
                f"  >>> [DEV MASTER_400] wins={ev_m400['avg_wins']:5.2f} s18={ev_m400['surv18_pct']:4.1f}% c10={ev_m400['c10_pct']:4.1f}% "
                f"netRt(cont={ev_m400['net_rt_cont']:+5.2f}, stop10={ev_m400['net_rt_stop10']:+5.2f}) | "
                f"WR={ev_m400['r1_5_wr']:4.1f}/{ev_m400['r6_10_wr']:4.1f}/{ev_m400['r11_14_wr']:4.1f}/{ev_m400['r15_18_wr']:4.1f}%"
            )
            row_log["dev_cur"] = ev_cur
            row_log["dev_dia350"] = ev_d350
            row_log["dev_m400"] = ev_m400

            d350_sc = ev_d350["net_rt_cont"]
            if d350_sc > best_dia350:
                best_dia350 = d350_sc
                torch.save(
                    {"model_state": model.state_dict(), "config": cfg, "iter": it, "stage": st_cfg["name"], "score": d350_sc, "dev_dia350": ev_d350, "dev_m400": ev_m400},
                    out_dir / "best_dia350.pt",
                )
            if ev_m400["net_rt_cont"] > best_m400:
                best_m400 = ev_m400["net_rt_cont"]
                torch.save(
                    {"model_state": model.state_dict(), "config": cfg, "iter": it, "stage": st_cfg["name"], "score": best_m400, "dev_dia350": ev_d350, "dev_m400": ev_m400},
                    out_dir / "best_m400.pt",
                )

            if cur_stage < len(V4_STAGES) - 1:
                hit_gate = ev_cur["net_rt_cont"] >= st_cfg["promo_net_rt"]
                hit_max = stage_iter >= st_cfg["max_iters"]
                if hit_gate or hit_max:
                    cur_stage += 1
                    stage_iter = 0
                    nxt_cfg = V4_STAGES[cur_stage]
                    vec_env.authentic_rating = nxt_cfg["rating"]
                    vec_env.force_symmetric = (nxt_cfg["rating"] >= 400.0)
                    stage_anchor = copy.deepcopy(model).to(device)
                    stage_anchor.eval()
                    why = "gate" if hit_gate else "max_iters"
                    print(f"  *** PROMOTED TO {nxt_cfg['name']} (rt={nxt_cfg['rating']}, {why})! Updated Stage-Start KL Anchor. ***")
                    row_log["promoted_to"] = nxt_cfg["name"]

        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(row_log, ensure_ascii=False) + "\n")
        torch.save(
            {"model_state": model.state_dict(), "config": cfg, "iter": it, "stage": V4_STAGES[cur_stage]["name"], "stage_idx": cur_stage},
            out_dir / "latest.pt",
        )


if __name__ == "__main__":
    main()
