"""M3+ wall-clock-budgeted BuyV2 training with deterministic round-boundary resume."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from itertools import zip_longest

import numpy as np
import torch
from torch.nn import functional as F

from backpack_v3.buy import BUY_CKPT_DIR
from backpack_v3.buy.audit_ladder import BANK
from backpack_v3.buy.eval_ranked import runtime, load_policy
from backpack_v3.buy.paired_r8 import collect_pairs, update_choice
from backpack_v3.buy.train_ladder_v2 import ppo_update_v2
from backpack_v3.buy.train_ladder_v4 import (
    collect_rollout_round_gae,
    eval_authentic_suite,
)
from backpack_v3.buy.vec_env import LadderOpponentBank, VecReaperShopEnv

DEVICE = torch.device("cuda")
OBS = (
    "global_x",
    "offer_ids",
    "offer_meta",
    "owned_ids",
    "owned_meta",
    "craft_fused_ids",
    "craft_center_ids",
    "craft_meta",
    "pad_mask",
    "action_mask",
    "subclass_idx",
)


def atomic_save(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def env_state(env):
    return dict(
        roots=[env.round_snapshot(i) for i in range(env.n_envs)],
        rng=env.rng.getstate(),
        counter=env._seed_counter,
    )


def restore_env(env, data):
    if len(data["roots"]) != env.n_envs:
        raise ValueError("Environment count changed")
    for i, root in enumerate(data["roots"]):
        env.restore_round(i, root)
    env.rng.setstate(data["rng"])
    env._seed_counter = data["counter"]


def advantage_stats(batch):
    """Post-choice only. Never group the R8 choice by its future label."""
    adv = batch["adv"]
    norm = (adv - adv.mean()) / adv.std().clamp_min(1e-6)
    eligible = batch["global_x"][:, :18].argmax(dim=1) >= 8
    sub = batch["subclass_idx"]
    stats = {}
    for idx in sub[eligible].unique().tolist():
        if idx < 0:
            continue
        selected = eligible & (sub == idx)
        stats[str(idx)] = {
            "actions": int(selected.sum()),
            "mean_adv": float(adv[selected].mean()),
            "positive_before": float((adv[selected] > 0).float().mean()),
            "positive_after": float((norm[selected] > 0).float().mean()),
            "value_mae": float(
                (batch["ret"][selected] - batch["old_val"][selected]).abs().mean()
            ),
        }
    return stats


def check_rollout(model, batch):
    if not batch["action_mask"].gather(1, batch["action"][:, None]).all():
        raise RuntimeError("Illegal action in rollout")
    idx = torch.arange(min(128, len(batch["action"])))
    obs = {k: batch[k][idx].to(DEVICE) for k in OBS}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(obs)[0].float()
    logp = (
        logits.log_softmax(-1)
        .gather(1, batch["action"][idx, None].to(DEVICE))
        .cpu()
        .flatten()
    )
    change = (logp - batch["old_logp"][idx]).abs().mean().item()
    if not math.isfinite(change) or change > 0.05:
        raise RuntimeError(f"Policy replay mismatch {change}")
    return change


def calibrate(net, batch, optimizer, epochs=1):
    # BC's value output represented remaining wins. Fit the new scale on complete
    # returns without updating the actor or assigning value to truncated episodes.
    complete = batch["fw_mask"].bool().nonzero().flatten()
    if not len(complete):
        raise ValueError("Calibration needs completed games")
    net.eval()
    losses = []
    for _ in range(epochs):
        for ix in complete[torch.randperm(len(complete))].split(512):
            obs = {k: batch[k][ix].to(DEVICE) for k in OBS}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                value = net(obs)[1].float()
            loss = F.smooth_l1_loss(value, batch["ret"][ix].to(DEVICE))
            net.zero_grad(set_to_none=True)
            loss.backward(inputs=list(net.value_head.parameters()))
            optimizer.step()
            losses.append(loss.item())
    return float(np.mean(losses))


def calibrate_sales(net, prior, placer, train, seed, games):
    """Fit one shared initial sell bias using only real training-pool returns."""
    original = net.head_sell[-1].bias.detach().clone()
    trials = []
    for offset in (0.0, -2.0, -4.0, -6.0):
        with torch.no_grad():
            net.head_sell[-1].bias.copy_(original + offset)
        result = eval_authentic_suite(
            net,
            placer,
            train,
            start_rating=350,
            n_games=games,
            seed=seed,
            use_v2_encoder=True,
            late_round=99,
        )
        trials.append(
            dict(
                offset=offset,
                net=result["net_rt_cont"],
                wins=result["avg_wins"],
                sells=result["sells_g"],
            )
        )
    chosen = max(trials, key=lambda trial: trial["net"])
    with torch.no_grad():
        net.head_sell[-1].bias.copy_(original + chosen["offset"])
        prior.head_sell[-1].bias.copy_(net.head_sell[-1].bias)
    return dict(trials=trials, chosen=chosen)


def run(a):
    start = time.monotonic()
    torch.set_num_threads(2)
    if (
        a.calibration_games < 0
        or a.iterations < 0
        or a.branch_envs < 0
        or a.paired_r8 < 0
        or (a.paired_r8 and a.branch_envs)
        or a.train_chunk < 1
        or not 0 < a.hours <= 12
        or min(a.n_envs, a.eval_games, a.eval_every, a.rounds) < 1
    ):
        raise ValueError("Invalid time or batch settings")
    deadline = start + a.hours * 3600
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    latest = out / "latest.pt"
    if latest.exists() != a.resume:
        raise ValueError(
            "Use --resume for an existing run, or select a fresh directory"
        )
    cfg = {
        k: str(v)
        for k, v in vars(a).items()
        if k not in ("resume", "hours", "iterations", "out")
    }
    cfg["bank"] = hashlib.sha256((BANK / "manifest.json").read_bytes()).hexdigest()
    cfg["init_hash"] = hashlib.sha256(a.init.read_bytes()).hexdigest()
    # The DEV placer keeps the original chunking and RNG order.
    placer = runtime(max_batch=max(64, a.train_chunk))
    train = LadderOpponentBank("train", BANK)
    dev = LadderOpponentBank("dev", BANK)
    net, v2 = load_policy(a.init)
    if not v2:
        raise ValueError("Expected BuyV2")
    prior, _ = load_policy(a.init)
    prior.requires_grad_(False)
    source = torch.load(a.init, weights_only=False, map_location="cpu")
    ranked_init = "experiment" in source
    if ranked_init:
        if a.calibration_games or source["experiment"]["bank"] != cfg["bank"]:
            raise ValueError("Ranked warm start requires the same bank and --calibration-games 0")
        print("Ranked warm start", a.init, source["iter"], cfg["init_hash"], flush=True)
    header = {k: source[k] for k in ("arch", "config", "proto_embs", "proto_sub_ids")}
    env_args = dict(
        placer=placer,
        opp_bank=train,
        authentic_rating=350,
        terminal_only=True,
        use_v2_encoder=True,
        aux_fights=1,
        alpha_pbrs=0,
        late_placement_round=a.late_round,
        late_k=8,
        late_waves=1,
        late_repairs=6,
        late_bag_polish=False,
    )
    env = VecReaperShopEnv(a.n_envs, base_seed=a.seed, **env_args)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    critic_opt = torch.optim.AdamW(net.value_head.parameters(), lr=0.0005)
    it, best, elapsed = 0, -math.inf, 0
    eval_cost, step_cost = 0, 0
    if a.resume:
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        ck["experiment"].setdefault("calibration_games", "0")
        ck["experiment"].setdefault("train_chunk", "64")
        ck["experiment"].setdefault("paired_r8", "0")
        if ck["experiment"] != cfg:
            raise ValueError("Resume configuration differs")
        net.load_state_dict(ck["model_state"])
        with torch.no_grad():
            prior.head_sell[-1].bias.copy_(
                ck.get("prior_sell_bias", prior.head_sell[-1].bias)
            )
        opt.load_state_dict(ck["optimizer"])
        critic_opt.load_state_dict(ck["critic_optimizer"])
        restore_env(env, ck["env"])
        random.setstate(ck["random"])
        np.random.set_state(ck["numpy"])
        torch.set_rng_state(ck["torch"])
        torch.cuda.set_rng_state(ck["cuda"])
        it, best, elapsed = ck["iter"], ck["best"], ck["elapsed"]
        step_cost, eval_cost = ck["costs"]
        del ck
    else:
        if a.calibration_games:
            trial = calibrate_sales(
                net, prior, placer, train, a.seed + 3000000, a.calibration_games
            )
            (out / "calibration.json").write_text(json.dumps(trial, indent=2))
            print("sell calibration", trial, flush=True)
        if not ranked_init:
            net.value_head[-1].reset_parameters()
            warm, eps, _ = collect_rollout_round_gae(
                env, net, 18, DEVICE, gae_lambda_round=1
            )
            print("calibration", len(eps), calibrate(net, warm, critic_opt, 2), flush=True)
            del warm
    placer.chunk_b = a.train_chunk
    limit = it + a.iterations if a.iterations else math.inf
    while (
        it < limit and time.monotonic() + 1.3 * (step_cost + eval_cost) + 30 < deadline
    ):
        begin = time.monotonic()
        it += 1
        roots = []
        paired_roots = []

        def capture(v):
            for i, e in enumerate(v.envs):
                if a.paired_r8 and e.progress.round == 8 and e.special == "subclass":
                    state = v.round_snapshot(i)
                    del state["shop"]["rng_state"]
                    paired_roots.append(state)
                if a.branch_envs and e.progress.round in (8, 12, 14):
                    roots.append((e.progress.round, v.round_snapshot(i), e.seed))

        batch, episodes, perf = collect_rollout_round_gae(
            env, net, a.rounds, DEVICE,
            on_round=capture if a.branch_envs or a.paired_r8 else None,
        )
        replay_error = check_rollout(net, batch)
        choice = None
        if paired_roots:
            # Sample without inspecting survival or returns beyond R8. Both
            # batches must use the same policy snapshot before the PPO update.
            rng = random.Random(f"roots:{a.seed}:{it}")
            picked = rng.sample(paired_roots, min(a.paired_r8, len(paired_roots)))
            post, choice, metrics = collect_pairs(
                picked, env_args, net, DEVICE, rng.getrandbits(46)
            )
            perf.update(metrics, r8_replay_error=check_rollout(net, post))
            batch = {k: torch.cat((v, post[k])) for k, v in batch.items()}
            del post
        paired_roots.clear()
        update = ppo_update_v2(
            net,
            None,
            prior,
            opt,
            batch,
            DEVICE,
            minibatch_size=512,
            ppo_epochs=2,
            clip_eps=0.15,
            target_kl=0.025,
            ent_coef=0.0025,
            stage_kl_coef=0,
            bc_kl_coef=0.01,
            aux_wr_coef=0.10,
        )
        if not all(math.isfinite(v) for v in update.values()):
            raise FloatingPointError(update)
        if choice is not None:
            perf["r8_choice_loss"] = update_choice(net, opt, choice)
            del choice
        row = dict(
            iter=it,
            replay_error=replay_error,
            post_r8=advantage_stats(batch),
            **perf,
            **update,
            finished=len(episodes),
            train_net=float(np.mean([e["net_rt_cont"] for e in episodes]))
            if episodes
            else None,
        )
        del batch
        if roots:
            # Fresh rollouts are used only for value regression. No saved action enters PPO.
            random.shuffle(roots)
            strata = [[v for v in roots if v[0] == r] for r in (14, 12, 8)]
            selected = [v for group in zip_longest(*strata) for v in group if v][
                : a.branch_envs
            ]
            branch = VecReaperShopEnv(
                len(selected), base_seed=a.seed + 1000000 + it, **env_args
            )
            for i, (_, state, _) in enumerate(selected):
                branch.restore_round(i, state, reseed=random.getrandbits(62))
                branch.ep_stats[i]["branch_seed"] = random.getrandbits(62)
            # Keep correlated continuations separate from main-policy late rounds.
            # reset() clears branch_seed when a lane starts a new game.
            late_by_root = [0] * len(selected)

            def count_branch_rounds(v):
                for i, e in enumerate(v.envs):
                    if "branch_seed" in v.ep_stats[i] and e.progress.round >= 13:
                        late_by_root[i] += 1

            aux, _, aux_perf = collect_rollout_round_gae(
                branch, net, 11, DEVICE, gae_lambda_round=1,
                on_round=count_branch_rounds,
            )
            # A short branch may have reset before the last vector step.
            # Never count its subsequent fresh games as late continuations.
            aux["fw_mask"] *= aux["first_episode"]
            row["aux_value"] = calibrate(net, aux, critic_opt)
            row["branch_roots"] = len(selected)
            row["branch_rounds"] = [r for r, _, _ in selected]
            row["branch_source_seeds"] = [s for _, _, s in selected]
            row["branch_late_by_root"] = late_by_root
            row["branch_late_rounds"] = sum(late_by_root)
            row["branch_rollout_s"] = aux_perf["wall_s"]
            del aux, branch
        step_cost = max(step_cost, time.monotonic() - begin)
        if (
            it == 1
            or it % a.eval_every == 0
            or it == limit
            or time.monotonic() + 2.6 * (step_cost + eval_cost) + 60 >= deadline
        ):
            t = time.monotonic()
            records = []
            placer.chunk_b = 64
            try:
                stats = eval_authentic_suite(
                    net,
                    placer,
                    dev,
                    start_rating=350,
                    seed=95100,
                    n_games=a.eval_games,
                    late_round=99,
                    episodes=records,
                    use_v2_encoder=True,
                )
            finally:
                placer.chunk_b = a.train_chunk
            eval_cost = max(eval_cost, time.monotonic() - t)
            row["dev"] = stats
            row["reach12"] = sum(r["rounds_played"] >= 12 for r in records) / len(
                records
            )
            (out / f"dev_{it:05}.json").write_text(json.dumps(records), encoding="utf8")
            if stats["net_rt_cont"] > best:
                best = stats["net_rt_cont"]
                atomic_save(
                    dict(
                        header,
                        model_state=net.state_dict(),
                        iter=it,
                        dev=stats,
                        experiment=cfg,
                    ),
                    out / "best.pt",
                )
        row.update(peak_mb=torch.cuda.max_memory_allocated() / 2**20, best=best)
        atomic_save(
            dict(
                header,
                model_state=net.state_dict(),
                optimizer=opt.state_dict(),
                critic_optimizer=critic_opt.state_dict(),
                iter=it,
                best=best,
                prior_sell_bias=prior.head_sell[-1].bias.detach().cpu(),
                elapsed=elapsed + time.monotonic() - start,
                env=env_state(env),
                experiment=cfg,
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(),
                random=random.getstate(),
                numpy=np.random.get_state(),
                costs=(step_cost, eval_cost),
            ),
            latest,
        )
        row.update(
            iter_seconds=time.monotonic() - begin,
            elapsed=elapsed + time.monotonic() - start,
        )
        row["late_rounds_per_hour"] = 3600 * row["late_rounds"] / row["iter_seconds"]
        with (out / "iterations.jsonl").open("a", encoding="utf8") as log:
            log.write(json.dumps(row, allow_nan=False) + "\n")
        print(
            it,
            row["iter_seconds"],
            row["train_net"],
            row.get("dev", {}).get("net_rt_cont"),
            best,
            flush=True,
        )
    if not latest.exists():
        raise RuntimeError("Budget expired before first checkpoint")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=Path, default=BUY_CKPT_DIR / "reaper_bc_m2.pt")
    ap.add_argument("--out", type=Path, default=BUY_CKPT_DIR / "ranked_m3")
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=32)
    ap.add_argument("--eval-games", type=int, default=96)
    ap.add_argument("--eval-every", type=int, default=6)
    ap.add_argument("--late-round", type=int, default=13)
    ap.add_argument("--train-chunk", type=int, default=64)
    ap.add_argument("--hours", type=float, default=10)
    ap.add_argument("--iterations", type=int, default=0)
    ap.add_argument("--seed", type=int, default=51100)
    ap.add_argument("--lr", type=float, default=0.00009)
    ap.add_argument("--branch-envs", type=int, default=0)
    ap.add_argument("--paired-r8", type=int, default=0,
                    help="Train all legal continuations per sampled R8 root")
    ap.add_argument("--calibration-games", type=int, default=24)
    ap.add_argument("--resume", action="store_true")
    run(ap.parse_args())
