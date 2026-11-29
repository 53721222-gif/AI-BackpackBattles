"""Reaper Silver v7: BC warm-start + Dual-Potential PBRS + Annealed BC/R8 Anchor KL."""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from backpack_v2.buy_ppo_data import POOL
from backpack_v2.buy_ppo_v2_checkpoint import restore, save
from backpack_v2.buy_ppo_v3_features import (
    ACTION_V3_DIM as ACTION_DIM,
    ACTION_EXTRA,
    GLOBAL_V3_DIM as GLOBAL_V2_DIM,
    GLOBAL_EXTRA as GLOBAL_V2_EXTRA,
)
from backpack_v2.buy_ppo_v4_features import TOKEN_DIM, TOKEN_EXTRA
from backpack_v2.buy_ppo_v4_metrics import action_audit, metrics as base_metrics
from backpack_v2.buy_ppo_v4_model import BuyingModelV4
from backpack_v2.buy_ppo_v5_data import scenarios
from backpack_v2.buy_ppo_v6_env import SamplingConfigV6, snapshot_weights
from backpack_v2.buy_ppo_v7_env import worker_episode, worker_setup
from backpack_v2.buy_ppo_v7_train import config_at, update
from backpack_v2.human_prior_data import PRIOR_DIR
from backpack_v2.shop_catalog import ShopCatalog

EPISODES = 24576
BATCH = 64
MONITOR_EVERY = 32
MAX_TRAIN_S = 9 * 3600
WORKERS = 6


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    os.replace(temp, path)


def initial_models():
    torch.set_num_threads(1)
    torch.manual_seed(370701)
    source = ROOT / "output/backpack_v2/stage3_3a_v7_m1/bc_init.pt"
    bundle = torch.load(source, map_location="cpu", weights_only=False)
    model = BuyingModelV4()
    model.load_state_dict(bundle["buying_state_dict"])
    model.eval()
    anchor = BuyingModelV4()
    anchor.load_state_dict(bundle["buying_state_dict"])
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    prior_ckpt = PRIOR_DIR / "human_prior_v2.pt"
    assert prior_ckpt.exists(), "Missing calibrated human_prior_v2.pt"
    return (
        model,
        anchor,
        dict(
            source=str(source.relative_to(ROOT)),
            sha256=sha(source),
            prior_ckpt=str(prior_ckpt.relative_to(ROOT)),
            prior_sha256=sha(prior_ckpt),
            parameters=sum(p.numel() for p in model.parameters()),
            optimizer="Fresh Adam; 6-8 critic-only warmup updates with Actor frozen",
        ),
    )


_SUBCLASSES = None


def _subclass_keys() -> set:
    global _SUBCLASSES
    if _SUBCLASSES is None:
        cat = ShopCatalog()
        _SUBCLASSES = {k for k, r in cat.raw.items() if r.get("shop", "").startswith("Reaper>")}
    return _SUBCLASSES


def outcome_metrics(rows):
    result = base_metrics(rows)
    result["terminal_bins"] = dict(
        collections.Counter(
            "alive_after18"
            if r["rounds"] == 18 and r["hearts"] > 0
            else "death10plus"
            if r["wins"] >= 10
            else "death7to9"
            if r["wins"] >= 7
            else "deathbelow7"
            for r in rows
        )
    )
    subs = _subclass_keys()
    sub_counts = collections.Counter()
    for r in rows:
        turns = r.get("turns") or []
        if len(turns) >= 8:
            found = sorted(subs & {e["id"] for e in turns[7]["board"]["items"]})
            sub_counts[found[0] if len(found) == 1 else "none_or_multi"] += 1
    result["r8_subclasses"] = dict(sub_counts)
    result["mean_shaping_total"] = float(np.mean([r.get("shaping_total", 0.0) for r in rows]))
    return result


def metrics(rows):
    return dict(
        outcome_metrics(rows),
        by_loadout={
            str(n): outcome_metrics(part)
            for n in (0, 1)
            if (part := [r for r in rows if r["loadout"] == n])
        },
    )


def collect(pool, cases, model, config, purpose, *, deterministic=False, retain=False):
    weights = snapshot_weights(model)
    futures = {
        pool.submit(worker_episode, (s, weights, config, deterministic, retain, purpose)): s.seed
        for s in cases
    }
    rows = {}
    for future in as_completed(futures):
        result = future.result()
        transitions = result.pop("_transitions", None)
        write(OUT / purpose / f'{result["seed"]}.json', result)
        if result["error"]:
            raise RuntimeError(result["error"])
        check = action_audit(result)
        if check["repeated_switches"] or check["immediate_inverse_pairs"]:
            raise AssertionError("Switch ledger violated by a sampled trajectory")
        if retain:
            result["_transitions"] = transitions
        rows[result["seed"]] = result
    return [rows[s.seed] for s in cases]


def specification(workers: int, transfer: dict) -> dict:
    v6_prot = ROOT / "output/backpack_v2/stage3_3a_v6/protocol.json"
    if not (OUT / "protocol.json").exists():
        shutil.copyfile(v6_prot, OUT / "protocol.json")
    assert (OUT / "protocol.json").read_bytes() == v6_prot.read_bytes()
    previous = json.loads((OUT / "protocol.json").read_text())
    seeds = previous["training_seeds"]
    monitor = previous["monitor_seeds"]
    confirm = previous["confirmation_seeds"]
    assert len(set(seeds)) == EPISODES and not (set(seeds) & set(monitor) or set(seeds) & set(confirm))
    assert sha(ROOT / "native_sim/libgdcore.dylib") == "1593d2fff38360f997799df75710c4b70291a1f95a7f361867a32f455e4791e0"
    deps = [
        "buy_ppo_v4_features.py",
        "buy_ppo_v4_model.py",
        "buy_ppo_v6_env.py",
        "buy_ppo_v6_train.py",
        "buy_ppo_v7_env.py",
        "buy_ppo_v7_train.py",
        "human_prior_model.py",
        "live_shop_v5.py",
    ]
    return dict(
        episodes=EPISODES,
        batch=BATCH,
        workers=workers,
        monitor_every_episodes=MONITOR_EVERY * BATCH,
        monitor_seeds=monitor,
        training_seeds=seeds,
        schema=dict(
            global_dim=GLOBAL_V2_DIM,
            action_dim=ACTION_DIM,
            new_globals=GLOBAL_V2_EXTRA,
            new_actions=ACTION_EXTRA,
            widths=[256, 128],
            token_dim=TOKEN_DIM,
            attention_dim=64,
            attention_heads=4,
            architecture="cross_inventory_v4",
        ),
        transfer=transfer,
        ppo_start=asdict(config_at(1, EPISODES // BATCH)),
        ppo_end=asdict(config_at(EPISODES // BATCH, EPISODES // BATCH)),
        placement_s=0.35,
        late_placement_s=0.6,
        critic_only_updates=6,
        token_schema=TOKEN_EXTRA,
        kernel_sha256=sha(ROOT / "native_sim/libgdcore.dylib"),
        pool_sha256=sha(POOL / "tier-2.json"),
        protocol_sha256=sha(OUT / "protocol.json"),
        source_sha={f"backpack_v2/{n}": sha(ROOT / "backpack_v2" / n) for n in deps},
        runner_sha256=sha(__file__),
        loadout_protocol=dict(
            monitor=previous["monitor_loadouts"],
            confirmation=previous["confirmation_loadouts"],
            training="independent fixed 50/50 stream",
        ),
        selection="Fixed monitor, 2-second placement: most R18 alive, then mean real wins, then R14-18 win rate; ties retain earlier. No confirmation selection.",
        max_training_seconds=MAX_TRAIN_S,
        monitor_placement_s=2.0,
        promotion_gate="Fixed Silver 24 seeds/loadouts: >=13 complete R18 alive",
        curriculum=dict(tier=2, character="Reaper", minimum_confirmation=24, required_r18_alive=13),
        placement_feedback=False,
    )


def train(resume: bool = False) -> None:
    if (OUT / "training-complete.json").exists():
        raise FileExistsError("Training already complete")
    if not resume and (OUT / "train-spec.json").exists():
        raise FileExistsError("Use resume; never overwrite a run")
    torch.set_num_threads(1)
    random.seed(370303)
    rng = np.random.default_rng(370304)
    model, anchor, transfer = initial_models()
    optimizer = torch.optim.Adam(model.parameters(), lr=4e-5)
    spec = specification(WORKERS, transfer)
    if resume:
        saved = json.loads((OUT / "train-spec.json").read_text())
        assert saved == json.loads(json.dumps(spec)), "Training protocol or source changed"
    else:
        write(OUT / "train-spec.json", spec)
    spec_sha = sha(OUT / "train-spec.json")
    start = time.monotonic()
    prior_elapsed = 0.0
    done = 0
    uid = 0
    curve = []
    warmup = dict(target=6, done=False, blocked=False, rows=[], warnings=[])

    if resume:
        latest = json.loads((OUT / "latest.json").read_text())
        path = OUT / latest["checkpoint"]
        assert sha(path) == latest["sha256"]
        meta = restore(path, model, optimizer, rng)
        assert meta["spec_sha"] == spec_sha
        done = meta["episodes"]
        uid = meta["update"]
        prior_elapsed = meta["elapsed_s"]
        warmup = meta["warmup_state"]
        if (OUT / "learning-curve.jsonl").exists():
            curve = [
                json.loads(l)
                for l in (OUT / "learning-curve.jsonl").read_text().splitlines()
                if json.loads(l)["update"] <= uid
            ]
        print("resumed", done, flush=True)
    else:
        meta = dict(update=0, episodes=0, elapsed_s=0.0, spec_sha=spec_sha, warmup_state=warmup)
        path = OUT / "checkpoints/update-000.pt"
        save(path, model, optimizer, rng, meta)
        write(OUT / "latest.json", dict(checkpoint=str(path.relative_to(OUT)), sha256=sha(path)))

    monitor = json.loads((OUT / "monitor.json").read_text()) if (OUT / "monitor.json").exists() else []
    monitor = [m for m in monitor if m["update"] <= uid]
    train_cases = scenarios(spec["training_seeds"], "training")
    monitor_cases = scenarios(
        spec["monitor_seeds"], "monitor", panel_size=16, loadouts=spec["loadout_protocol"]["monitor"]
    )
    context = multiprocessing.get_context("spawn")

    def checked(pool, current):
        nonlocal monitor
        rows = collect(
            pool, monitor_cases, model, SamplingConfigV6("evaluation", 2.0), f"monitor/update-{current:03}", deterministic=True
        )
        m = dict(update=current, episodes=current * BATCH, **metrics(rows))
        monitor = [x for x in monitor if x["update"] != current] + [m]
        monitor.sort(key=lambda x: x["update"])
        write(OUT / "monitor.json", monitor)
        best = max(monitor, key=lambda x: (x["r18_survived"], x["mean_wins"], x["late_win_rate"] or 0.0))
        write(
            OUT / "selection.json",
            dict(
                update=best["update"],
                episodes=best["episodes"],
                monitor_mean_wins=best["mean_wins"],
                monitor_r18_survived=best["r18_survived"],
                checkpoint=f"checkpoints/update-{best['update']:03}.pt",
                confirmation_used=False,
            ),
        )
        print("monitor", current, json.dumps(m), flush=True)

    current = uid
    prior_ckpt_str = str(PRIOR_DIR / "human_prior_v2.pt")
    with ProcessPoolExecutor(
        max_workers=WORKERS,
        mp_context=context,
        initializer=worker_setup,
        initargs=(1, None, prior_ckpt_str),
    ) as pool:
        if uid % MONITOR_EVERY == 0 and not any(m["update"] == uid for m in monitor):
            checked(pool, uid)
        for batch_start in range(done, EPISODES, BATCH):
            current = batch_start // BATCH + 1
            batch_start_time = time.monotonic()
            rows = collect(
                pool,
                train_cases[batch_start : batch_start + BATCH],
                model,
                SamplingConfigV6(),
                "training",
                retain=True,
            )
            config = config_at(current, EPISODES // BATCH)
            for group in optimizer.param_groups:
                group["lr"] = config.learning_rate
            critic_only = not warmup["done"]
            actor_before = (
                {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith("actor")}
                if critic_only
                else None
            )
            loss = update(
                model,
                optimizer,
                [r.pop("_transitions") for r in rows],
                config,
                rng,
                critic_only=critic_only,
                anchor_model=anchor,
            )
            if critic_only:
                max_error = max(
                    float((p - actor_before[n]).detach().abs().max())
                    for n, p in model.named_parameters()
                    if n in actor_before
                )
                assert max_error == 0.0, "Warm-up changed Actor"
                assert not any(
                    optimizer.state.get(p) for n, p in model.named_parameters() if n.startswith("actor")
                ), "Warm-up created Actor optimizer moments"
                warmup["rows"].append(dict(update=current, actor_max_error=max_error, optimizer=loss))
                if current >= warmup["target"]:
                    ev = [r["optimizer"]["after"]["explained_variance"] for r in warmup["rows"][-2:]]
                    ready = all(x is not None and x > 0 for x in ev) and abs(ev[0] - ev[1]) <= 0.15
                    if ready:
                        warmup["done"] = True
                    elif warmup["target"] == 6:
                        warmup["target"] = 8
                        warmup["warnings"].append(
                            dict(update=current, last_two_ev=ev, action="Extend critic-only warm-up to 8")
                        )
                    else:
                        warmup["blocked"] = True
                        warmup["warnings"].append(
                            dict(update=current, last_two_ev=ev, action="Stop before joint Actor update")
                        )
            m = dict(
                update=current,
                episodes=batch_start + BATCH,
                elapsed_s=prior_elapsed + time.monotonic() - start,
                batch_wall_s=time.monotonic() - batch_start_time,
                entropy_coef=config.entropy_coef,
                learning_rate=config.learning_rate,
                alpha_shape=config.alpha_shape,
                beta_bc=config.beta_bc,
                beta_r8=config.beta_r8,
                **metrics(rows),
                optimizer=loss,
            )
            path = OUT / f"checkpoints/update-{current:03}.pt"
            save(
                path,
                model,
                optimizer,
                rng,
                dict(
                    update=current,
                    episodes=batch_start + BATCH,
                    elapsed_s=m["elapsed_s"],
                    spec_sha=spec_sha,
                    curve=m,
                    warmup_state=warmup,
                ),
            )
            write(OUT / "latest.json", dict(checkpoint=str(path.relative_to(OUT)), sha256=sha(path)))
            write(OUT / "warmup.json", warmup)
            curve = [x for x in curve if x["update"] != current] + [m]
            temp = OUT / "learning-curve.jsonl.tmp"
            temp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in curve))
            os.replace(temp, OUT / "learning-curve.jsonl")
            print(
                "train",
                current,
                "games",
                m["episodes"],
                "wins",
                round(m["mean_wins"], 3),
                "r18",
                m["r18_survived"],
                "f2/3+",
                f"{m['fusion_two']}/{m['fusion_three_plus']}",
                "r8",
                m["r8_subclasses"],
                "kl_bc/r8",
                f"{loss['kl_bc']:.4f}/{loss['kl_r8']:.4f}",
                "sec",
                round(m["batch_wall_s"], 1),
                flush=True,
            )
            if warmup["blocked"]:
                raise RuntimeError("Warm-up guard failed after 8 critic-only batches")
            if current % MONITOR_EVERY == 0:
                checked(pool, current)
            if prior_elapsed + time.monotonic() - start >= MAX_TRAIN_S:
                if current % MONITOR_EVERY:
                    checked(pool, current)
                break
    selected = json.loads((OUT / "selection.json").read_text())
    write(
        OUT / "training-complete.json",
        dict(
            episodes=current * BATCH,
            updates=current,
            planned_episodes=EPISODES,
            wall_limit_s=MAX_TRAIN_S,
            active_elapsed_s=prior_elapsed + time.monotonic() - start,
            selected=selected,
            warmup_updates=len(warmup["rows"]),
            placement_feedback=False,
        ),
    )


def evaluate() -> None:
    protocol = json.loads((OUT / "protocol.json").read_text())
    if not (OUT / "training-complete.json").exists():
        raise RuntimeError("Complete/freeze training before confirmation")
    if (OUT / "confirmation").exists():
        raise FileExistsError("Preserve already-opened confirmation")
    selection = json.loads((OUT / "selection.json").read_text())
    selected_path = OUT / selection["checkpoint"]
    model = BuyingModelV4()
    model.load_state_dict(torch.load(selected_path, map_location="cpu", weights_only=False)["buying_state_dict"])
    model.eval()
    torch.set_num_threads(1)
    cases = scenarios(
        protocol["confirmation_seeds"], "confirmation", 16, protocol["confirmation_loadouts"]
    )
    assert [s.to_record() for s in cases] == protocol["confirmation_scenarios"]
    record = dict(
        checkpoint=str(selected_path.relative_to(ROOT)),
        checkpoint_sha256=sha(selected_path),
        seeds=protocol["confirmation_seeds"],
        loadouts=protocol["confirmation_loadouts"],
        protocol_sha256=sha(OUT / "protocol.json"),
        placement_s=2.0,
        native_threads=2,
        torch_threads=1,
        workers=3,
        live_deferred=True,
        deterministic=True,
        training=False,
    )
    write(OUT / "confirmation-protocol.json", record)
    context = multiprocessing.get_context("spawn")
    start = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=3, mp_context=context, initializer=worker_setup, initargs=(2,)
    ) as pool:
        rows = collect(pool, cases, model, SamplingConfigV6("evaluation", 2.0), "confirmation", deterministic=True)
    summary = dict(**metrics(rows), wall_s=time.monotonic() - start)
    write(OUT / "confirmation-summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["train", "resume", "evaluate"])
    args = parser.parse_args()
    if args.phase == "evaluate":
        evaluate()
    else:
        train(args.phase == "resume")
