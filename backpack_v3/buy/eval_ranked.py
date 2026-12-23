"""Reproducible DEV evaluation. Independent shop, matchmaking and combat streams."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from backpack_v3 import NATIVE_RUNTIME_DIR, OUTPUT_V3_DIR
from backpack_v3.affinity_placer import FastAffinityPlacer
from backpack_v3.batch_direct import BatchDirectPlacer
from backpack_v3.buy import BUY_CKPT_DIR, BUY_OUT_DIR
from backpack_v3.buy.audit_ladder import BANK
from backpack_v3.buy.buy_model import ShopEncoder
from backpack_v3.buy.buy_model_v2 import BuyTransformerV2, ShopEncoderV2
from backpack_v3.buy.eval_v3_final import load_buy_model
from backpack_v3.buy.train_ladder_v4 import eval_authentic_suite
from backpack_v3.buy.vec_env import LadderOpponentBank
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.model import V5SurrogateScorer
from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy


def runtime(*, max_batch=64):
    torch.set_num_threads(2)
    manifest = json.loads((NATIVE_RUNTIME_DIR / "manifest.json").read_bytes())
    if (manifest["game_version"], manifest["release_version"]) != ("1.1.10", "0.7.8"):
        raise RuntimeError("Wrong simulator version")
    ck = OUTPUT_V3_DIR / "checkpoints"
    cat = get_catalog_v3()
    pm, pd, _ = load_spatial_policy(ck / "spatial_policy_v5_fast.pt")
    pol = SpatialPolicyRunner(pm, pd, cat, max_batch=max_batch)
    aff = FastAffinityPlacer.from_checkpoint(
        ck / "affinity_r5_best.pt", cat=cat, use_causal_physics=True
    )
    surr = V5SurrogateScorer.from_checkpoints(
        [ck / f"v5_r{i}_best.pt" for i in (4, 5)], cat=cat
    )
    return BatchDirectPlacer(pol, surr, aff, cat=cat, chunk_b=64)


def load_policy(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("arch") != "BuyTransformerV2":
        return load_buy_model(path, ShopEncoder("Reaper"), torch.device(device)), False
    enc = ShopEncoderV2("Reaper")
    cfg = {k: v for k, v in ck["config"].items() if k not in ("character", "num_items")}
    net = BuyTransformerV2(
        enc.cat.n_items,
        enc.feat_table,
        ck["proto_embs"],
        ck["proto_sub_ids"],
        d_ff=4 * cfg["d_model"],
        **cfg,
    )
    net.load_state_dict(ck["model_state"])
    return net.to(device).eval(), True


def paired(a, b):
    if [e["seed"] for e in a] != [e["seed"] for e in b]:
        raise ValueError("Unpaired runs")
    delta = np.array([y["net_rt_cont"] - x["net_rt_cont"] for x, y in zip(a, b)])
    means = np.random.default_rng(41).choice(delta, (10000, len(a))).mean(1)
    return {
        "delta": float(delta.mean()),
        "seed_bootstrap_ci95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def cluster_ci(means, seed):
    estimates = np.array(means, dtype=float)
    if len(means) < 2 or not np.isfinite(estimates).all():
        raise ValueError("Need multiple complete evaluation batches")
    samples = np.random.default_rng(seed).choice(estimates, (10000, len(means))).mean(1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def fixed_test(a):
    """Commit exactly one candidate and a fixed number of equal-size batches."""
    if len(a.models) != 1 or a.batch <= 0 or a.games % a.batch or a.games < 2 * a.batch:
        raise ValueError("Pre-register a single model and complete, equal batches")
    if a.out.exists():
        raise FileExistsError(a.out)
    test = LadderOpponentBank("test", BANK)
    train = LadderOpponentBank("train", BANK) if a.online else None
    plan = dict(
        bank=hashlib.sha256((BANK / "test.json").read_bytes()).hexdigest(),
        candidate=hashlib.sha256(a.models[0].read_bytes()).hexdigest(),
        rating=350,
        seed=a.seed,
        games=a.games,
        batch=a.batch,
        online=a.online,
    )
    archive = BANK / ("sealed_" + plan["bank"])
    archive.mkdir(exist_ok=True)
    spec = archive / "protocol.json"
    if spec.exists():
        if json.loads(spec.read_bytes()) != plan or (archive / "complete").exists():
            raise RuntimeError("Test bank already committed")
    else:
        with spec.open("x") as f:
            json.dump(plan, f)
    net, v2 = load_policy(a.models[0])
    placer = runtime()
    deadline = time.monotonic() + 10 * 3600
    cost = 60
    means = []
    for pos in range(0, a.games, a.batch):
        file = archive / f"batch_{pos}.json"
        if not file.exists():
            t = time.monotonic()
            if t + cost * 1.5 >= deadline:
                print("Paused at batch boundary. Resume with identical arguments.")
                return
            records = []
            eval_authentic_suite(
                net,
                placer,
                test,
                start_rating=350,
                n_games=a.batch,
                seed=a.seed + pos,
                episodes=records,
                rerank_bank=train,
                late_round=99,
                use_v2_encoder=v2,
            )
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(records), encoding="utf8")
            tmp.replace(file)
            cost = max(cost, time.monotonic() - t)
        rows = json.loads(file.read_bytes())
        if [r["seed"] for r in rows] != list(
            range(a.seed + pos + 1, a.seed + pos + a.batch + 1)
        ):
            raise ValueError("Incomplete or mismatched test batch")
        means.append(float(np.mean([r["net_rt_cont"] for r in rows])))
    interval = cluster_ci(means, a.seed)
    result = dict(
        protocol=plan,
        net=float(np.mean(means)),
        ci95=interval,
        fixed_score_passed=interval[0] > 0,
    )
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
    (archive / "complete").touch()
    print(result)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=96)
    ap.add_argument("--seed", type=int, default=95100)
    ap.add_argument("--online", action="store_true")
    ap.add_argument("--sealed", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", type=Path, default=BUY_OUT_DIR / "m2_fast.json")
    ap.add_argument(
        "--models",
        nargs="+",
        type=Path,
        default=[
            BUY_CKPT_DIR / "ladder_v2/best_master_plus.pt",
            BUY_CKPT_DIR / "ladder_v3/phase2/best_surv18_master.pt",
        ],
    )
    a = ap.parse_args()
    if a.sealed:
        return fixed_test(a)
    placer = runtime()
    dev = LadderOpponentBank("dev", BANK)
    train = LadderOpponentBank("train", BANK) if a.online else None
    result = {
        "split": "dev",
        "seed": a.seed,
        "rating": 350,
        "online": a.online,
        "manifest_sha256": hashlib.sha256(
            (BANK / "manifest.json").read_bytes()
        ).hexdigest(),
        "models": [],
    }
    for path in a.models:
        start = time.monotonic()
        net, v2 = load_policy(path)
        rows = []
        stats = eval_authentic_suite(
            net,
            placer,
            dev,
            start_rating=350,
            n_games=a.games,
            seed=a.seed,
            episodes=rows,
            use_v2_encoder=v2,
            rerank_bank=train,
            late_round=99,
        )
        stats["seconds"] = time.monotonic() - start
        stats["reach12"] = sum(r["rounds_played"] >= 12 for r in rows) / len(rows)
        print(path, stats, flush=True)
        item = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "stats": stats,
            "episodes": rows,
        }
        if result["models"]:
            item["vs_first"] = paired(result["models"][0]["episodes"], rows)
            print(item["vs_first"])
        result["models"].append(item)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2), encoding="utf8")
        tmp.replace(a.out)


if __name__ == "__main__":
    main()
