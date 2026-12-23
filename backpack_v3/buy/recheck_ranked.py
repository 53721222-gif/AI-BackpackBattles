"""M7 paired DEV verification of frozen policies, with resumable equal batches."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from backpack_v3.buy.audit_ladder import BANK
from backpack_v3.buy.compare_ranked import describe
from backpack_v3.buy.eval_ranked import cluster_ci, load_policy, paired, runtime
from backpack_v3.buy.ranked_diagnostics import write
from backpack_v3.buy.train_ladder_v4 import eval_authentic_suite
from backpack_v3.buy.vec_env import LadderOpponentBank


def contrast(base, candidate, batch, seed):
    if not batch or len(base) != len(candidate) or len(base) % batch:
        raise ValueError("Expected equal complete paired batches")
    stats = paired(base, candidate)
    delta = np.array([y["net_rt_cont"] - x["net_rt_cont"] for x, y in zip(base, candidate)])
    stats["batch_ci95"] = cluster_ci(delta.reshape(-1, batch).mean(1), seed)
    return stats


def summarize(rows, batch, seed):
    result = {}
    for mode in ("fast", "online"):
        for i, records in enumerate(rows[mode]):
            item = describe(records)
            values = np.array([r["net_rt_cont"] for r in records])
            item["batch_ci95"] = cluster_ci(values.reshape(-1, batch).mean(1), seed)
            item["vs_earlier_models"] = {
                j: contrast(rows[mode][j], records, batch, seed) for j in range(i)
            }
            if mode == "online":
                item["vs_fast"] = contrast(rows["fast"][i], records, batch, seed)
            result[f"{mode}_{i}"] = item
    return result


def run(a):
    if (len(a.models) < 2 or a.batch < 1 or a.games < 2 * a.batch
            or a.games % a.batch or not 0 < a.hours <= 12):
        raise ValueError("Need multiple models, equal batches and a valid time budget")
    deadline = time.monotonic() + a.hours * 3600
    folder = a.out
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "summary.json").exists():
        raise FileExistsError("Already complete")
    plan = dict(
        split="dev", rating=350, seed=a.seed, games=a.games, batch=a.batch,
        manifest=hashlib.sha256((BANK / "manifest.json").read_bytes()).hexdigest(),
        models=[dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                for p in a.models],
    )
    protocol = folder / "protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_bytes()) != plan:
            raise ValueError("Run parameters, policies or opponent pool changed")
    else:
        with protocol.open("x", encoding="utf8") as f:
            json.dump(plan, f, indent=2)
    placer = runtime()
    dev = LadderOpponentBank("dev", BANK)
    train = LadderOpponentBank("train", BANK)
    policies = [load_policy(path) for path in a.models]
    rows = {mode: [[] for _ in policies] for mode in ("fast", "online")}
    for mode, models in rows.items():
        cost = 120 if mode == "fast" else 1200
        for offset in range(0, a.games, a.batch):
            seed = a.seed + offset
            for i, (net, v2) in enumerate(policies):
                path = folder / f"{mode}_{i}_{offset:06}.json"
                if not path.exists():
                    start = time.monotonic()
                    if start + 1.4 * cost >= deadline:
                        print("Paused at a batch boundary. Resume with the same arguments.")
                        return
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    records = []
                    eval_authentic_suite(
                        net, placer, dev, start_rating=350, seed=seed,
                        n_games=a.batch, episodes=records, use_v2_encoder=v2,
                        late_round=99, rerank_bank=train if mode == "online" else None,
                    )
                    write(path, dict(records=records, seconds=time.monotonic() - start))
                block = json.loads(path.read_bytes())
                records = block["records"]
                if [e["seed"] for e in records] != list(range(seed + 1, seed + a.batch + 1)):
                    raise ValueError(f"Unexpected seeds in {path}")
                describe(records)
                models[i].extend(records)
                cost = max(cost, block["seconds"])
                print(mode, i, len(models[i]), round(block["seconds"], 1), flush=True)
    write(folder / "summary.json", dict(protocol=plan, results=summarize(rows, a.batch, a.seed)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--games", type=int, default=768)
    parser.add_argument("--hours", type=float, default=10)
    run(parser.parse_args())
