"""Paired R8 branches and resumable ranked paths. DEV by default."""

from __future__ import annotations

import argparse
from copy import copy
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from backpack_v3.buy import BUY_CKPT_DIR
from backpack_v3.buy.audit_ladder import BANK
from backpack_v3.buy.buy_model import get_class_subclasses
from backpack_v3.buy.eval_ranked import load_policy, runtime
from backpack_v3.buy.ladder_rules import episode_rating_deltas
from backpack_v3.buy.train_ladder_v4 import eval_authentic_suite
from backpack_v3.buy.vec_env import LadderOpponentBank


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def paired_summary(arms, classes, seed):
    base = arms["reference"]
    keys = [x["seed"] for x in base]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Missing or duplicate roots")
    if any([x["seed"] for x in rows] != keys for rows in arms.values()):
        raise ValueError("Branch root mismatch")
    rng = np.random.default_rng(seed)
    res = {}
    indices = rng.integers(len(keys), size=(10000, len(keys)))
    for name, rows in arms.items():
        value = np.array([r["net_rt_cont"] for r in rows])
        delta = value - np.array([r["net_rt_cont"] for r in base])
        lower = np.quantile(delta[indices].mean(1), 0.05 / len(classes))
        res[name] = dict(
            n=len(keys),
            net=float(value.mean()),
            s18=float(np.mean([r["survived_18"] for r in rows])),
            vs_ref=float(delta.mean()),
            lower=float(lower),
            vs_free=float(
                value.mean() - np.mean([r["net_rt_cont"] for r in arms["free"]])
            ),
        )
    return res


def branches(a, net, v2, placer, bank, train, reference_policy=None, deadline=None):
    reference, ref_v2 = reference_policy or load_policy(a.reference)
    roots, actual = [], []
    opts = dict(start_rating=350, late_round=99, rerank_bank=train)
    eval_authentic_suite(
        net,
        placer,
        bank,
        n_games=a.games,
        seed=a.seed,
        use_v2_encoder=v2,
        episodes=actual,
        capture_roots=roots,
        **opts,
    )
    if not roots:
        raise ValueError("No surviving R8 roots")
    classes = get_class_subclasses("Reaper")
    if len(classes) != 5 or len(set(classes)) != 5:
        raise ValueError("Invalid subclass catalog")
    arms = {}
    jobs = [("reference", True, None), ("free", False, None)]
    jobs.extend((c, False, c) for c in classes)
    if a.same_class:
        jobs.extend(("reference/" + c, True, c) for c in classes)
    print(f"seed={a.seed} games={len(actual)} R8={len(roots)}", flush=True)
    for name, is_ref, forced in jobs:
        if deadline is not None and time.monotonic() + 120 >= deadline:
            return None
        policy, enc = (reference, ref_v2) if is_ref else (net, v2)
        arms[name] = []
        eval_authentic_suite(
            policy,
            placer,
            bank,
            n_games=len(roots),
            seed=a.seed + 100000,
            episodes=arms[name],
            use_v2_encoder=enc,
            start_states=roots,
            force_subclass=forced,
            **opts,
        )
        print(f"seed={a.seed} arm={name} completed={len(arms[name])}", flush=True)
    summary = paired_summary(arms, classes, a.seed)
    return dict(
        summary=summary,
        arms=arms,
        episodes=actual,
        n_roots=len(roots),
        choices=dict(
            Counter(e["subclass"] for e in actual if e["subclass"] in classes)
        ),
    )


def combine_branches(parts, classes, seed, same_class):
    """Pool disjoint root batches, keeping the old free policy as primary baseline."""
    episodes = [e for part in parts for e in part["episodes"]]
    if len({e["seed"] for e in episodes}) != len(episodes):
        raise ValueError("Duplicate game seeds")
    expected = {e["seed"]: e for e in episodes if e["rounds_played"] >= 8}
    names = ["reference", "free", *classes]
    if same_class:
        names.extend("reference/" + c for c in classes)
    arms = {name: [r for p in parts for r in p["arms"][name]] for name in names}
    for name, rows in arms.items():
        if {r["seed"] for r in rows} != set(expected):
            raise ValueError("Missing or extra R8 roots")
        for r in rows:
            origin = expected[r["seed"]]
            if any(r[k][:7] != origin[k][:7] for k in ("results", "opponents")):
                raise ValueError("Branch changed pre-R8 history")
            if name not in ("reference", "free") and r["subclass"] != name.split("/")[-1]:
                raise ValueError("Unexpected forced subclass")
    summary = paired_summary(arms, classes, seed)
    choices = Counter(e["subclass"] for e in episodes if e["subclass"] in classes)
    result = dict(
        summary=summary, choices={c: choices[c] for c in classes},
        n_roots=len(expected), games=len(episodes),
        net_all=float(np.mean([e["net_rt_cont"] for e in episodes])),
        failed_classes=[c for c in classes if summary[c]["lower"] <= -1],
        unchosen=[c for c in classes if not choices[c]],
    )
    if same_class:
        result["same_class"] = {
            c: paired_summary(
                {"reference": arms["reference/" + c], "free": arms["free"], c: arms[c]},
                classes, seed,
            )[c] for c in classes
        }
    return result


def branch_batches(a, net, v2, placer, bank, train, signature, deadline):
    if a.sealed or a.games % a.batch or a.games >= 100000:
        raise ValueError("Batched branches require complete DEV batches and separate seed ranges")
    signature.update(batch=a.batch, same_class=a.same_class)
    folder = a.out.parent / (a.out.name + ".batches")
    reference = load_policy(a.reference)
    parts = []
    for offset in range(0, a.games, a.batch):
        part = copy(a)
        part.seed, part.games = a.seed + offset, a.batch
        path = folder / f"{offset:06}.json"
        if path.exists():
            record = json.loads(path.read_bytes())
            if record["signature"] != signature:
                raise ValueError("Incompatible branch batch")
            data = record["data"]
        else:
            if time.monotonic() + 120 >= deadline:
                print("Budget reached before next batch. Resume with the same arguments.")
                return None
            random.seed(part.seed)
            np.random.seed(part.seed)
            torch.manual_seed(part.seed)
            data = branches(part, net, v2, placer, bank, train, reference, deadline)
            if data is None:
                print("Paused during a batch. Only completed batches will be reused.")
                return None
            combine_branches([data], get_class_subclasses("Reaper"), part.seed, a.same_class)
            write(path, dict(signature=signature, data=data))
        if [r["seed"] for r in data["episodes"]] != list(
            range(part.seed + 1, part.seed + 1 + a.batch)
        ):
            raise ValueError("Incomplete or misplaced branch batch")
        parts.append(data)
        print(f"completed {offset+a.batch}/{a.games} games", flush=True)
    return combine_branches(parts, get_class_subclasses("Reaper"), a.seed, a.same_class)


def advance(rating, results):
    return rating + episode_rating_deltas(rating, results, bonus=True)["continue_all"]


def paths(a, net, v2, placer, bank, train, signature, deadline):
    data = (
        json.loads(a.out.read_bytes())
        if a.out.exists()
        else dict(signature=signature, paths=[[] for _ in range(a.paths)])
    )
    if data["signature"] != signature:
        raise ValueError("Cannot mix results from different model, seeds or bank")
    for j, rows in enumerate(data["paths"]):
        rt = rows[-1]["end"] if rows else 300.0
        names = rows[-1]["opponent_names"][-50:] if rows else []
        while len(rows) < a.games and rt < 400:
            if time.monotonic() + 120 >= deadline:
                return data
            records = []
            seed = a.seed + j * a.games + len(rows)
            eval_authentic_suite(
                net,
                placer,
                bank,
                n_games=1,
                seed=seed,
                start_rating=rt,
                episodes=records,
                use_v2_encoder=v2,
                history=names,
                rerank_bank=train,
                late_round=99,
            )
            record = records[0]
            record["start"] = rt
            rt = advance(rt, record["results"])
            record["end"] = rt
            names = record["opponent_names"][-50:]
            rows.append(record)
            write(a.out, data)
    stats = []
    for path in data["paths"]:
        values = np.array([300.0] + [e["end"] for e in path])
        stats.append(
            dict(
                games=len(path),
                reached=bool(values[-1] >= 400),
                end=values[-1],
                minimum=values.min(),
                drawdown=(np.maximum.accumulate(values) - values).max(),
            )
        )
    data["summary"] = stats
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["branches", "paths"])
    ap.add_argument("--model", type=Path, default=BUY_CKPT_DIR / "ranked_m3/best.pt")
    ap.add_argument(
        "--reference", type=Path, default=BUY_CKPT_DIR / "ladder_v2/best_master_plus.pt"
    )
    ap.add_argument("--games", type=int, default=96)
    ap.add_argument("--batch", type=int, default=0, help="Resumable DEV branch batch size")
    ap.add_argument("--same-class", action="store_true", help="Also force each reference subclass")
    ap.add_argument("--paths", type=int, default=5)
    ap.add_argument("--hours", type=float, default=10)
    ap.add_argument("--seed", type=int, default=170000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--online", action="store_true")
    ap.add_argument("--sealed", action="store_true")
    a = ap.parse_args()
    if a.batch < 0 or (a.same_class and not a.batch) or (a.batch and a.mode != "branches"):
        raise ValueError("Use --batch with branches for paired subclass diagnostics")
    if min(a.games, a.paths, a.hours) <= 0 or a.hours > 12:
        raise ValueError("Invalid budget")
    deadline = time.monotonic() + a.hours * 3600
    split = ("dynamic" if a.mode == "paths" else "test") if a.sealed else "dev"
    bank = LadderOpponentBank(split, BANK)
    train = LadderOpponentBank("train", BANK) if a.online else None
    net, v2 = load_policy(a.model)
    placer = runtime()
    sig = dict(
        model=hashlib.sha256(a.model.read_bytes()).hexdigest(),
        manifest=hashlib.sha256((BANK / "manifest.json").read_bytes()).hexdigest(),
        seed=a.seed,
        paths=a.paths,
        games=a.games,
        online=a.online,
        split=split,
        mode=a.mode,
    )
    if a.mode == "branches":
        if a.out.exists():
            raise FileExistsError(a.out)
        sig["reference"] = hashlib.sha256(a.reference.read_bytes()).hexdigest()
        if a.batch:
            result = branch_batches(a, net, v2, placer, bank, train, sig, deadline)
            if result is None:
                return
        else:
            result = branches(a, net, v2, placer, bank, train)
        data = dict(signature=sig, **result)
    else:
        data = paths(a, net, v2, placer, bank, train, sig, deadline)
    write(a.out, data)
    print(data.get("summary", "paused"))


if __name__ == "__main__":
    main()
