"""Train and test local edits of already competitive layouts on paired combat rewards."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import argparse
import random
import time

import numpy as np

from backpack_ai.budget import schedule
from backpack_ai.joint_benchmark import boot_delta, seeded
from backpack_ai.joint_data import file_digest, match_panel
from backpack_ai.provenance import atomic_json, digest
from backpack_v2.board_ops import assemble_for_sim
from backpack_v2.core_repair import contact_features, rank_targets, repair
from backpack_v2.gems import battle_key, check_gem_inventory
from backpack_v2.late_experiment import _context, checked_read, confirm, panel
from backpack_v2.lns import _TrackedCand, _advance_evaluations
from backpack_v2.reward_data import FROZEN, OUT
from backpack_v2.reward_policy import cold_inventory
from backpack_v2.reward_train import baselines, read
from backpack_v2.semantics import get_catalog
from backpack_v2.solver import solve_state
from native_sim.sim import get_simulator

OUTPUT = OUT / "core-repair"


@lru_cache(None)
def pool(role):
    return checked_read(FROZEN, role + "-train.json")


@lru_cache(None)
def cached_baselines():
    return baselines()


@lru_cache(None)
def version():
    library = Path(get_simulator().lib._name)
    paths = [Path(__file__), Path(__file__).with_name("core_repair.py"), library,
             FROZEN / "manifest.json", OUT / "split.json"]
    return digest([file_digest(path) for path in paths])


def proposals(board, name, deadline=None):
    cat = get_catalog()
    rng = random.Random(seeded("core-proposals", name))
    seen = {battle_key(board, cat)}
    choices = []
    for index, target in rank_targets(board, rng, limit=12):
        if deadline is not None and time.monotonic() + .65 >= deadline:
            break
        changed = repair(board, index, target, rng)
        if changed is None:
            continue
        key = battle_key(changed, cat)
        if key in seen:
            continue
        seen.add(key)
        anchor = board["items"][index]
        identity = (anchor["id"], [target.r, target.c], target.rot_deg)
        new_index = next(j for j, e in enumerate(changed["items"])
                         if (e["id"], e["at"], e.get("r", 0)) == identity)
        before = contact_features(board, index, cat)
        after = contact_features(changed, new_index, cat)
        delta = [b-a for a, b in zip(before, after, strict=True)]
        spec = cat.spec_of(anchor["id"])
        added_storage = len(changed.get("storage", [])) - len(board.get("storage", []))
        heuristic = (.9 * delta[0] + sum(delta[1:4]) + .55 * sum(delta[5:8])
                     + (0.55 + min(1.2, spec.dps / 14)) * delta[-1] - 1.6 * added_storage)
        features = [*delta, added_storage, int(anchor["at"] != identity[1]),
                    int(anchor.get("r", 0) != identity[2]), spec.recipient_weight,
                    spec.dps / 12, spec.sps / 3, float(spec.key == "Holy Spear"), heuristic]
        choices.append({"board": changed, "features": features, "heuristic": heuristic})
    return choices


def train_row(state):
    path = OUTPUT / "train" / state["name"].replace(":", "_") / "row.json"
    if path.exists():
        row = read(path)
        if row["version"] != version():
            raise ValueError("training observations came from a different source")
        return row
    board = cached_baselines()[state["name"]]
    choices = proposals(board, state["name"])
    bouts = panel(state, pool("labels"), "labels", 32, seeded("core-label", state["name"]))
    scores = confirm([board, *(c["board"] for c in choices)], bouts, threads=1, live=True,
                     untrusted=[], output=path.parent / "oracle")
    row = {"version": version(), "group": state["group"], "round": state["round"],
           "features": [c["features"] for c in choices], "outcomes": [s["outcomes"] for s in scores],
           "schedule": scores[0]["schedule_digest"]}
    atomic_json(path, row)
    return row


def fit(rows):
    x, y = [], []
    for row in rows:
        matrix = np.asarray(row["outcomes"], dtype=float)
        x.extend(row["features"])
        y.extend((matrix[1:] - matrix[0]).mean(axis=1).tolist())
    x = np.asarray(x)
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .2)
    scaled = (x - center) / scale
    # Regularize measurements from just 32 paired matches per candidate.
    weights = np.linalg.solve(scaled.T @ scaled + 12 * np.eye(x.shape[1]), scaled.T @ (y - np.mean(y)))
    return {"center": center.tolist(), "scale": scale.tolist(), "weights": weights.tolist(), "samples": len(x)}


def choices_for_arm(choices, arm, model, seed):
    if arm == "random":
        return random.Random(seed).sample(choices, min(5, len(choices)))
    if arm == "mechanism":
        return sorted(choices, key=lambda c: c["heuristic"], reverse=True)[:5]
    center, scale, weights = (np.asarray(model[k]) for k in ("center", "scale", "weights"))
    return sorted(choices, key=lambda c: float((np.asarray(c["features"]) - center) / scale @ weights),
                  reverse=True)[:5]


def fight_race(state, anchor, choices, packed, deadline, threads):
    sim, cat = get_simulator(), get_catalog()
    tracked = [_TrackedCand(b, battle_key(b, cat), "repair", 0)
               for b in [anchor, *(c["board"] for c in choices)]]
    winner, active = tracked[0], tracked
    shared = 0
    latency = []
    for count, keep in ((12, 3), (28, 2), (48, 1)):
        _advance_evaluations(active, count, packed, rnd=state["round"],
                             below_master=state["rating"] < 400, n_threads=threads, sim=sim, cat=cat,
                             live_deferred=True, deadline=deadline, latency=latency)
        if any(c.eval_count != count for c in active):
            break
        active = sorted(active, key=lambda c: (c.wins_sum, c.hp_margin_sum), reverse=True)[:keep]
        winner = active[0]
        shared = count
    return winner.board, shared


def measure(state, model, threads, role):
    path = OUTPUT / role / state["name"].replace(":", "_") / "row.json"
    fingerprint = digest([version(), model, threads, role])
    if path.exists():
        row = read(path)
        if row["identity"] != fingerprint:
            raise ValueError("repair comparison cannot reuse observations under a different setup")
        return row
    search, _ = match_panel(state, pool("search"), "search")
    judges, _ = match_panel(state, pool("labels"), "labels")
    seed = seeded("core-screen", state["name"])
    sim = get_simulator()
    packed = [(sim.pack_side(assemble_for_sim(o)), s) for o, s in schedule(judges, 48, seed)]
    ctx = _context(FROZEN, threads, None, None)
    source = cold_inventory(state)
    started = time.monotonic()
    control = solve_state(source, search, seed=seed, budget_s=28, ctx=ctx, method="v3", live_deferred=True)["board"]
    timings = {"v3": time.monotonic() - started}
    started = time.monotonic()
    prefix = solve_state(source, search, seed=seed, budget_s=18, ctx=ctx, method="v3", live_deferred=True)["board"]
    candidates = proposals(prefix, state["name"], deadline=started + 23.)
    elapsed = time.monotonic() - started
    final = {"v3": control, "prefix": prefix, "human": state}
    racing = {}
    for arm in ("random", "mechanism", "trained"):
        started = time.monotonic()
        subset = choices_for_arm(candidates, arm, model, seed)
        final[arm], racing[arm] = fight_race(state, prefix, subset, packed, started + max(0., 27.5-elapsed), threads)
        timings[arm] = elapsed + time.monotonic() - started
    for board in final.values():
        check_gem_inventory(board, state)
    verification = panel(state, pool("confirmation"), "confirmation", 128, seeded("core-confirm", state["name"]))
    results = confirm(list(final.values()), verification, threads=threads, live=True,
                      untrusted=[], output=path.parent / "oracle")
    row = {"identity": fingerprint, "group": state["group"], "round": state["round"],
           "candidates": len(candidates), "racing": racing, "seconds": timings,
           "schedule": results[0]["schedule_digest"],
           "outcomes": {tag: r["outcomes"] for tag, r in zip(final, results, strict=True)}}
    atomic_json(path, row)
    return row


def report(rows):
    result = {}
    for minimum in (13, 16):
        pairs = [("trained", "mechanism"), ("trained", "random"), ("mechanism", "random")]
        pairs += [(arm, base) for arm in ("trained", "mechanism", "random", "human")
                  for base in ("v3", "prefix")]
        subset = [r for r in rows if r["round"] >= minimum]
        bands = {}
        for arm, base in pairs:
            observations = [{"group": r["group"], "delta": (sum(r["outcomes"][arm]) - sum(r["outcomes"][base])) / 128}
                            for r in subset]
            statistic = boot_delta(observations)
            if len(observations)>1:
                statistic["without_largest"] = float(np.mean(sorted(r["delta"] for r in observations)[:-1]))
            bands[f"{arm} vs {base}"] = statistic
        result[f"R{minimum}-18"] = bands
    result["seconds_max"] = {k: max(r["seconds"][k] for r in rows) for k in rows[0]["seconds"]}
    result["candidates_mean"] = float(np.mean([r["candidates"] for r in rows]))
    result["shared_fights"] = {k: sorted({r["racing"][k] for r in rows}) for k in rows[0]["racing"]}
    return result


def run(workers, threads):
    source = [s for s in read(OUT / "train.json") if s["round"] >= 13]
    training = sorted(source, key=lambda b: seeded("core-training", b["name"]))
    training = [b for b in training if b["round"] >= 16][:32] + [b for b in training if b["round"] < 16][:16]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        model = fit(list(executor.map(train_row, training)))
    atomic_json(OUTPUT / "model.json", model)
    screen = [s for s in read(OUT / "screen.json") if s["round"] >= 13]
    rows = []
    for state in screen:
        rows.append(measure(state, model, threads, "screen"))
        print(f"screen {len(rows)}/{len(screen)}", flush=True)
    atomic_json(OUTPUT / "report.json", report(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads", type=int, default=8)
    options = parser.parse_args()
    run(options.workers, options.threads)
