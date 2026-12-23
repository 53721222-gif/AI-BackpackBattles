"""High-throughput 1.1.10 combat dataset generator (Cold-Start R0 + Iterative Self-Play DAgger R1..R3)."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from backpack_v3 import OUTPUT_V3_DIR
from backpack_v3.catalog import get_catalog_v3, get_placement_table_v3
from backpack_v3.legality import is_valid_layout_v3, layout_signature_v3, strip_entry_v3
from backpack_v3.search import (
    _extract_inventory,
    enumerate_all_gem_moves,
    enumerate_zero_collision_bag_swaps,
    generate_bag_portfolio,
    op_bag_rearrange,
    op_blame_or_cluster_destroy,
    op_gem_neighbors,
    op_local_swap_rotate,
    op_window_destroy,
    pack_items_into_board,
    solve_board_v3,
)
from backpack_v3.sim_backend import PackedOpponentCache, evaluate_candidates_batch, get_v3_simulator
from backpack_v3.splits import (
    build_crn_schedule,
    load_benchmark_split,
    load_train_pool,
    match_opponents_v3,
    strip_positions_to_inventory,
)


def _compact_board(b: dict) -> dict:
    return {
        "items": [strip_entry_v3(e, keep_placement=True) for e in (b.get("items") or []) if not e.get("storage") and "at" in e],
        "storage": [strip_entry_v3(e, keep_placement=False) for e in (b.get("storage") or [])],
    }


def _compact_state_meta(st: dict) -> dict:
    return {
        "name": st.get("name"),
        "run": st.get("run"),
        "group": st.get("group"),
        "character": st.get("character"),
        "round": int(st.get("round") or 1),
        "rating": float(st.get("rating") or 400.0),
        "health_override": st.get("health_override"),
        "base_max_stamina": st.get("base_max_stamina"),
        "snapshot_stamina": st.get("snapshot_stamina"),
        "class_modifiers": st.get("class_modifiers") or {},
    }


def _sample_train_states(
    boards: Sequence[dict],
    n_states: int,
    seed: int,
    *,
    late_weights: Tuple[float, float, float] = (0.20, 0.30, 0.50),
    class_balanced: bool = True,
    master_boost: float = 0.35,
) -> List[dict]:
    """Stratified round + class-balanced sampling heavily focused on R13-18 / R16-18 dense full boards."""
    rng = random.Random(seed)
    b_early = [b for b in boards if int(b.get("round") or 0) <= 12]
    b_mid = [b for b in boards if 13 <= int(b.get("round") or 0) <= 15]
    b_late = [b for b in boards if int(b.get("round") or 0) >= 16]

    n_e = int(round(n_states * late_weights[0]))
    n_m = int(round(n_states * late_weights[1]))
    n_l = n_states - n_e - n_m

    def pick(pool, k):
        if not pool or k <= 0:
            return []
        if not class_balanced:
            if k <= len(pool):
                return rng.sample(pool, k)
            out = list(pool)
            while len(out) < k:
                out.extend(rng.sample(pool, min(len(pool), k - len(out))))
            return out
        # Class-balanced round-robin with Master+ priority ratio
        by_c: Dict[str, List[dict]] = defaultdict(list)
        for b in pool:
            by_c[str(b.get("character") or "Unknown")].append(b)
        ordered: Dict[str, List[dict]] = {}
        for ck, rows in by_c.items():
            mas = [b for b in rows if float(b.get("rating") or 0.0) >= 400.0]
            dia = [b for b in rows if float(b.get("rating") or 0.0) < 400.0]
            rng.shuffle(mas)
            rng.shuffle(dia)
            # Interleave Master+ at target ratio so every class gets strong Master+ + diverse Diamond coverage
            merged = []
            mi = di = 0
            while mi < len(mas) or di < len(dia):
                if mi < len(mas) and (di >= len(dia) or rng.random() < master_boost):
                    merged.append(mas[mi]); mi += 1
                else:
                    merged.append(dia[di]); di += 1
            ordered[ck] = merged
        keys = sorted(ordered.keys())
        pos = {ck: 0 for ck in keys}
        out = []
        while len(out) < k:
            prog = False
            for ck in keys:
                if pos[ck] < len(ordered[ck]):
                    out.append(ordered[ck][pos[ck]])
                    pos[ck] += 1
                    prog = True
                    if len(out) >= k:
                        break
            if not prog:
                # Wrap if k > unique pool
                for ck in keys:
                    rng.shuffle(ordered[ck])
                    pos[ck] = 0
        return out

    chosen = pick(b_early, n_e) + pick(b_mid, n_m) + pick(b_late, n_l)
    rng.shuffle(chosen)
    return chosen


def _generate_diverse_candidates_r0(
    ref_board: dict,
    rng: random.Random,
    *,
    n_cands: int = 14,
) -> List[dict]:
    """Generate diverse zero-hardcoding candidate layouts for one inventory (R0 cold start)."""
    cat = get_catalog_v3()
    tbl = get_placement_table_v3()
    cold = strip_positions_to_inventory(ref_board)
    bags, items = _extract_inventory(cold, cat)

    cands: List[dict] = []
    seen = set()

    def _add(b: Optional[dict], origin: str):
        if b is None or not is_valid_layout_v3(b, cat):
            return
        sig = layout_signature_v3(b)
        if sig not in seen:
            seen.add(sig)
            b["_origin"] = origin
            cands.append(b)

    # Include human board purely as ONE evaluated candidate (not treated as optimal label!)
    _add({**ref_board, "items": [strip_entry_v3(e, keep_placement=True) for e in ref_board["items"]],
          "storage": [strip_entry_v3(e, keep_placement=False) for e in (ref_board.get("storage") or [])]}, "human_ref")

    # Local perturbations around human board (generates crisp high-signal paired comparisons!)
    for _ in range(3):
        if len(cands) >= n_cands:
            break
        r = rng.random()
        if r < 0.35:
            _add(op_window_destroy(ref_board, cat, tbl, rng), "ref_window")
        elif r < 0.65:
            _add(op_local_swap_rotate(ref_board, cat, tbl, rng), "ref_local")
        elif r < 0.85:
            _add(op_bag_rearrange(ref_board, cat, tbl, rng), "ref_bag")
        else:
            gs = op_gem_neighbors(ref_board, cat, rng, limit=2)
            if gs:
                _add(gs[0], "ref_gem")

    # Fresh cold-start layouts across diverse bag footprints (explores outside human manifold!)
    bag_port = generate_bag_portfolio(bags, cat, tbl, rng, n_target=5)
    for i in range(max(1, n_cands - len(cands)) * 2):
        if len(cands) >= n_cands:
            break
        if bag_port and i < len(bag_port) + 3:
            pbags, bmask = bag_port[i % len(bag_port)]
            b = pack_items_into_board(
                cold, pbags, bmask, [], 0, items, cat, tbl, rng,
                noise=rng.uniform(0.15, 2.0),
            )
            _add(b, "cold_pack")
        elif len(cands) >= 2:
            # Perturb a cold-start layout further (multi-step chain)
            base = rng.choice(cands[1:])
            op_r = rng.random()
            if op_r < 0.35:
                _add(op_window_destroy(base, cat, tbl, rng), "cold_window")
            elif op_r < 0.65:
                _add(op_blame_or_cluster_destroy(base, cat, tbl, rng, cluster_mode=(rng.random() < 0.5)), "cold_cluster")
            elif op_r < 0.85:
                _add(op_bag_rearrange(base, cat, tbl, rng, bag_portfolio=bag_port), "cold_bag")
            else:
                gs = op_gem_neighbors(base, cat, rng, limit=2)
                if gs:
                    _add(gs[0], "cold_gem")
    return cands


def _run_r0_shard(args):
    shard_id, n_shards, states_slice, opp_by_round, opp_pool, n_cands, n_fights, n_threads, seed = args
    cat = get_catalog_v3()
    sim = get_v3_simulator()
    opp_cache = PackedOpponentCache(sim, cat.bag_keys)
    rng = random.Random(seed + shard_id * 10007)
    lines: List[str] = []
    tot_b = 0
    tot_f = 0
    for si, st in enumerate(states_slice):
        cands = _generate_diverse_candidates_r0(st, rng, n_cands=n_cands)
        if len(cands) < 2:
            continue
        rnd = int(st.get("round") or 1)
        r_pool = opp_by_round.get(rnd) or opp_pool
        opps = match_opponents_v3(st, r_pool, limit=64)
        sched = build_crn_schedule(opps, n_fights, seed=seed + (shard_id * 100000 + si) * 313)
        evals = evaluate_candidates_batch(
            st, cands, sched, bag_keys=cat.bag_keys, opp_cache=opp_cache,
            n_threads=n_threads, record_per_item=True, training=True,
        )
        group_row = {
            "state": _compact_state_meta(st),
            "n_fights": n_fights,
            "candidates": [
                {
                    **_compact_board(c),
                    "origin": c.get("_origin", "cand"),
                    "win_rate": round(ev["win_rate"], 5),
                    "hp_margin": round(ev["hp_margin"], 5),
                    "combat_time": round(ev["combat_time"], 3),
                    "oos_rate": round(ev["oos_rate"], 4),
                    "outcomes": ev["outcomes"],
                    "item_acts": [round(float(x), 3) for x in ev["item_acts"]],
                }
                for c, ev in zip(cands, evals)
            ],
        }
        lines.append(json.dumps(group_row, separators=(",", ":")))
        tot_b += len(cands)
        tot_f += len(cands) * n_fights
    return shard_id, lines, tot_b, tot_f


def generate_r0_dataset(
    out_path: Path,
    *,
    split: str = "train",
    n_states: int = 4000,
    n_cands: int = 14,
    n_fights: int = 64,
    n_threads: int = 20,
    workers: int = 4,
    seed: int = 20261212,
) -> Path:
    """Generate high-precision 1.1.10 paired CRN dataset (~4.5M fights in ~3-4 minutes with 4 workers!)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    if split == "train":
        pool = load_train_pool()
        states = _sample_train_states(pool["boards"], n_states, seed)
        opp_pool = pool["opponents"]
        opp_by_round = pool["opp_by_round"]
    elif split in ("val_v3", "dev_1_1_10"):
        sp_data = load_benchmark_split("dev_v3" if split == "val_v3" else "dev_1_1_10")
        states = sp_data["references"][:n_states] if n_states < len(sp_data["references"]) else sp_data["references"]
        opp_pool = sp_data["search_opponents"]
        opp_by_round = defaultdict(list)
        for o in opp_pool:
            opp_by_round[int(o.get("round") or 1)].append(o)
        opp_by_round = dict(opp_by_round)
    else:
        raise ValueError(f"Unsupported datagen split: {split}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Split into fine chunks (e.g. 20 chunks across 4 workers) for live progress + balanced load
    n_workers = max(1, min(workers, len(states)))
    threads_per_worker = max(1, n_threads // n_workers)
    chunk_size = max(50, min(250, len(states) // max(1, n_workers * 5)))
    chunks = [states[i : i + chunk_size] for i in range(0, len(states), chunk_size)]
    tasks = [
        (ci, len(chunks), ch, opp_by_round, opp_pool, n_cands, n_fights, threads_per_worker, seed)
        for ci, ch in enumerate(chunks)
    ]

    total_boards = 0
    total_fights = 0
    done_states = 0
    with out_path.open("w", encoding="utf-8") as fout:
        if n_workers == 1:
            for t in tasks:
                _, lines, tb, tf = _run_r0_shard(t)
                for ln in lines:
                    fout.write(ln + "\n")
                total_boards += tb
                total_fights += tf
                done_states += len(t[2])
                dt = time.perf_counter() - t0
                print(
                    f"[datagen-{split}] {done_states:4d}/{len(states)} states | {total_boards:6d} boards | "
                    f"{total_fights/1e6:.2f}M fights | {total_fights/max(dt,1e-6):.0f} fights/s | wall={dt:.1f}s",
                    flush=True,
                )
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                futs = {ex.submit(_run_r0_shard, t): len(t[2]) for t in tasks}
                for fut in as_completed(futs):
                    _, lines, tb, tf = fut.result()
                    for ln in lines:
                        fout.write(ln + "\n")
                    fout.flush()
                    total_boards += tb
                    total_fights += tf
                    done_states += futs[fut]
                    dt = time.perf_counter() - t0
                    print(
                        f"[datagen-{split}] {done_states:4d}/{len(states)} states | {total_boards:6d} boards | "
                        f"{total_fights/1e6:.2f}M fights | {total_fights/max(dt,1e-6):.0f} fights/s | wall={dt:.1f}s",
                        flush=True,
                    )
    return out_path


_DAGGER_W = {}


def _init_dagger_worker(surrogate_str: str, affinity_str: str, policy_str: str, opp_by_round: dict, opp_pool: list, sim_threads: int):
    import torch
    torch.set_num_threads(1)
    cat = get_catalog_v3()
    sim = get_v3_simulator()
    opp_cache = PackedOpponentCache(sim, cat.bag_keys)
    surr = None
    if surrogate_str:
        from backpack_v3.model import V5SurrogateScorer
        ckpts = [Path(p.strip()) for p in surrogate_str.split(",") if p.strip()]
        surr = V5SurrogateScorer.from_checkpoints(ckpts, cat=cat)
    placer = None
    if affinity_str:
        from backpack_v3.affinity_placer import FastAffinityPlacer
        placer = FastAffinityPlacer.from_checkpoint(Path(affinity_str), cat=cat, use_causal_physics=True)
    spol = None
    if policy_str:
        from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy
        pm, pdev, _ = load_spatial_policy(Path(policy_str))
        spol = SpatialPolicyRunner(pm, pdev, cat)
    _DAGGER_W.update({
        "cat": cat, "sim": sim, "opp_cache": opp_cache,
        "opp_by_round": opp_by_round, "opp_pool": opp_pool,
        "surr": surr, "placer": placer, "spol": spol, "nt": sim_threads,
    })


def _run_dagger_one(args):
    si, st, search_budget_s, select_k, relabel_fights, seed = args
    w = _DAGGER_W
    cat, opp_cache, opp_by_round, opp_pool = w["cat"], w["opp_cache"], w["opp_by_round"], w["opp_pool"]
    surr, placer, spol, nt = w["surr"], w["placer"], w["spol"], w["nt"]
    rng = random.Random(seed + si * 1009)

    r_pool = opp_by_round.get(int(st.get("round") or 1)) or opp_pool
    opps_all = match_opponents_v3(st, r_pool, limit=96)
    if len(opps_all) >= 24:
        s_opps = opps_all[0::2]
        r_opps = opps_all[1::2]
    else:
        s_opps = opps_all
        r_opps = opps_all
    for o in s_opps:
        opp_cache.get(o)

    cold = strip_positions_to_inventory(st)
    res = solve_board_v3(
        cold,
        s_opps,
        seed=seed + si * 733,
        budget_s=search_budget_s,
        n_threads=nt,
        stage_fights=(24, 48, 96),
        lns_proposals_per_round=64,
        lns_eval_k=24,
        surrogate_fn=surr,
        affinity_placer=placer,
        spatial_policy=spol,
        opp_cache=opp_cache,
        record_per_item=False,
        return_trace=True,
    )
    trace = res.get("trace") or []

    selected: List[dict] = []
    seen = set()

    def _pick(b: dict, origin: str):
        sig = layout_signature_v3(b)
        if sig not in seen and is_valid_layout_v3(b, cat):
            seen.add(sig)
            selected.append({**b, "_origin": origin})

    # 1. Human reference board (train split ONLY)
    ref_clean = {
        **st,
        "items": [strip_entry_v3(e, keep_placement=True) for e in st["items"]],
        "storage": [strip_entry_v3(e, keep_placement=False) for e in (st.get("storage") or [])],
    }
    _pick(ref_clean, "human_ref")

    # 1B. 80ms Superhuman Local-Refinement Harvest on train board (incl. 1v1/2v1 zero-collision bag & gem sweeps!):
    # Generates 36 zero-hardcoding mutations around train board & picks Top-2 real-combat challengers/winners!
    tbl = get_placement_table_v3()
    rep_cb = placer.make_repair_callback(noise=0.25, rng=rng) if placer is not None else None
    warm_props: List[dict] = []
    warm_seen = {layout_signature_v3(ref_clean)}
    # Include deterministic 1v1+2v1 zero-collision bag swaps & gem swaps around train board
    for wb in enumerate_zero_collision_bag_swaps(ref_clean, cat, tbl, rng, limit=8):
        wsig = layout_signature_v3(wb)
        if wsig not in warm_seen:
            warm_seen.add(wsig)
            warm_props.append(wb)
    for wb in enumerate_all_gem_moves(ref_clean, cat, rng, limit=6):
        wsig = layout_signature_v3(wb)
        if wsig not in warm_seen:
            warm_seen.add(wsig)
            warm_props.append(wb)
    for wi in range(24):
        op_r = rng.random()
        wb: Optional[dict] = None
        if op_r < 0.34:
            wb = op_local_swap_rotate(ref_clean, cat, tbl, rng, repair_scorer=rep_cb)
        elif op_r < 0.58:
            wb = op_window_destroy(ref_clean, cat, tbl, rng, repair_scorer=rep_cb)
        elif op_r < 0.78:
            wb = op_blame_or_cluster_destroy(ref_clean, cat, tbl, rng, cluster_mode=True, repair_scorer=rep_cb)
        elif op_r < 0.90:
            wb = op_bag_rearrange(ref_clean, cat, tbl, rng, repair_scorer=rep_cb)
        else:
            gs = op_gem_neighbors(ref_clean, cat, rng, limit=2)
            wb = gs[0] if gs else None
        if wb is not None and is_valid_layout_v3(wb, cat):
            if placer is not None and wi % 3 == 0:
                wb = placer.optimize_bags_greedy(wb, tbl, max_passes=1)
            wsig = layout_signature_v3(wb)
            if wsig not in warm_seen:
                warm_seen.add(wsig)
                warm_props.append(wb)
    if warm_props:
        w_sched = build_crn_schedule(s_opps, 24, seed=seed + si * 313 + 7)
        w_evals = evaluate_candidates_batch(
            st, warm_props, w_sched, bag_keys=cat.bag_keys, opp_cache=opp_cache,
            n_threads=nt, record_per_item=False, training=True,
        )
        w_ord = sorted(range(len(warm_props)), key=lambda i: (w_evals[i]["win_rate"], w_evals[i]["hp_margin"]), reverse=True)
        for wi in w_ord[:2]:
            _pick(warm_props[wi], "warm_refine_top")
        if len(w_ord) >= 4:
            _pick(warm_props[w_ord[-1]], "warm_refine_neg")

    if trace:
        # 2. Top-4 real-combat elites discovered by cold-start Beam-LNS
        by_wr = sorted(trace, key=lambda x: (x["win_rate"], x["hp_margin"]), reverse=True)
        for row in by_wr[:4]:
            _pick(row["board"], "dagger_elite")

        if surr is not None:
            # 3. Top-4 Proxy-Hacked hard negatives (high surrogate rank, low real WR rank!)
            wrs = np.array([x["win_rate"] for x in trace], dtype=np.float64)
            surrs = np.array([x["surr_score"] for x in trace], dtype=np.float64)
            wr_z = (wrs - wrs.mean()) / (wrs.std() + 1e-6)
            su_z = (surrs - surrs.mean()) / (surrs.std() + 1e-6)
            overest = su_z - wr_z
            for idx in np.argsort(-overest)[:4]:
                _pick(trace[int(idx)]["board"], "dagger_hard_neg")
            # 4. Top-3 Underrated gems (low surrogate, high real WR!)
            for idx in np.argsort(overest)[:3]:
                _pick(trace[int(idx)]["board"], "dagger_underrated")

        # 5. Diverse quantile samples
        rem = list(by_wr[5:])
        rng.shuffle(rem)
        for row in rem:
            if len(selected) >= select_k:
                break
            _pick(row["board"], "dagger_diverse")

    if len(selected) < 2:
        return None

    # Fresh paired CRN relabeling (eliminates winner's-curse bias!)
    sched = build_crn_schedule(r_opps, relabel_fights, seed=seed + si * 997 + 17)
    evals = evaluate_candidates_batch(
        st, selected, sched, bag_keys=cat.bag_keys, opp_cache=opp_cache,
        n_threads=nt, record_per_item=True, training=True,
    )
    h_wr = evals[0]["win_rate"]
    best_ai_wr = max(ev["win_rate"] for ev in evals[1:])
    group_row = {
        "state": _compact_state_meta(st),
        "n_fights": relabel_fights,
        "candidates": [
            {
                **_compact_board(c),
                "origin": c.get("_origin", "dagger"),
                "win_rate": round(ev["win_rate"], 5),
                "hp_margin": round(ev["hp_margin"], 5),
                "combat_time": round(ev["combat_time"], 3),
                "oos_rate": round(ev["oos_rate"], 4),
                "outcomes": ev["outcomes"],
                "item_acts": [round(float(x), 3) for x in ev["item_acts"]],
            }
            for c, ev in zip(selected, evals)
        ],
    }
    return json.dumps(group_row, separators=(",", ":")), len(selected), (best_ai_wr - h_wr) * 100.0, int(best_ai_wr > h_wr + 1e-6)


def generate_dagger_dataset(
    out_path: Path,
    *,
    surrogate_ckpt: Optional[Path] = None,
    affinity_ckpt: Optional[Path] = None,
    policy_ckpt: Optional[Path] = None,
    corpus: str = "v2",
    n_states: int = 1200,
    search_budget_s: float = 2.0,
    select_k: int = 16,
    relabel_fights: int = 64,
    n_threads: int = 18,
    workers: int = 3,
    seed: int = 20261220,
    late_weights: Tuple[float, float, float] = (0.10, 0.25, 0.65),
) -> Path:
    """Parallel multi-worker Iterative Self-Play DAgger collector."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    pool = load_train_pool(corpus=corpus)
    states = _sample_train_states(pool["boards"], n_states, seed, late_weights=late_weights)
    opp_pool = pool["opponents"]
    opp_by_round = pool["opp_by_round"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    surr_s = str(surrogate_ckpt) if surrogate_ckpt else ""
    aff_s = str(affinity_ckpt) if (affinity_ckpt and affinity_ckpt.exists()) else ""
    pol_s = str(policy_ckpt) if (policy_ckpt and policy_ckpt.exists()) else ""
    sim_t = max(1, n_threads // max(1, workers))

    t0 = time.perf_counter()
    total_boards = 0
    beat_human_cnt = 0
    deltas: List[float] = []
    done = 0
    tasks = [(si, st, search_budget_s, select_k, relabel_fights, seed) for si, st in enumerate(states)]

    with out_path.open("w", encoding="utf-8") as fout:
        with ProcessPoolExecutor(
            max_workers=max(1, workers),
            initializer=_init_dagger_worker,
            initargs=(surr_s, aff_s, pol_s, opp_by_round, opp_pool, sim_t),
        ) as ex:
            futs = [ex.submit(_run_dagger_one, t) for t in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                done += 1
                if res is not None:
                    line, nb, dpp, won = res
                    fout.write(line + "\n")
                    total_boards += nb
                    deltas.append(dpp)
                    beat_human_cnt += won
                if done % 50 == 0 or done == len(states):
                    fout.flush()
                    dt = time.perf_counter() - t0
                    print(
                        f"[dagger] {done:4d}/{len(states)} states | {total_boards:5d} boards | "
                        f"best_vs_human={np.mean(deltas) if deltas else 0.0:+.2f}pp (beat={beat_human_cnt}/{done}) | wall={dt:.1f}s",
                        flush=True,
                    )
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["r0", "val", "val_1110", "dagger"], required=True)
    ap.add_argument("--corpus", choices=["v2", "1110", "merged"], default="v2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-states", type=int, default=4000)
    ap.add_argument("--n-cands", type=int, default=14)
    ap.add_argument("--n-fights", type=int, default=64)
    ap.add_argument("--budget-s", type=float, default=1.2)
    ap.add_argument("--surrogate", type=str, default="")
    ap.add_argument("--affinity", type=Path, default=None)
    ap.add_argument("--spatial-policy", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=18)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--late-weights", type=str, default="0.10,0.25,0.65")
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()
    lw = tuple(float(x.strip()) for x in args.late_weights.split(","))

    if args.mode == "r0":
        generate_r0_dataset(
            args.out, split="train", n_states=args.n_states,
            n_cands=args.n_cands, n_fights=args.n_fights, n_threads=args.threads, workers=args.workers, seed=args.seed,
        )
    elif args.mode in ("val", "val_1110"):
        generate_r0_dataset(
            args.out, split="val_v3" if args.mode == "val" else "dev_1_1_10", n_states=args.n_states,
            n_cands=args.n_cands, n_fights=args.n_fights, n_threads=args.threads, workers=args.workers, seed=args.seed,
        )
    else:
        generate_dagger_dataset(
            args.out, surrogate_ckpt=args.surrogate, affinity_ckpt=args.affinity, policy_ckpt=args.spatial_policy,
            corpus=args.corpus, n_states=args.n_states, search_budget_s=args.budget_s, select_k=args.n_cands,
            relabel_fights=args.n_fights, n_threads=args.threads, workers=args.workers, seed=args.seed,
            late_weights=lw,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
