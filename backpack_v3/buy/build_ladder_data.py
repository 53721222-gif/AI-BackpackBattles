"""Build strictly player-isolated 1.1.10 Ranked Ladder Opponent Banks (Bronze -> Master+)
and Reaper continuous trajectory dataset in ONE pass over data/bpb_1_1_10/.

Zero-leakage guarantee:
- Uses the EXACT same _det_bucket(group) < 900 player-hash train split as corpus_1110.py.
- Explicitly asserts 0 overlap with dev_1_1_10, heldout_1_1_10, dev_v3, and heldout.
- Produces:
    output/backpack_v3/buy/ladder_opponents/{bronze,silver,gold,platinum,diamond,master_plus}.json
    output/backpack_v3/buy/ladder_opponents/dev_confirm_by_tier.json   (unseen dev exam pool)
    output/backpack_v3/buy/reaper_runs_1110.jsonl                      (~5,000 full Reaper runs R1..R18)
    output/backpack_v3/buy/ladder_manifest.json
"""
from __future__ import annotations

from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import random
import time
from typing import Dict, List

from backpack_ai.snapshots import CLASS_NAMES, run_key
from engine.data import load_items
from backpack_v3.buy import BUY_OUT_DIR, LADDER_DIR, RANK_TIERS
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.corpus_1110 import (
    RAW_1110_DIR,
    _decode_round_state,
    _det_bucket,
    _extract_date,
    _load_1110_index_map,
    _load_old_sealed_identities,
)
from backpack_v3.splits import load_benchmark_split


def _tier_of(rating: float) -> str:
    for name, lo, hi in RANK_TIERS:
        if lo <= rating < hi:
            return name
    return "master_plus"


def build_all(max_per_round_tier: int = 600, seed: int = 20261214) -> dict:
    LADDER_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    spec = importlib.util.spec_from_file_location("iotun_decode", RAW_1110_DIR / "decode_corpus.py")
    dc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dc)

    imap = _load_1110_index_map()
    db = load_items()
    cat = get_catalog_v3()
    old_bad_g, old_bad_r = _load_old_sealed_identities()

    # Also collect dev_1_1_10 + heldout_1_1_10 groups for strict assertion
    dev10 = load_benchmark_split("dev_1_1_10")
    ho10 = load_benchmark_split("heldout_1_1_10")
    sealed_1110_g = set()
    for sp in (dev10, ho10):
        for k in ("references", "search_opponents", "confirm_opponents"):
            for r in sp[k]:
                if r.get("group"):
                    sealed_1110_g.add(str(r["group"]))

    rng = random.Random(seed)
    # train_opps[tier][round] -> list of decoded board dicts
    train_opps: Dict[str, Dict[int, List[dict]]] = {t: defaultdict(list) for t, _, _ in RANK_TIERS}
    # unseen dev confirm opponents across ALL ranks (for Bronze..Master+ progress evaluation!)
    dev_opps: Dict[str, Dict[int, List[dict]]] = {t: defaultdict(list) for t, _, _ in RANK_TIERS}

    reaper_runs_path = BUY_OUT_DIR / "reaper_runs_1110.jsonl"
    n_reaper_runs = 0
    n_reaper_rounds = 0
    seen_runs = set()
    audit = Counter()

    parts = sorted(RAW_1110_DIR.glob("part-*.bin.gz"))
    print(f"[ladder_data] Scanning {len(parts)} shards for Bronze..Master+ opponents & Reaper runs ...", flush=True)

    with reaper_runs_path.open("w", encoding="utf-8") as rfout:
        for pi, sp in enumerate(parts, 1):
            for row in dc.iter_part_blob_rows(sp.read_bytes()):
                audit["raw_runs"] += 1
                if str(row.get("entry_version")) != "1.1.10":
                    continue
                if str(row.get("pool") or "ranked") == "party":
                    continue
                key = str(row.get("corpus_key") or run_key(row))
                if key in seen_runs or key in old_bad_r:
                    continue
                pid = row.get("player_id")
                group = ("player:" + str(pid)) if pid else ("run:" + key)
                if group in old_bad_g:
                    continue
                seen_runs.add(key)

                rounds = row.get("rounds") or []
                n_rnd = len(rounds)
                if n_rnd == 0:
                    continue
                rating = float(row.get("rating") or 0.0)
                tier = _tier_of(rating)
                cls = int(row.get("class", -1))
                dt = _extract_date(row)
                bkt = _det_bucket(group)

                if bkt < 900:
                    # === TRAIN SPLIT (90%) ===
                    # 1. Sample rounds into ranked opponent bank (reservoir-like cap later, keep up to 4 diverse rounds/run)
                    if tier == "master_plus":
                        pick_r = list(range(1, min(18, n_rnd) + 1))
                    else:
                        # Pick up to 4 rounds per run spanning early/mid/late for huge opponent diversity without RAM bloat
                        pick_r = []
                        for band in (range(1, min(6, n_rnd) + 1), range(7, min(12, n_rnd) + 1), range(13, min(15, n_rnd) + 1), range(16, min(18, n_rnd) + 1)):
                            bl = list(band)
                            if bl:
                                pick_r.append(rng.choice(bl))

                    # Check if we still need more for this tier to save decode CPU (allow 2x over-collect for random subsampling)
                    need_opp = any(len(train_opps[tier][r]) < max_per_round_tier * 2 for r in pick_r)
                    # 2. If Reaper Diamond+/Master+ run (cls == 1 and rating >= 300), decode ALL rounds for continuous trajectory!
                    is_reaper_traj = (cls == 1 and rating >= 300.0 and n_rnd >= 6)

                    if is_reaper_traj:
                        traj_rounds = []
                        ok_all = True
                        for rno in range(1, min(18, n_rnd) + 1):
                            st = _decode_round_state(row, rno, imap, db, cat, role="train_reaper_traj", group=group, dt=dt)
                            if st is None:
                                ok_all = False
                                break
                            traj_rounds.append(st)
                            if rno in pick_r and len(train_opps[tier][rno]) < max_per_round_tier * 2:
                                train_opps[tier][rno].append(st)
                        if ok_all and len(traj_rounds) >= 6:
                            results = [int(x) for x in (row.get("results") or [])[: len(traj_rounds)]]
                            rfout.write(json.dumps({
                                "run": key,
                                "group": group,
                                "rating": rating,
                                "tier": tier,
                                "n_rounds": len(traj_rounds),
                                "results": results,
                                "total_wins": sum(1 for x in results if x == 0),
                                "rounds": [
                                    {
                                        "round": s["round"],
                                        "health_override": s["health_override"],
                                        "snapshot_stamina": s["snapshot_stamina"],
                                        "prior_wins": s["prior_wins"],
                                        "items": s["items"],
                                    }
                                    for s in traj_rounds
                                ],
                            }, separators=(",", ":")) + "\n")
                            n_reaper_runs += 1
                            n_reaper_rounds += len(traj_rounds)
                    elif need_opp:
                        for rno in pick_r:
                            if len(train_opps[tier][rno]) >= max_per_round_tier * 2:
                                continue
                            st = _decode_round_state(row, rno, imap, db, cat, role=f"ladder_{tier}", group=group, dt=dt)
                            if st is not None:
                                train_opps[tier][rno].append(st)
                elif 935 <= bkt < 950:
                    # === UNSEEN DEV CONFIRM OPPONENTS (1.5% player split, identical to dev_1_1_10_confirm!) ===
                    if any(len(dev_opps[tier][r]) < 250 for r in range(1, min(18, n_rnd) + 1)):
                        for rno in range(1, min(18, n_rnd) + 1):
                            if len(dev_opps[tier][rno]) >= 250:
                                continue
                            st = _decode_round_state(row, rno, imap, db, cat, role=f"dev_confirm_{tier}", group=group, dt=dt)
                            if st is not None:
                                dev_opps[tier][rno].append(st)

            if pi % 6 == 0 or pi == len(parts):
                counts_s = " ".join(f"{t[:3]}={sum(len(v) for v in train_opps[t].values())}" for t, _, _ in RANK_TIERS)
                print(f"  part {pi:2d}/{len(parts)} | {counts_s} | reaper_runs={n_reaper_runs:,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Subsample cleanly & verify ZERO leakage
    manifest_tiers = {}
    all_train_groups = set()
    for tier, _, _ in RANK_TIERS:
        rows_out: List[dict] = []
        per_r = {}
        for rno in range(1, 19):
            lst = train_opps[tier].get(rno, [])
            rng.shuffle(lst)
            kept = lst[:max_per_round_tier]
            rows_out.extend(kept)
            per_r[str(rno)] = len(kept)
            for x in kept:
                all_train_groups.add(str(x["group"]))
        (LADDER_DIR / f"{tier}.json").write_text(json.dumps(rows_out, separators=(",", ":")), encoding="utf-8")
        manifest_tiers[tier] = {"total": len(rows_out), "min_per_round": min(per_r.values()), "r16_18": sum(per_r[str(r)] for r in (16, 17, 18))}

    # Save dev confirm by tier (Bronze..Master+)
    dev_out = {}
    dev_groups = set()
    for tier, _, _ in RANK_TIERS:
        t_rows = []
        for rno in range(1, 19):
            lst = dev_opps[tier].get(rno, [])
            rng.shuffle(lst)
            t_rows.extend(lst[:200])
            for x in lst[:200]:
                dev_groups.add(str(x["group"]))
        dev_out[tier] = t_rows
    (LADDER_DIR / "dev_confirm_by_tier.json").write_text(json.dumps(dev_out, separators=(",", ":")), encoding="utf-8")

    # Strict zero-leakage assertions
    leaks = {
        "train_ladder_vs_old_sealed": len(all_train_groups & old_bad_g),
        "train_ladder_vs_1110_dev_ho": len(all_train_groups & sealed_1110_g),
        "train_ladder_vs_dev_tier_confirm": len(all_train_groups & dev_groups),
    }
    if any(v != 0 for v in leaks.values()):
        raise RuntimeError(f"LEAKAGE DETECTED IN LADDER BANKS: {leaks}")

    manifest = {
        "train_tiers": manifest_tiers,
        "dev_confirm_counts": {t: len(v) for t, v in dev_out.items()},
        "reaper_trajectories": {"runs": n_reaper_runs, "rounds": n_reaper_rounds, "path": str(reaper_runs_path)},
        "zero_leakage": leaks,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    (BUY_OUT_DIR / "ladder_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[ladder_data] BUILT SUCCESSFULLY:\n" + json.dumps(manifest, indent=2), flush=True)
    return manifest


if __name__ == "__main__":
    build_all()
