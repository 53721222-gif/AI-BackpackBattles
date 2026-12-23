"""Strict player-isolated 1.1.10 corpus builder from data/bpb_1_1_10 (bpb.iotun.com).

Produces under output/backpack_v3/corpus_1110/:
- train_boards.json        (~50k high-value Diamond+/Master+/GM+ 1.1.10 boards, heavy R13-18 / R16-18)
- train_opponents.json     (~75k diverse Diamond+/Master+ 1.1.10 opponents across all rounds 1-18)
- dev_1_1_10_refs.json     (240 boards: R1-12: 48, R13-15: 64, R16-18: 128, balanced 7 classes)
- dev_1_1_10_search.json   (player-disjoint search opponents for dev_1_1_10)
- dev_1_1_10_confirm.json  (player-disjoint confirmation opponents for dev_1_1_10)
- heldout_1_1_10_refs.json (400 sealed boards: R1-12: 96, R13-15: 112, R16-18: 192, balanced 7 classes)
- heldout_1_1_10_search.json
- heldout_1_1_10_confirm.json
- train_boards_wr_32f.json (32-fight real v0.7.6 combat WR for every board in train_boards.json)
- manifest.json            (counts + full zero-leakage audit report)
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

from backpack_ai.snapshots import CLASS_NAMES, decode_entries, run_key
from engine.data import load_items
from backpack_v3 import OUTPUT_V3_DIR, ROOT
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.legality import is_valid_layout_v3
from backpack_v3.sim_backend import (
    PackedOpponentCache,
    evaluate_candidates_batch,
    get_v3_simulator,
)
from backpack_v3.splits import build_crn_schedule, load_benchmark_split, match_opponents_v3

RAW_1110_DIR = ROOT / "data" / "bpb_1_1_10"
CORPUS_1110_DIR = OUTPUT_V3_DIR / "corpus_1110"

_DATE_RE = re.compile(r"(20\d{2})(\d{2})(\d{2})")


def _det_bucket(group: str) -> int:
    h = hashlib.sha256(f"bpb_1_1_10_split_v1:{group}".encode("utf-8")).hexdigest()
    return int(h[:8], 16) % 1000


def _det_hash(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()


def _extract_date(row: dict) -> str:
    ts = row.get("timestamp_ms")
    if ts is not None:
        try:
            return datetime.fromtimestamp(float(ts) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        except Exception:
            pass
    for snap in (row.get("snapshots") or ()):
        m = _DATE_RE.search(str(snap))
        if m:
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return "2026-11-26"


def _load_1110_index_map() -> dict:
    imap = json.loads((ROOT / "assets" / "item_index_map.json").read_bytes())
    # 1.1.10 added Time Pendant at gid 518 (matches v0.7.6 gd_core_runtime.json 519 items)
    if "518" not in imap["index_to_name"]:
        imap["index_to_name"]["518"] = "Time Pendant"
        imap["total_items"] = max(int(imap.get("total_items", 518)), 519)
    return imap


def _decode_round_state(
    row: dict,
    round_no: int,
    imap: dict,
    db: dict,
    cat,
    *,
    role: str,
    group: str,
    dt: str,
) -> Optional[dict]:
    rounds = row.get("rounds") or []
    if round_no < 1 or round_no > len(rounds):
        return None
    rd = rounds[round_no - 1]
    if not rd or not rd.get("items"):
        return None
    cls = int(row.get("class", -1))
    if not 0 <= cls < len(CLASS_NAMES):
        return None
    try:
        entries = decode_entries(rd.get("items") or [], imap, db)
    except Exception:
        return None
    key = str(row.get("corpus_key") or run_key(row))
    results = row.get("results") or []
    prior_wins = (
        sum(int(res) == 0 for res in results[: round_no - 1])
        if len(results) >= round_no - 1
        else None
    )
    st = {
        "schema": 2,
        "version": 2,
        "game_version": "1.1.10",
        "run": key,
        "split": role,
        "name": f"{key}:r{round_no}",
        "character": CLASS_NAMES[cls],
        "round": int(round_no),
        "board": [7, 9],
        "health_override": int(rd["health"]),
        "base_max_stamina": 5,
        "snapshot_stamina": float(rd["stamina"]),
        "class_modifiers": {"stamina": float(rd["stamina"])},
        "items": entries,
        "storage": [],
        "group": group,
        "date": dt,
        "rating": float(row.get("rating") or 0.0),
        "prior_wins": prior_wins,
        "source_tag": "iotun_1110",
    }
    if not is_valid_layout_v3(st, cat):
        return None
    return st


def _load_old_sealed_identities() -> Tuple[set, set]:
    bad_g, bad_r = set(), set()
    for sp_name in ("dev_v3", "heldout"):
        sp = load_benchmark_split(sp_name)
        for k in ("references", "search_opponents", "confirm_opponents"):
            for r in sp[k]:
                if r.get("group"):
                    bad_g.add(str(r["group"]))
                if r.get("run"):
                    bad_r.add(str(r["run"]))
    return bad_g, bad_r


def _stratified_pick_high_rank(
    rows: Sequence[dict],
    target: int,
    seed: int,
    *,
    prefer_high_rating: bool = True,
    max_per_run: int = 1,
) -> List[dict]:
    """Balanced pick across (character, round), prioritizing Master+/high-rating runs."""
    buckets: Dict[Tuple[str, int], List[dict]] = defaultdict(list)
    for r in rows:
        buckets[(str(r["character"]), int(r["round"]))].append(r)
    for b in buckets.values():
        if prefer_high_rating:
            # Sort so Master+/GM+ come first (pop() takes from end), tie-break deterministically
            b.sort(key=lambda x: (int(float(x.get("rating") or 0) >= 400.0), round(float(x.get("rating") or 0), 1), _det_hash(seed, str(x["name"]))))
        else:
            b.sort(key=lambda x: _det_hash(seed, str(x["name"])))

    keys = sorted(buckets.keys())
    picked: List[dict] = []
    run_cnt: Counter = Counter()
    while len(picked) < target:
        progressed = False
        for k in keys:
            b = buckets[k]
            while b:
                cand = b.pop()
                rk = str(cand.get("run") or cand["name"])
                if run_cnt[rk] >= max_per_run:
                    continue
                run_cnt[rk] += 1
                picked.append(cand)
                progressed = True
                break
            if len(picked) >= target:
                break
        if not progressed:
            break
    return picked


def build_1110_corpus(seed: int = 20261213) -> dict:
    CORPUS_1110_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    spec = importlib.util.spec_from_file_location("iotun_decode", RAW_1110_DIR / "decode_corpus.py")
    dc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dc)

    imap = _load_1110_index_map()
    db = load_items()
    cat = get_catalog_v3()
    old_bad_g, old_bad_r = _load_old_sealed_identities()

    rng = random.Random(seed)
    audit = Counter()

    # Containers by split
    # Train: split into Master+ (keep all!) and Diamond buckets
    tr_master_r16: List[dict] = []
    tr_master_r13_15: List[dict] = []
    tr_master_r1_12: List[dict] = []
    tr_dia_r16: List[dict] = []
    tr_dia_r13_15: List[dict] = []
    tr_dia_r1_12: List[dict] = []
    tr_opp_by_rnd: Dict[int, List[dict]] = defaultdict(list)

    dev_ref_cands: List[dict] = []
    dev_search_opps: List[dict] = []
    dev_confirm_opps: List[dict] = []

    ho_ref_cands: List[dict] = []
    ho_search_opps: List[dict] = []
    ho_confirm_opps: List[dict] = []

    seen_runs = set()
    parts = sorted(RAW_1110_DIR.glob("part-*.bin.gz"))
    print(f"[corpus_1110] Scanning {len(parts)} shards from {RAW_1110_DIR} ...", flush=True)

    for pi, sp in enumerate(parts, 1):
        for row in dc.iter_part_blob_rows(sp.read_bytes()):
            audit["raw_runs"] += 1
            if not row.get("main_pool") or str(row.get("entry_version")) != "1.1.10":
                audit["skip_non_main"] += 1
                continue
            rating = float(row.get("rating") or 0.0)
            if rating < 300.0:
                audit["skip_low_rating"] += 1
                continue
            key = str(row.get("corpus_key") or run_key(row))
            if key in seen_runs or key in old_bad_r:
                audit["skip_dup_or_old"] += 1
                continue
            pid = row.get("player_id")
            group = ("player:" + str(pid)) if pid else ("run:" + key)
            if group in old_bad_g:
                audit["skip_old_group"] += 1
                continue
            seen_runs.add(key)

            rounds = row.get("rounds") or []
            n_rnd = len(rounds)
            if n_rnd == 0:
                continue
            dt = _extract_date(row)
            bkt = _det_bucket(group)

            if bkt < 900:
                # === TRAIN (90%) ===
                is_master = rating >= 400.0
                # For Master+ runs: decode ALL R13-18 rounds + 1 random R1-12 round
                if is_master:
                    pick_r = list(range(13, min(18, n_rnd) + 1))
                    early_r = [r for r in range(1, min(12, n_rnd) + 1)]
                    if early_r:
                        pick_r.append(rng.choice(early_r))
                else:
                    # For Diamond runs: pick up to 2 R16-18 rounds + 1 R13-15 + 1 R1-12 (fast, huge diversity!)
                    pick_r = []
                    r16_list = [r for r in range(16, min(18, n_rnd) + 1)]
                    if r16_list:
                        rng.shuffle(r16_list)
                        pick_r.extend(r16_list[:2])
                    r13_list = [r for r in range(13, min(15, n_rnd) + 1)]
                    if r13_list:
                        pick_r.append(rng.choice(r13_list))
                    r1_list = [r for r in range(1, min(12, n_rnd) + 1)]
                    if r1_list:
                        pick_r.append(rng.choice(r1_list))

                for rno in pick_r:
                    st = _decode_round_state(row, rno, imap, db, cat, role="train_1110", group=group, dt=dt)
                    if st is None:
                        audit["invalid_board"] += 1
                        continue
                    audit["decoded_train"] += 1
                    tr_opp_by_rnd[rno].append(st)
                    if is_master:
                        if rno >= 16:
                            tr_master_r16.append(st)
                        elif rno >= 13:
                            tr_master_r13_15.append(st)
                        else:
                            tr_master_r1_12.append(st)
                    else:
                        if rno >= 16:
                            tr_dia_r16.append(st)
                        elif rno >= 13:
                            tr_dia_r13_15.append(st)
                        else:
                            tr_dia_r1_12.append(st)

            elif bkt < 920:
                # === DEV_1_1_10 REFERENCES (2.0%) ===
                # Decode representative rounds per run (late R16-18, mid R13-15, early R1-12)
                for band in (range(16, min(18, n_rnd) + 1), range(13, min(15, n_rnd) + 1), range(1, min(12, n_rnd) + 1)):
                    blist = list(band)
                    if not blist:
                        continue
                    rno = blist[-1] if blist[0] >= 16 else rng.choice(blist)
                    st = _decode_round_state(row, rno, imap, db, cat, role="dev_1110_ref", group=group, dt=dt)
                    if st is not None:
                        dev_ref_cands.append(st)
            elif bkt < 935:
                # === DEV_1_1_10 SEARCH OPPONENTS (1.5%) ===
                for rno in range(1, min(18, n_rnd) + 1):
                    st = _decode_round_state(row, rno, imap, db, cat, role="dev_1110_search", group=group, dt=dt)
                    if st is not None:
                        dev_search_opps.append(st)
            elif bkt < 950:
                # === DEV_1_1_10 CONFIRM OPPONENTS (1.5%) ===
                for rno in range(1, min(18, n_rnd) + 1):
                    st = _decode_round_state(row, rno, imap, db, cat, role="dev_1110_confirm", group=group, dt=dt)
                    if st is not None:
                        dev_confirm_opps.append(st)
            elif bkt < 970:
                # === HELDOUT_1_1_10 REFERENCES (2.0%) ===
                for band in (range(16, min(18, n_rnd) + 1), range(13, min(15, n_rnd) + 1), range(1, min(12, n_rnd) + 1)):
                    blist = list(band)
                    if not blist:
                        continue
                    rno = blist[-1] if blist[0] >= 16 else rng.choice(blist)
                    st = _decode_round_state(row, rno, imap, db, cat, role="heldout_1110_ref", group=group, dt=dt)
                    if st is not None:
                        ho_ref_cands.append(st)
            elif bkt < 985:
                # === HELDOUT_1_1_10 SEARCH OPPONENTS (1.5%) ===
                for rno in range(1, min(18, n_rnd) + 1):
                    st = _decode_round_state(row, rno, imap, db, cat, role="heldout_1110_search", group=group, dt=dt)
                    if st is not None:
                        ho_search_opps.append(st)
            else:
                # === HELDOUT_1_1_10 CONFIRM OPPONENTS (1.5%) ===
                for rno in range(1, min(18, n_rnd) + 1):
                    st = _decode_round_state(row, rno, imap, db, cat, role="heldout_1110_confirm", group=group, dt=dt)
                    if st is not None:
                        ho_confirm_opps.append(st)

        if pi % 6 == 0 or pi == len(parts):
            print(
                f"  part {pi:2d}/{len(parts)} | tr_mas_r16={len(tr_master_r16):,} tr_dia_r16={len(tr_dia_r16):,} "
                f"dev_ref={len(dev_ref_cands):,} ho_ref={len(ho_ref_cands):,} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    # Assemble curated train_boards (~50,000 boards: ALL Master+ plus stratified Diamond)
    train_boards: List[dict] = []
    train_boards.extend(tr_master_r16)
    train_boards.extend(tr_master_r13_15)
    train_boards.extend(tr_master_r1_12)
    train_boards.extend(_stratified_pick_high_rank(tr_dia_r16, 22000, seed + 1, prefer_high_rating=False, max_per_run=2))
    train_boards.extend(_stratified_pick_high_rank(tr_dia_r13_15, 11000, seed + 2, prefer_high_rating=False, max_per_run=1))
    train_boards.extend(_stratified_pick_high_rank(tr_dia_r1_12, 8000, seed + 3, prefer_high_rating=False, max_per_run=1))

    # Deduplicate by name
    seen_tb = set()
    uniq_tb = []
    for b in train_boards:
        if b["name"] not in seen_tb:
            seen_tb.add(b["name"])
            uniq_tb.append(b)
    train_boards = uniq_tb

    # Assemble train_opponents (~72k across all 18 rounds, capped at 4500/round so memory stays fast)
    train_opponents: List[dict] = []
    for rno in range(1, 19):
        pool_r = tr_opp_by_rnd.get(rno, [])
        rng.shuffle(pool_r)
        train_opponents.extend(pool_r[:4500])

    # Assemble dev_1_1_10 (240 boards: R1-12: 48, R13-15: 64, R16-18: 128)
    dev_r1_12 = _stratified_pick_high_rank([b for b in dev_ref_cands if b["round"] <= 12], 48, seed + 11, prefer_high_rating=True, max_per_run=1)
    dev_r13_15 = _stratified_pick_high_rank([b for b in dev_ref_cands if 13 <= b["round"] <= 15], 64, seed + 12, prefer_high_rating=True, max_per_run=1)
    dev_r16_18 = _stratified_pick_high_rank([b for b in dev_ref_cands if b["round"] >= 16], 128, seed + 13, prefer_high_rating=True, max_per_run=1)
    dev_refs = dev_r1_12 + dev_r13_15 + dev_r16_18

    # Assemble heldout_1_1_10 (400 boards: R1-12: 96, R13-15: 112, R16-18: 192)
    ho_r1_12 = _stratified_pick_high_rank([b for b in ho_ref_cands if b["round"] <= 12], 96, seed + 21, prefer_high_rating=True, max_per_run=1)
    ho_r13_15 = _stratified_pick_high_rank([b for b in ho_ref_cands if 13 <= b["round"] <= 15], 112, seed + 22, prefer_high_rating=True, max_per_run=1)
    ho_r16_18 = _stratified_pick_high_rank([b for b in ho_ref_cands if b["round"] >= 16], 192, seed + 23, prefer_high_rating=True, max_per_run=1)
    ho_refs = ho_r1_12 + ho_r13_15 + ho_r16_18

    # Strict zero-leakage verification across ALL groups (new + old!)
    def _grps(rows):
        return {str(r["group"]) for r in rows if r.get("group")}

    g_tr = _grps(train_boards) | _grps(train_opponents)
    g_dr = _grps(dev_refs)
    g_ds = _grps(dev_search_opps)
    g_dc = _grps(dev_confirm_opps)
    g_hr = _grps(ho_refs)
    g_hs = _grps(ho_search_opps)
    g_hc = _grps(ho_confirm_opps)

    pairs = {
        "train_vs_dev_ref": len(g_tr & g_dr),
        "train_vs_dev_search": len(g_tr & g_ds),
        "train_vs_dev_confirm": len(g_tr & g_dc),
        "train_vs_ho_ref": len(g_tr & g_hr),
        "train_vs_ho_search": len(g_tr & g_hs),
        "train_vs_ho_confirm": len(g_tr & g_hc),
        "dev_ref_vs_dev_search": len(g_dr & g_ds),
        "dev_ref_vs_dev_confirm": len(g_dr & g_dc),
        "dev_search_vs_dev_confirm": len(g_ds & g_dc),
        "ho_ref_vs_ho_search": len(g_hr & g_hs),
        "ho_ref_vs_ho_confirm": len(g_hr & g_hc),
        "ho_search_vs_ho_confirm": len(g_hs & g_hc),
        "dev_all_vs_ho_all": len((g_dr | g_ds | g_dc) & (g_hr | g_hs | g_hc)),
        "new_all_vs_old_sealed": len((g_tr | g_dr | g_ds | g_dc | g_hr | g_hs | g_hc) & old_bad_g),
    }
    if any(v != 0 for v in pairs.values()):
        raise RuntimeError(f"LEAKAGE DETECTED IN 1.1.10 SPLITS: {pairs}")

    # Persist JSONs
    def _dump(name: str, obj) -> None:
        (CORPUS_1110_DIR / name).write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")

    _dump("train_boards.json", train_boards)
    _dump("train_opponents.json", train_opponents)
    _dump("dev_1_1_10_refs.json", dev_refs)
    _dump("dev_1_1_10_search.json", dev_search_opps)
    _dump("dev_1_1_10_confirm.json", dev_confirm_opps)
    _dump("heldout_1_1_10_refs.json", ho_refs)
    _dump("heldout_1_1_10_search.json", ho_search_opps)
    _dump("heldout_1_1_10_confirm.json", ho_confirm_opps)

    manifest = {
        "source": "bpb.iotun.com share-e0b1b232106f511f (1.1.10)",
        "n_train_boards": len(train_boards),
        "n_train_boards_r16": sum(1 for b in train_boards if b["round"] >= 16),
        "n_train_boards_master": sum(1 for b in train_boards if b["rating"] >= 400.0),
        "n_train_boards_master_r16": sum(1 for b in train_boards if b["rating"] >= 400.0 and b["round"] >= 16),
        "train_r16_by_class": dict(Counter(b["character"] for b in train_boards if b["round"] >= 16)),
        "n_train_opponents": len(train_opponents),
        "n_dev_refs": len(dev_refs),
        "dev_refs_r16_by_class": dict(Counter(b["character"] for b in dev_refs if b["round"] >= 16)),
        "n_dev_search_opps": len(dev_search_opps),
        "n_dev_confirm_opps": len(dev_confirm_opps),
        "n_ho_refs": len(ho_refs),
        "ho_refs_r16_by_class": dict(Counter(b["character"] for b in ho_refs if b["round"] >= 16)),
        "n_ho_search_opps": len(ho_search_opps),
        "n_ho_confirm_opps": len(ho_confirm_opps),
        "zero_leakage_checks": pairs,
        "audit": dict(audit),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    (CORPUS_1110_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[corpus_1110] BUILT SUCCESSFULLY:\n" + json.dumps(manifest, indent=2), flush=True)
    return manifest


def score_1110_train_boards_wr(n_fights: int = 32, n_threads: int = 20, seed: int = 20261213) -> Path:
    """Batch-score all train_boards_1110 against matched 1.1.10 opponents in v0.7.6 (32 fights/board)."""
    out_path = CORPUS_1110_DIR / f"train_boards_wr_{n_fights}f.json"
    if out_path.exists():
        print(f"[score_1110] Cache exists: {out_path}", flush=True)
        return out_path

    boards = json.loads((CORPUS_1110_DIR / "train_boards.json").read_bytes())
    opps = json.loads((CORPUS_1110_DIR / "train_opponents.json").read_bytes())
    opp_by_rnd: Dict[int, List[dict]] = defaultdict(list)
    for o in opps:
        opp_by_rnd[int(o["round"])].append(o)

    cat = get_catalog_v3()
    sim = get_v3_simulator()
    cache = PackedOpponentCache(sim, cat.bag_keys)

    # Group boards by round so we reuse one 32-opponent packed schedule per batch (super fast!)
    by_rnd: Dict[int, List[dict]] = defaultdict(list)
    for b in boards:
        by_rnd[int(b["round"])].append(b)

    wr_map: Dict[str, float] = {}
    t0 = time.perf_counter()
    done = 0
    rng = random.Random(seed)

    for rnd in sorted(by_rnd.keys()):
        b_list = by_rnd[rnd]
        o_pool = opp_by_rnd.get(rnd, [])
        if not o_pool:
            continue
        # Score in batches of 128 boards against fresh 32-opponent random schedules from same round
        # (ensuring zero self-match by checking group; if rare overlap, opponent pool has 3000-4500 boards so <0.1%)
        bsz = 128
        for i in range(0, len(b_list), bsz):
            batch = b_list[i : i + bsz]
            b_groups = {b["group"] for b in batch}
            # Pick 32 opponents disjoint from the entire batch of 128 boards
            picked_opps = []
            tries = 0
            while len(picked_opps) < n_fights and tries < n_fights * 8:
                tries += 1
                o = o_pool[rng.randrange(len(o_pool))]
                if o["group"] not in b_groups:
                    picked_opps.append(o)
            if len(picked_opps) < n_fights:
                picked_opps = [o_pool[rng.randrange(len(o_pool))] for _ in range(n_fights)]
            sched = build_crn_schedule(picked_opps, n_fights, seed + rnd * 10000 + i)
            res = evaluate_candidates_batch(
                batch[0], batch, sched, bag_keys=cat.bag_keys, opp_cache=cache, n_threads=n_threads
            )
            for b, r in zip(batch, res):
                wr_map[str(b["name"])] = round(float(r["win_rate"]), 4)
            done += len(batch)
            if done % 5120 < bsz or done == len(boards):
                dt = time.perf_counter() - t0
                fps = (done * n_fights) / max(1e-6, dt)
                print(
                    f"[score_1110] {done:5d}/{len(boards)} boards ({done*n_fights:,} fights) | "
                    f"{fps:,.0f} fights/s | wall={dt:.1f}s",
                    flush=True,
                )

    out_path.write_text(json.dumps(wr_map, separators=(",", ":")), encoding="utf-8")
    print(f"[score_1110] Saved {len(wr_map):,} WR labels to {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-score", action="store_true")
    ap.add_argument("--n-fights", type=int, default=32)
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()
    if not args.skip_build:
        build_1110_corpus(seed=args.seed)
    if not args.skip_score:
        score_1110_train_boards_wr(n_fights=args.n_fights, n_threads=args.threads, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
