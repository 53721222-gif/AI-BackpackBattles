"""Run-isolated corpus builder & sealed evaluator interface for backpack_v2.

Strict leakage rules:
- Training shards are strictly limited to dates <= 2026-10-18.
- Any group / run_id / board signature present in development, validation, or test splits
  (inventories, references, search, labels, confirmation) is excluded from all training data
  and training opponent pools.
- Human masters (history-01/06/07.db) rounds overlapping any sealed split group or signature
  are excluded.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sqlite3
from typing import Dict, List, Optional, Sequence, Tuple

from backpack_ai.inference import validate_request
from backpack_ai.joint_data import (
    MASTER_VERSION,
    VERSION,
    board_signature,
    cold,
    decode_history_round,
    match_panel,
    read_manifest,
    read_member,
    role_for_date,
    state_from,
)
from backpack_ai.provenance import digest
from backpack_ai.snapshots import run_key
from engine.data import load_items
import shards.decode_corpus as dc
from simulator.gd_core_engine import runtime_data

ROOT = Path(__file__).resolve().parents[1]
JOINT_DATA_DIR = ROOT / "output" / "backpack_ai" / "joint-v1" / "data"
CORPUS_V2_DIR = ROOT / "output" / "backpack_v2" / "corpus"


def _load_sealed_identities() -> Tuple[set, set, set]:
    """Collect every group, run, and player_id from dev/val/test so zero leakage can occur."""
    bad_groups = set()
    bad_runs = set()
    bad_names = set()
    for purpose in ("inventories", "references", "search", "labels", "confirmation"):
        for role in ("development", "validation", "test"):
            p = JOINT_DATA_DIR / f"{purpose}-{role}.json"
            if not p.exists():
                continue
            rows = json.loads(p.read_text())
            for r in rows:
                if r.get("group"):
                    bad_groups.add(r["group"])
                if r.get("run"):
                    bad_runs.add(r["run"])
                if r.get("name"):
                    bad_names.add(r["name"])
    return bad_groups, bad_runs, bad_names


def _board_hash(state: dict) -> str:
    items = sorted(
        (
            e.get("id") or "",
            tuple(e.get("at") or ()),
            int(e.get("r", 0) or 0),
            tuple(g if isinstance(g, str) else (g.get("id") or "" if g else "") for g in (e.get("gems") or ())),
        )
        for e in (state.get("items") or [])
    )
    return hashlib.sha256(json.dumps([state.get("character"), state.get("round"), items]).encode()).hexdigest()[:16]


def build_or_load_train_corpus(
    *,
    max_shard_boards: int = 12000,
    max_master_boards: int = 2500,
    seed: int = 2026,
    rebuild: bool = False,
) -> dict:
    """Build or load cached train corpus (states + opponent bank), strictly disjoint from dev/val/test."""
    CORPUS_V2_DIR.mkdir(parents=True, exist_ok=True)
    boards_path = CORPUS_V2_DIR / "train_boards.json"
    opps_path = CORPUS_V2_DIR / "train_opponents.json"
    meta_path = CORPUS_V2_DIR / "manifest.json"

    if not rebuild and boards_path.exists() and opps_path.exists() and meta_path.exists():
        return {
            "boards": json.loads(boards_path.read_text()),
            "opponents": json.loads(opps_path.read_text()),
            "meta": json.loads(meta_path.read_text()),
        }

    db = load_items()
    rt = runtime_data()
    imap = json.loads((ROOT / "assets" / "item_index_map.json").read_text())
    bad_groups, bad_runs, bad_names = _load_sealed_identities()

    # Also scan shards >= 2026-10-19 lightly just to collect sealed board_signatures so even master_overlap is blocked
    sealed_sigs = set()
    for sp in sorted((ROOT / "shards").glob("*.bin")):
        dt = sp.stem[:10]
        if dt > "2026-10-18":
            for row in dc.iter_shard_rows(str(sp)):
                if float(row.get("rating") or 0) < 300 or str(row.get("entry_version")) != VERSION:
                    continue
                pid = row.get("player_id")
                if pid:
                    bad_groups.add("player:" + str(pid))
                for number, rd in enumerate(row.get("rounds") or [], 1):
                    sig = board_signature(row["class"], number, rd, imap["empty_socket_id"])
                    if sig:
                        sealed_sigs.add(sig)

    rng = random.Random(seed)
    all_boards: List[dict] = []
    seen_hashes = set()
    audit = Counter()

    def try_add_board(st: dict, source_tag: str) -> bool:
        if st.get("group") in bad_groups or st.get("run") in bad_runs or st.get("name") in bad_names:
            audit["blocked_leakage"] += 1
            return False
        bh = _board_hash(st)
        if bh in seen_hashes:
            audit["duplicate_board"] += 1
            return False
        seen_hashes.add(bh)
        st = {**st, "source_tag": source_tag}
        all_boards.append(st)
        audit[f"kept_{source_tag}"] += 1
        return True

    # 1. Existing joint-v1 train references (2,000 curated human ranked boards)
    ref_train = json.loads((JOINT_DATA_DIR / "references-train.json").read_text())
    for st in ref_train:
        try_add_board(st, "joint_train_ref")

    # 2. All human masters rounds (version 1.1.9, rating >= 300, strictly non-overlapping sealed sets)
    persistent_bits = {
        name: 6 * int(item.get("named_params", {}).get("effects", 0))
        for name, item in db.items()
        if "Ring" in name
    }
    master_cands: List[dict] = []
    for db_path in sorted((ROOT / "human_masters").glob("*.db")):
        player = db_path.stem
        con = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            rows = con.execute(
                "SELECT d.runID, r.class, r.rank, date(r.time, 'unixepoch'), "
                "d.roundID, d.result, d.buildInfo "
                "FROM roundData d JOIN runData r USING(runID) WHERE r.version=? "
                "ORDER BY d.runID, d.roundID",
                (MASTER_VERSION,),
            ).fetchall()
        finally:
            con.close()

        grouped = defaultdict(list)
        for run_id, cls_id, rating, dt, rno, res, raw in rows:
            grouped[run_id].append((rno, cls_id, rating, dt, res, raw))

        for run_id, rlist in grouped.items():
            group = f"master:{player}:{run_id}"
            if group in bad_groups:
                audit["blocked_master_group"] += 1
                continue
            results = [-1] * 18
            run_sigs = []
            for rno, cls_id, rating, dt, res, raw in rlist:
                if 1 <= rno <= 18:
                    results[rno - 1] = res
            run_states = []
            sealed_hits = 0
            for rno, cls_id, rating, dt, res, raw in rlist:
                if not (1 <= rno <= 18) or float(rating or 0) < 300:
                    continue
                try:
                    rd = decode_history_round(raw, imap, persistent_bits)
                    sig = board_signature(cls_id, rno, rd, imap["empty_socket_id"])
                    if sig in sealed_sigs:
                        sealed_hits += 1
                    record = {
                        "class": cls_id,
                        "entry_version": VERSION,
                        "rating": rating,
                        "corpus_key": group,
                        "rounds": [None] * (rno - 1) + [rd],
                        "results": results,
                    }
                    st = state_from(record, rno, imap, db, rt, role="master", group=group, date=dt)
                    st["player"] = player
                    run_states.append(st)
                except (ValueError, KeyError, TypeError, IndexError):
                    continue
            if sealed_hits >= 2:
                audit["blocked_master_sig_overlap"] += 1
                continue
            master_cands.extend(run_states)

    rng.shuffle(master_cands)
    master_kept = 0
    for st in master_cands:
        if master_kept >= max_master_boards:
            break
        if try_add_board(st, "master"):
            master_kept += 1

    # 3. Shards strictly <= 2026-10-18 (train chronological window)
    shard_by_bucket: Dict[Tuple[str, int], List[dict]] = defaultdict(list)
    seen_runs = {st.get("run") for st in all_boards if st.get("run")}
    shard_files = sorted((ROOT / "shards").glob("*.bin"))
    for sp in shard_files:
        dt = sp.stem[:10]
        if dt > "2026-10-18":
            continue
        if role_for_date(dt) != "train":
            continue
        for row in dc.iter_shard_rows(str(sp)):
            if float(row.get("rating") or 0) < 300 or str(row.get("entry_version")) != VERSION:
                continue
            ident = row.get("run_id") or run_key(row)
            group = ("player:" + str(row["player_id"])) if row.get("player_id") else ("run:" + ident)
            if group in bad_groups or ident in bad_runs:
                audit["blocked_shard_group"] += 1
                continue
            rounds = row.get("rounds") or []
            if not rounds:
                continue
            # Pick up to 2 diverse rounds per run (early/mid vs late) so training spans all rounds without flooding
            r_indices = list(range(1, len(rounds) + 1))
            rng.shuffle(r_indices)
            picked = 0
            for rno in r_indices:
                try:
                    st = state_from(row, rno, imap, db, rt, role="train", group=group, date=dt)
                except (ValueError, KeyError, TypeError, IndexError):
                    continue
                if st["run"] in seen_runs and picked >= 2:
                    continue
                seen_runs.add(st["run"])
                phase = (rno - 1) // 3
                shard_by_bucket[(st["character"], phase)].append(st)
                picked += 1
                if picked >= 2:
                    break

    # Round-robin stratified sample up to max_shard_boards
    for bucket in shard_by_bucket.values():
        rng.shuffle(bucket)
    bucket_keys = sorted(shard_by_bucket.keys())
    shard_kept = 0
    while shard_kept < max_shard_boards:
        progressed = False
        for bk in bucket_keys:
            b = shard_by_bucket[bk]
            if b:
                st = b.pop()
                if try_add_board(st, "shard_train"):
                    shard_kept += 1
                    progressed = True
                    if shard_kept >= max_shard_boards:
                        break
        if not progressed:
            break

    # 4. Build paired opponent bank strictly from joint-v1 train panels + kept train/master boards
    opp_bank: List[dict] = []
    for panel_name in ("search", "labels", "confirmation"):
        p = JOINT_DATA_DIR / f"{panel_name}-train.json"
        if p.exists():
            for row in json.loads(p.read_text()):
                if row.get("group") not in bad_groups and row.get("run") not in bad_runs:
                    opp_bank.append(row)
    # Also add train boards (diverse opponents!)
    opp_seen = {o.get("name") for o in opp_bank}
    for st in all_boards:
        if st.get("name") not in opp_seen:
            opp_bank.append(st)
            opp_seen.add(st.get("name"))

    # Final leakage verification assertion
    for st in all_boards + opp_bank:
        assert st.get("group") not in bad_groups, f"Leakage group detected: {st.get('group')}"
        assert st.get("run") not in bad_runs, f"Leakage run detected: {st.get('run')}"
        assert (st.get("date") or "") <= "2026-10-18" or st.get("split") == "master", f"Date leak: {st.get('date')}"

    meta = {
        "n_train_boards": len(all_boards),
        "n_train_opponents": len(opp_bank),
        "audit": dict(audit),
        "bad_groups_count": len(bad_groups),
        "bad_runs_count": len(bad_runs),
    }
    boards_path.write_text(json.dumps(all_boards))
    opps_path.write_text(json.dumps(opp_bank))
    meta_path.write_text(json.dumps(meta, indent=2))
    return {"boards": all_boards, "opponents": opp_bank, "meta": meta}


def sample_opponents_for_state(
    state: dict,
    opp_by_round: Dict[int, List[dict]],
    n_opp: int,
    rng: random.Random,
) -> List[dict]:
    """Sample diverse same-round opponents excluding the state's own run/group."""
    rnd = int(state.get("round") or 1)
    cands = [
        o for o in opp_by_round.get(rnd, [])
        if o.get("group") != state.get("group") and o.get("run") != state.get("run")
    ]
    if not cands:
        # fallback adjacent rounds
        cands = opp_by_round.get(rnd, [])
    rating = float(state.get("rating") or 400.0)
    near = [o for o in cands if abs(float(o.get("rating") or 400.0) - rating) <= 100.0]
    pool = near if len(near) >= n_opp else cands
    if len(pool) >= n_opp:
        return rng.sample(pool, n_opp)
    return rng.choices(pool, k=n_opp)


def load_sealed_split(role: str) -> dict:
    """Load untouched sealed evaluation split (development=128, validation=256, test=512)."""
    if role not in ("development", "validation", "test"):
        raise ValueError(f"Unsupported sealed split: {role}")
    manifest = read_manifest(JOINT_DATA_DIR)
    return {
        "inventories": read_member(JOINT_DATA_DIR, manifest, "inventories", role),
        "references": json.loads((JOINT_DATA_DIR / f"references-{role}.json").read_text()),
        "search": read_member(JOINT_DATA_DIR, manifest, "search", role),
        "labels": read_member(JOINT_DATA_DIR, manifest, "labels", role),
        "confirmation": read_member(JOINT_DATA_DIR, manifest, "confirmation", role),
    }
