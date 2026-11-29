"""Whole-game isolated high-rank human trajectory dataset (Gold..Master+, zero leakage)."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import pickle
from typing import Dict, List, Tuple

import shards.decode_corpus as dc
from backpack_ai.joint_data import VERSION, board_signature, role_for_date
from backpack_ai.snapshots import decode_entries, run_key
from backpack_v2.corpus_v2 import _load_sealed_identities
from backpack_v2.purchase_pool import seed_for
from backpack_v2.purchase_potential import tables
from backpack_v2.run_rules import RunProgress, settle_battle
from backpack_v2.shop_catalog import ShopCatalog
from engine.data import load_items

ROOT = Path(__file__).resolve().parents[1]
PRIOR_DIR = ROOT / "output" / "backpack_v2" / "human_prior"
V6_PROTOCOL = ROOT / "output" / "backpack_v2" / "stage3_3a_v6" / "protocol.json"
REAPER_CLASS_ID = 1
MIN_RATING = 120.0  # Gold+ tier boundary from Game.gd leagueThresholds


def _tier_weight(rating: float) -> float:
    if rating >= 400.0:
        return 2.8
    if rating >= 300.0:
        return 1.8
    if rating >= 200.0:
        return 1.2
    return 1.0


def _collect_eval_holdouts() -> Tuple[set, set, set]:
    bad_groups, bad_runs, bad_names = _load_sealed_identities()
    if V6_PROTOCOL.exists():
        prot = json.loads(V6_PROTOCOL.read_text())
        for key in ("confirmation", "monitor", "search", "training"):
            for grp in prot.get("groups", {}).get(key, []):
                if key != "training":
                    bad_groups.add(grp)
    # Also exclude tier-2 pool confirmation/fitness/search groups explicitly via rating >= 120,
    # and double-protect any group in v6 protocol confirmation/monitor/search.
    return bad_groups, bad_runs, bad_names


def _collect_sealed_sigs(imap: dict, bad_groups: set) -> set:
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
    return sealed_sigs


def _simulate_results(results: List[int], n_rounds: int) -> Tuple[bool, int, int, bool, List[Tuple[int, int]]]:
    """Replay real heart/win rules over recorded battle outcomes (0=win, 1=loss, 3=unplayed)."""
    if len(results) < n_rounds:
        return False, 0, 0, False, []
    played = results[:n_rounds]
    tail = results[n_rounds:]
    if any(r not in (0, 1) for r in played) or any(r != 3 for r in tail):
        return False, 0, 0, False, []
    prog = RunProgress()
    per_round: List[Tuple[int, int]] = []
    for idx, res in enumerate(played):
        per_round.append((prog.wins, prog.hearts))
        won = res == 0
        prog, _, _ = settle_battle(prog, won)
        if prog.terminated and idx < n_rounds - 1:
            return False, 0, 0, False, []
    r18_alive = (prog.rounds_played == 18 and prog.hearts > 0)
    return True, prog.wins, prog.hearts, r18_alive, per_round


def build_or_load_dataset(*, min_rating: float = MIN_RATING, rebuild: bool = False) -> dict:
    """Build or load cached Gold..Master+ Reaper trajectories with strict zero-leakage."""
    PRIOR_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = PRIOR_DIR / f"reaper_r{int(min_rating)}_v1.pkl"
    meta_path = PRIOR_DIR / f"reaper_r{int(min_rating)}_v1_meta.json"
    if not rebuild and cache_path.exists() and meta_path.exists():
        with cache_path.open("rb") as f:
            return pickle.load(f)

    db = load_items()
    imap = json.loads((ROOT / "assets" / "item_index_map.json").read_text())
    bad_groups, bad_runs, bad_names = _collect_eval_holdouts()
    sealed_sigs = _collect_sealed_sigs(imap, bad_groups)

    runs: List[dict] = []
    audit = Counter()
    seen_groups = set()
    train_groups = set()
    val_groups = set()

    for sp in sorted((ROOT / "shards").glob("*.bin")):
        dt = sp.stem[:10]
        if dt > "2026-10-18" or role_for_date(dt) != "train":
            continue
        for row in dc.iter_shard_rows(str(sp)):
            if row.get("class") != REAPER_CLASS_ID or str(row.get("entry_version")) != VERSION:
                continue
            rating = float(row.get("rating") or 0)
            if rating < min_rating:
                audit["below_min_rating"] += 1
                continue
            ident = row.get("run_id") or run_key(row)
            group = ("player:" + str(row["player_id"])) if row.get("player_id") else ("run:" + ident)
            if group in bad_groups or ident in bad_runs:
                audit["blocked_leakage_id"] += 1
                continue
            rounds = row.get("rounds") or []
            if not rounds:
                audit["empty_rounds"] += 1
                continue
            hits = sum(
                1 for no, rd in enumerate(rounds, 1)
                if board_signature(REAPER_CLASS_ID, no, rd, imap["empty_socket_id"]) in sealed_sigs
            )
            if hits >= 2:
                audit["blocked_sealed_sig"] += 1
                continue

            results = row.get("results") or []
            ok_res, final_wins, final_hearts, r18_alive, per_round = _simulate_results(results, len(rounds))
            if not ok_res:
                audit["invalid_results_seq"] += 1
                continue

            decoded_rounds = []
            ok_dec = True
            for rno, rd in enumerate(rounds, 1):
                try:
                    entries = decode_entries(rd.get("items") or [], imap, db)
                except Exception:
                    ok_dec = False
                    break
                pw, ph = per_round[rno - 1]
                decoded_rounds.append({
                    "round": rno,
                    "health": int(rd["health"]),
                    "stamina": float(rd["stamina"]),
                    "prior_wins": pw,
                    "hearts": ph,
                    "entries": entries,
                })
            if not ok_dec:
                audit["decode_error"] += 1
                continue

            split = "val" if (seed_for("human-prior-split-v1", group) % 10 == 0) else "train"
            if split == "val":
                val_groups.add(group)
            else:
                train_groups.add(group)
            seen_groups.add(group)
            audit[f"kept_{split}"] += 1

            runs.append({
                "group": group,
                "run_id": str(ident),
                "date": dt,
                "split": split,
                "rating": rating,
                "weight": _tier_weight(rating),
                "final_wins": final_wins,
                "final_rounds": len(decoded_rounds),
                "final_hearts": final_hearts,
                "r18_survived": r18_alive,
                "rounds": decoded_rounds,
            })

    assert not (train_groups & val_groups), "Whole-game split leaked between train and val"
    if V6_PROTOCOL.exists():
        prot = json.loads(V6_PROTOCOL.read_text())
        for k in ("confirmation", "monitor", "search"):
            overlap = seen_groups & set(prot.get("groups", {}).get(k, []))
            assert not overlap, f"Protocol {k} group leaked into human prior dataset: {len(overlap)}"

    # Build recipe map for transition labeling (consumed vs sold)
    cat = ShopCatalog()
    tbl = tables()
    recipes_by_fused: Dict[str, List[dict]] = defaultdict(list)
    for rec in tbl["recipes"]:
        recipes_by_fused[rec["fused"]].append(rec)

    def _types_of(key: str) -> set:
        return set(cat.items[key].types)

    def _item_counts(entries: List[dict]) -> Counter:
        c: Counter = Counter()
        for e in entries:
            c[e["id"]] += 1
            for g in e.get("gems") or []:
                if g:
                    c[g] += 1
        return c

    # Annotate transitions (added, crafted_added, sold_or_removed) on each run
    n_transitions = 0
    for run in runs:
        rds = run["rounds"]
        for i in range(len(rds) - 1):
            c1 = _item_counts(rds[i]["entries"])
            c2 = _item_counts(rds[i + 1]["entries"])
            rem = Counter(c1 - c2)
            add = Counter(c2 - c1)
            rem_left = Counter(rem)
            crafted = Counter()
            for fused_key, cnt in list(add.items()):
                if fused_key not in recipes_by_fused:
                    continue
                for _ in range(cnt):
                    best_rem = None
                    best_cover = 0
                    for rec in recipes_by_fused[fused_key]:
                        parts = [p for p in rec["parts"] if not p.get("catalyst")]
                        temp_rem = Counter(rem_left)
                        cover = 0
                        for p in parts:
                            pk = p.get("key")
                            if pk:
                                if temp_rem[pk] > 0:
                                    temp_rem[pk] -= 1
                                    cover += 1
                            else:
                                pt = p.get("type")
                                cand = next((k for k, v in temp_rem.items() if v > 0 and pt in _types_of(k)), None)
                                if cand:
                                    temp_rem[cand] -= 1
                                    cover += 1
                        if cover > best_cover:
                            best_cover = cover
                            best_rem = temp_rem
                    if best_cover > 0 and best_rem is not None:
                        rem_left = best_rem
                        crafted[fused_key] += 1
            rds[i]["next_added"] = dict(add)
            rds[i]["next_crafted"] = dict(crafted)
            rds[i]["next_removed_noncraft"] = dict(rem_left)
            rds[i]["next_kept"] = dict(c1 & c2)
            n_transitions += 1

    meta = {
        "min_rating": min_rating,
        "n_runs": len(runs),
        "n_train_runs": sum(1 for r in runs if r["split"] == "train"),
        "n_val_runs": sum(1 for r in runs if r["split"] == "val"),
        "n_train_groups": len(train_groups),
        "n_val_groups": len(val_groups),
        "n_rounds": sum(len(r["rounds"]) for r in runs),
        "n_transitions": n_transitions,
        "train_r18_rate": sum(1 for r in runs if r["split"] == "train" and r["r18_survived"]) / max(1, sum(1 for r in runs if r["split"] == "train")),
        "val_r18_rate": sum(1 for r in runs if r["split"] == "val" and r["r18_survived"]) / max(1, sum(1 for r in runs if r["split"] == "val")),
        "audit": dict(audit),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    payload = {"meta": meta, "runs": runs}
    tmp = cache_path.with_suffix(".pkl.tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(cache_path)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    data = build_or_load_dataset()
    print(json.dumps(data["meta"], ensure_ascii=False, indent=2))
