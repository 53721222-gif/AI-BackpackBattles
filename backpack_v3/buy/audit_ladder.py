"""Build isolated complete-run banks. Never overwrite historical benchmarks."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations

from backpack_ai.snapshots import run_key
from backpack_v3.buy import BUY_OUT_DIR, LADDER_DIR
from backpack_v3.buy.build_ladder_data import _tier_of
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.corpus_1110 import (
    RAW_1110_DIR,
    CORPUS_1110_DIR,
    _decode_round_state,
    _det_bucket,
    _extract_date,
    _load_1110_index_map,
    _load_old_sealed_identities,
)
from data.bpb_1_1_10.decode_corpus import iter_part_blob_rows
from engine.data import load_items

BANK = BUY_OUT_DIR / "ladder_m2"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def historical_ids():
    groups, runs = _load_old_sealed_identities()
    for p in [
        *CORPUS_1110_DIR.glob("*_1_1_10_*.json"),
        CORPUS_1110_DIR / "train_boards.json",
        CORPUS_1110_DIR / "train_opponents.json",
        *LADDER_DIR.glob("*.json"),
        BUY_OUT_DIR / "reaper_runs_1110.jsonl",
    ]:
        with p.open(encoding="utf8") as src:
            rows = (
                (json.loads(line) for line in src)
                if p.suffix == ".jsonl"
                else json.load(src)
            )
            if isinstance(rows, dict):
                rows = [b for tier in rows.values() for b in tier]
            for r in rows:
                groups.add(r["group"])
                runs.add(r["run"])
    # Placement training/validation state IDs, including previously generated DAgger data.
    for p in (CORPUS_1110_DIR.parent / "datasets").glob("*.jsonl"):
        with p.open(encoding="utf8") as src:
            for line in src:
                state = json.loads(line)["state"]
                if state.get("group"):
                    groups.add(state["group"])
                if state.get("run"):
                    runs.add(state["run"])
                elif ":r" in state.get("name", ""):
                    runs.add(state["name"].rsplit(":r", 1)[0])
    return groups, runs


def split_of(group, key, used_g, used_r):
    b = _det_bucket(group)
    if b < 900:
        return "train"
    if 935 <= b < 950:
        return "dev"
    if b < 950 or group in used_g or key in used_r:
        return None
    return ("test", "dynamic")[int(digest(group.encode())[0], 16) % 2]


def audit(out=BANK):
    out.mkdir(exist_ok=True, parents=True)
    used_g, used_r = historical_ids()
    old_g, old_r = _load_old_sealed_identities()
    cat, db, imap = get_catalog_v3(), load_items(), _load_1110_index_map()
    parts = sorted(RAW_1110_DIR.glob("part-*.bin.gz"))
    if not parts:
        raise FileNotFoundError(RAW_1110_DIR)
    names = ("train", "dev", "test", "dynamic")
    banks = {s: defaultdict(list) for s in names}
    groups, runs = ({s: set() for s in names} for _ in range(2))
    counts = Counter()
    seen = set()
    for part in parts:
        for r in iter_part_blob_rows(part.read_bytes()):
            counts["raw"] += 1
            if (
                r["entry_version"] != "1.1.10"
                or r["pool"] != "ranked"
                or not 0 <= r["rating"] < 850
            ):
                continue
            key = str(r.get("corpus_key") or run_key(r))
            group = "player:" + r["player_id"] if r.get("player_id") else "run:" + key
            if key in seen or group in old_g or key in old_r:
                continue
            seen.add(key)
            split = split_of(group, key, used_g, used_r)
            if not split:
                continue
            # Deterministic, rating-independent working subset for training.
            if split == "train" and int(digest(key.encode())[:8], 16) % 12:
                continue
            if (
                not r.get("encoded_name")
                or not 1 <= len(r["rounds"]) <= 18
                or len(r["results"]) < len(r["rounds"]) - 1
            ):
                counts["missing_metadata"] += 1
                continue
            token = digest(r["encoded_name"].encode())
            states = []
            for rnd in range(1, len(r["rounds"]) + 1):
                st = _decode_round_state(
                    r,
                    rnd,
                    imap,
                    db,
                    cat,
                    role="ladder_" + split,
                    group=group,
                    dt=_extract_date(r),
                )
                if st is None:
                    counts["incomplete"] += 1
                    break
                st["opponent_name_key"] = token
                states.append(st)
            else:
                groups[split].add(group)
                runs[split].add(key)
                banks[split][_tier_of(r["rating"])].extend(states)
        print(part.name, {s: len(runs[s]) for s in names}, flush=True)
    report = {
        "counts": dict(counts),
        "zero_leakage": {},
        "splits": {},
        "version": "1.1.10",
    }
    for a, b in combinations(names, 2):
        for kind, ids in (("run", runs), ("group", groups)):
            report["zero_leakage"][f"{a}_{b}_{kind}"] = len(ids[a] & ids[b])
    for s in ("test", "dynamic"):
        report["zero_leakage"][s + "_historical_groups"] = len(groups[s] & used_g)
        report["zero_leakage"][s + "_historical_runs"] = len(runs[s] & used_r)
    if any(report["zero_leakage"].values()):
        raise ValueError(report["zero_leakage"])
    for s, tiers in banks.items():
        buf = json.dumps(tiers, separators=(",", ":")).encode()
        path = out / (s + ".json")
        if path.exists() and digest(path.read_bytes()) != digest(buf):
            raise FileExistsError(f"Refusing to replace a different bank: {path}")
        if not path.exists():
            path.write_bytes(buf)
        coverage = {
            t: dict(sorted(Counter(b["round"] for b in boards).items()))
            for t, boards in tiers.items()
        }
        report["splits"][s] = dict(
            runs=len(runs[s]),
            groups=len(groups[s]),
            sha256=digest(buf),
            coverage=coverage,
        )
    (out / "manifest.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    audit()
