"""Freeze late-placement trial data before inspecting training results."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import shutil
from pathlib import Path

from backpack_ai.cli import _maps
from backpack_ai.corpus import iter_rows
from backpack_ai.joint_data import (VERSION, board_signature, file_digest, load_masters, read_manifest,
                                    read_member, role_for_date, state_from)
from backpack_ai.provenance import atomic_json, digest
from backpack_ai.snapshots import run_key
from backpack_v2.corpus_v2 import CORPUS_V2_DIR, JOINT_DATA_DIR
from backpack_v2.semantics import get_catalog
from engine.data import load_items
from native_sim.sim import get_simulator
from simulator.gd_core_engine import runtime_data

ROOT = Path(__file__).resolve().parents[1]
CKPTS = ROOT / "output" / "backpack_v2" / "checkpoints"
METHODS = ("v3", "gems", "geometry", "joint")
PILOT_QUOTAS = {(16, 18): 128, (13, 15): 112, (9, 12): 48, (1, 8): 32}
TEST_QUOTAS = {(16, 18): 160, (13, 15): 128, (1, 12): 128}


def mechanism_tags(board, cat):
    entries = board.get("items", []) + board.get("storage", [])
    specs = [cat.spec_of(e["id"]) for e in entries]
    gems = sum(bool(g) for e in entries for g in e.get("gems", []))
    return {
        "gems": gems > 0, "multi_gem": gems >= 2, "four_gems": gems >= 4,
        "dense": len(entries) >= 32, "cards": any(s.is_deck for s in specs) and any(s.is_card for s in specs),
        "lightsaber": any(s.key == "Lightsaber" for s in specs),
        "charge": any(s.is_charge_source or s.is_charge_relay for s in specs),
    }


def _stratify(candidates, quotas, seed, cat):
    buckets = defaultdict(list)
    for board in candidates:
        band = next((band for band in quotas if band[0] <= board["round"] <= band[1]), None)
        if band is None:
            continue
        flags = mechanism_tags(board, cat)
        gem_band = 2 if flags["multi_gem"] else int(flags["gems"])
        mechanism = next((name for name in ("lightsaber", "cards", "charge") if flags[name]), "")
        key = band, board["character"], gem_band, flags["dense"], mechanism
        buckets[key].append(board)
    for boards in buckets.values():
        boards.sort(key=lambda board: digest([seed, board["name"]]), reverse=True)
    selected = []
    groups, runs = set(), set()
    for band, target in quotas.items():
        keys = sorted(key for key in buckets if key[0] == band)
        count = 0
        while count < target:
            before = count
            for key in keys:
                boards = buckets[key]
                while boards and (boards[-1]["group"] in groups or boards[-1]["run"] in runs):
                    boards.pop()
                if boards:
                    board = boards.pop()
                    selected.append(board)
                    groups.add(board["group"])
                    runs.add(board["run"])
                    count += 1
                    if count == target:
                        break
            if before == count:
                raise ValueError(f"insufficient isolated boards in {band}: {count}/{target}")
    return selected


def _fresh_ranked(blocked_groups, blocked_runs, seed):
    shards = ROOT / "shards"
    index = _maps()
    db, rt = load_items(), runtime_data()
    _, master_signatures, _ = load_masters((ROOT / "human_masters").glob("*.db"), index, db, rt, seed)
    seen, candidates = set(), []
    for row in iter_rows(shards):
        if str(row.get("entry_version")) != VERSION or float(row.get("rating") or 0) < 300:
            continue
        day = row["_source_shard"][:10]
        role = role_for_date(day)
        identity = row.get("run_id") or run_key(row)
        group = "player:" + str(row["player_id"]) if row.get("player_id") else "run:" + identity
        signatures = [board_signature(row["class"], rnd, rd, index["empty_socket_id"])
                      for rnd, rd in enumerate(row["rounds"], 1)]
        signature = digest(signatures)
        duplicate = signature in seen
        seen.add(signature)
        if (role not in ("validation", "test") or duplicate or group in blocked_groups
                or identity in blocked_runs or run_key(row) in blocked_runs):
            continue
        master_hits = Counter(master for sig in signatures for master in master_signatures.get(sig, ()))
        late_hits = {master for sig in signatures[6:] for master in master_signatures.get(sig, ())}
        if any(hits >= 3 and master in late_hits for master, hits in master_hits.items()):
            continue
        for rnd, sig in enumerate(signatures, 1):
            if not sig:
                continue
            try:
                candidates.append(state_from(row, rnd, index, db, rt, role="test", group=group, date=day))
            except (ValueError, KeyError, TypeError, IndexError):
                continue
    return candidates


def freeze(root, seed=1192026):
    root = root.resolve()
    original = read_manifest(JOINT_DATA_DIR)
    cat = get_catalog()
    active_lib = Path(get_simulator().lib._name)
    frozen_lib = root / f"native-v3{active_lib.suffix}"
    sources = {str(path.relative_to(ROOT)): file_digest(path) for path in (
        *sorted((ROOT / "shards").glob("*.bin")), *sorted((ROOT / "human_masters").glob("*.db")),
        ROOT / "assets/item_index_map_live.json", ROOT / "assets/item_index_map.json",
        ROOT / "assets/gd_core_runtime.json", ROOT / "assets/battle_items.json",
        ROOT / "oracle/Core/Game.gd", CORPUS_V2_DIR / "train_boards.json", CORPUS_V2_DIR / "train_opponents.json",
        CKPTS / "surrogate_v3_best.pt", CKPTS / "policy_v3.pt"
    )}
    sources[str(active_lib.relative_to(ROOT))] = file_digest(frozen_lib if frozen_lib.exists() else active_lib)
    config = {"seed": seed, "game": "1.1.9b", "original_split": original["split_digest"], "sources": sources}
    if (root / "manifest.json").exists():
        result = json.loads((root / "manifest.json").read_text())
        if result["config"] != config:
            raise ValueError("frozen inputs changed; use a new output directory")
        for key, checksum in result["files"].items():
            if file_digest(root / key) != checksum:
                raise ValueError(f"frozen file changed: {key}")
        return result

    blocked_groups, blocked_runs = set(), set()
    for path in sorted(JOINT_DATA_DIR.glob("*.json")) + [CORPUS_V2_DIR / "train_opponents.json"]:
        rows = json.loads(path.read_text())
        if isinstance(rows, list):
            blocked_groups.update(row.get("group") for row in rows)
            blocked_runs.update(row.get("run") for row in rows)
    boards = json.loads((CORPUS_V2_DIR / "train_boards.json").read_text())
    blocked_groups.update(row["group"] for row in boards)
    blocked_runs.update(row["run"] for row in boards)

    members = {}
    for role in ("train", "development", "validation", "test"):
        for purpose in ("search", "labels", "confirmation"):
            members[f"{purpose}-{role}.json"] = read_member(JOINT_DATA_DIR, original, purpose, role)
    train_panels = {board["group"] for key, rows in members.items() if key.endswith("-train.json") for board in rows}
    train_panels_runs = {board["run"] for key, rows in members.items() if key.endswith("-train.json") for board in rows}
    train = [{**board, "split": "train"} for board in boards
             if board["group"] not in train_panels and board["run"] not in train_panels_runs]
    pilot = _stratify(train, PILOT_QUOTAS, seed, cat)
    pilot_groups = {board["group"] for board in pilot}
    pilot_runs = {board["run"] for board in pilot}
    remaining = [board for board in train if board["group"] not in pilot_groups and board["run"] not in pilot_runs]
    more = _stratify(remaining, {(16, 18): 672, (13, 15): 588, (9, 12): 252, (1, 8): 168}, seed, cat)
    members["references-pilot.json"] = pilot
    members["references-expansion.json"] = more
    members["references-development.json"] = read_member(JOINT_DATA_DIR, original, "references", "development")
    members["references-validation.json"] = read_member(JOINT_DATA_DIR, original, "references", "validation")
    members["references-regression.json"] = read_member(JOINT_DATA_DIR, original, "references", "test")
    members["references-heldout.json"] = _stratify(_fresh_ranked(blocked_groups, blocked_runs, seed),
                                                    TEST_QUOTAS, seed, cat)
    files = {}
    for key, rows in members.items():
        atomic_json(root / key, rows)
        files[key] = file_digest(root / key)
    if not frozen_lib.exists():
        shutil.copyfile(active_lib, frozen_lib)
    for name in ("surrogate_v3_best.pt", "policy_v3.pt"):
        (root / name).write_bytes((CKPTS / name).read_bytes())
        files[name] = file_digest(root / name)
    result = {"config": config, "files": files, "counts": {key: len(rows) for key, rows in members.items()},
              "split_digest": digest(files)}
    atomic_json(root / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = freeze(args.output)
    print(json.dumps({"split_digest": result["split_digest"], "counts": result["counts"]}, indent=2))


if __name__ == "__main__":
    main()
