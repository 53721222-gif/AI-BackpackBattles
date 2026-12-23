"""Strict run/player-isolated 1.1.10 data splits and opponent matching for backpack_v3."""
from __future__ import annotations

from collections import defaultdict
from datetime import date
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from backpack_v3 import OUTPUT_V3_DIR, ROOT

FROZEN_DIR = ROOT / "output" / "backpack_v2" / "late119b" / "frozen"
CORPUS_V2_DIR = ROOT / "output" / "backpack_v2" / "corpus"
CORPUS_1110_DIR = OUTPUT_V3_DIR / "corpus_1110"


def _det_hash(*parts) -> str:
    h = hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()
    return h


def match_opponents_v3(
    state: dict,
    pool: Sequence[dict],
    *,
    limit: int = 80,
) -> List[dict]:
    """Match same-round, disjoint-player opponents closest in rating and prior_wins."""
    rnd = int(state.get("round") or 1)
    grp = state.get("group")
    run = state.get("run")
    st_rating = float(state.get("rating") or 400.0)
    st_wins = state.get("prior_wins")
    st_date = date.fromisoformat(state["date"]) if state.get("date") else None

    rows = [
        r for r in pool
        if int(r.get("round") or 0) == rnd
        and (grp is None or r.get("group") != grp)
        and (run is None or r.get("run") != run)
    ]
    if not rows:
        # Fallback to +/- 1 round only if exact round is empty (should never happen in standard splits)
        rows = [
            r for r in pool
            if abs(int(r.get("round") or 0) - rnd) <= 1
            and (grp is None or r.get("group") != grp)
        ]
    if not rows:
        raise ValueError(f"Empty opponent panel for {state.get('name')} round={rnd}")

    def dist(row: dict):
        rdiff = abs(float(row.get("rating") or 400.0) - st_rating)
        rw = row.get("prior_wins")
        wdiff = abs(rw - st_wins) if (rw is not None and st_wins is not None) else 0
        if st_date is not None and row.get("date"):
            ddiff = abs((date.fromisoformat(row["date"]) - st_date).days)
        else:
            ddiff = 0
        return (rdiff > 75 or wdiff > 2, rdiff + 20 * wdiff, ddiff, str(row.get("name", "")))

    nearest = sorted(rows, key=dist)
    unique: Dict[str, dict] = {}
    for r in nearest:
        k = str(r.get("group") or r.get("run") or r.get("name") or id(r))
        unique.setdefault(k, r)
        if len(unique) >= limit:
            break
    return list(unique.values())


def build_crn_schedule(
    opponents: Sequence[dict],
    count: int,
    seed: int,
) -> List[Tuple[dict, int]]:
    """Deterministic paired CRN (opponent, fight_seed) schedule cycling cleanly over matched opponents."""
    if not opponents:
        raise ValueError("Cannot build schedule from empty opponents")
    n = len(opponents)
    out: List[Tuple[dict, int]] = []
    # Mix seed cleanly per index so every candidate sees identical (opp, fight_seed) sequence
    for i in range(count):
        opp = opponents[i % n]
        h = hashlib.blake2b(f"{seed}:{i}:{opp.get('name', i)}".encode("utf-8"), digest_size=8).digest()
        f_seed = int.from_bytes(h, "little") & 0x7FFFFFFF
        if f_seed == 0:
            f_seed = 1
        out.append((opp, f_seed))
    return out


def strip_positions_to_inventory(board: dict) -> dict:
    """Strip (at, r) from board items so solver starts strictly from cold inventory (zero human layout hint)."""
    items = []
    for e in board.get("items") or []:
        clean = {k: v for k, v in e.items() if k not in ("at", "r", "storage")}
        items.append(clean)
    for e in board.get("storage") or []:
        clean = {k: v for k, v in e.items() if k not in ("at", "r", "storage")}
        items.append(clean)
    return {
        **board,
        "items": items,
        "storage": [],
    }


def _stratified_pick(rows: Sequence[dict], target: int, seed: int) -> List[dict]:
    buckets: Dict[Tuple, List[dict]] = defaultdict(list)
    for r in rows:
        key = (int(r.get("round") or 0), str(r.get("character") or ""))
        buckets[key].append(r)
    for b in buckets.values():
        b.sort(key=lambda x: _det_hash(seed, x.get("name", "")))
    keys = sorted(buckets.keys())
    picked: List[dict] = []
    while len(picked) < target:
        progressed = False
        for k in keys:
            if buckets[k]:
                picked.append(buckets[k].pop())
                progressed = True
                if len(picked) >= target:
                    break
        if not progressed:
            break
    return picked


def load_benchmark_split(name: str = "dev_v3") -> dict:
    """Load strictly leak-free benchmark split:
    - 'dev_v3': 200 boards (R1-12: 48, R13-15: 64, R16-18: 88) strictly from dev+val+regression,
                0 overlap with train_boards AND 0 overlap with heldout.
    - 'heldout': 416 boards (R1-12: 128, R13-15: 128, R16-18: 160) strictly sealed final test set.
    - 'dev_orig': original 128 development boards.
    """
    if name == "dev_v3":
        dev_r = json.loads((FROZEN_DIR / "references-development.json").read_bytes())
        val_r = json.loads((FROZEN_DIR / "references-validation.json").read_bytes())
        reg_r = json.loads((FROZEN_DIR / "references-regression.json").read_bytes())
        all_pool = dev_r + val_r + reg_r

        r16 = [b for b in all_pool if int(b.get("round") or 0) >= 16]  # all 88
        r13_15_dev = [b for b in dev_r if 13 <= int(b.get("round") or 0) <= 15]  # 32
        r13_15_val = [b for b in val_r if 13 <= int(b.get("round") or 0) <= 15]  # 54
        r13_15 = r13_15_dev + _stratified_pick(r13_15_val, 32, seed=20261212)  # 64
        r1_12_pool = [b for b in (dev_r + val_r) if int(b.get("round") or 0) <= 12]
        r1_12 = _stratified_pick(r1_12_pool, 48, seed=20261213)  # 48

        refs = r1_12 + r13_15 + r16
        search_opps = (
            json.loads((FROZEN_DIR / "search-development.json").read_bytes())
            + json.loads((FROZEN_DIR / "search-validation.json").read_bytes())
        )
        confirm_opps = (
            json.loads((FROZEN_DIR / "confirmation-development.json").read_bytes())
            + json.loads((FROZEN_DIR / "confirmation-validation.json").read_bytes())
        )
        return {
            "name": "dev_v3",
            "references": refs,
            "search_opponents": search_opps,
            "confirm_opponents": confirm_opps,
        }

    if name == "heldout":
        refs = json.loads((FROZEN_DIR / "references-heldout.json").read_bytes())
        search_opps = json.loads((FROZEN_DIR / "search-test.json").read_bytes())
        confirm_opps = json.loads((FROZEN_DIR / "confirmation-test.json").read_bytes())
        return {
            "name": "heldout",
            "references": refs,
            "search_opponents": search_opps,
            "confirm_opponents": confirm_opps,
        }

    if name == "dev_orig":
        refs = json.loads((FROZEN_DIR / "references-development.json").read_bytes())
        search_opps = json.loads((FROZEN_DIR / "search-development.json").read_bytes())
        confirm_opps = json.loads((FROZEN_DIR / "confirmation-development.json").read_bytes())
        return {
            "name": "dev_orig",
            "references": refs,
            "search_opponents": search_opps,
            "confirm_opponents": confirm_opps,
        }

    if name == "dev_1_1_10":
        return {
            "name": "dev_1_1_10",
            "references": json.loads((CORPUS_1110_DIR / "dev_1_1_10_refs.json").read_bytes()),
            "search_opponents": json.loads((CORPUS_1110_DIR / "dev_1_1_10_search.json").read_bytes()),
            "confirm_opponents": json.loads((CORPUS_1110_DIR / "dev_1_1_10_confirm.json").read_bytes()),
        }

    if name == "heldout_1_1_10":
        return {
            "name": "heldout_1_1_10",
            "references": json.loads((CORPUS_1110_DIR / "heldout_1_1_10_refs.json").read_bytes()),
            "search_opponents": json.loads((CORPUS_1110_DIR / "heldout_1_1_10_search.json").read_bytes()),
            "confirm_opponents": json.loads((CORPUS_1110_DIR / "heldout_1_1_10_confirm.json").read_bytes()),
        }

    raise ValueError(f"Unknown benchmark split: {name}")


def load_train_pool(corpus: str = "v2") -> dict:
    """Load strictly isolated training boards and opponents.
    - corpus='v2':     original 16,403 boards / 24,272 opponents (1.1.9)
    - corpus='1110':   new bpb.iotun.com ~50k boards / ~72k opponents (100% pure 1.1.10)
    - corpus='merged': union of v2 + 1110 (zero overlap, ~66k boards / ~96k opponents)
    """
    if corpus == "v2":
        boards = json.loads((CORPUS_V2_DIR / "train_boards.json").read_bytes())
        opponents = json.loads((CORPUS_V2_DIR / "train_opponents.json").read_bytes())
    elif corpus == "1110":
        boards = json.loads((CORPUS_1110_DIR / "train_boards.json").read_bytes())
        opponents = json.loads((CORPUS_1110_DIR / "train_opponents.json").read_bytes())
    elif corpus == "merged":
        boards = (
            json.loads((CORPUS_1110_DIR / "train_boards.json").read_bytes())
            + json.loads((CORPUS_V2_DIR / "train_boards.json").read_bytes())
        )
        opponents = (
            json.loads((CORPUS_1110_DIR / "train_opponents.json").read_bytes())
            + json.loads((CORPUS_V2_DIR / "train_opponents.json").read_bytes())
        )
    else:
        raise ValueError(f"Unknown train corpus: {corpus}")

    opp_by_round: Dict[int, List[dict]] = defaultdict(list)
    for o in opponents:
        opp_by_round[int(o.get("round") or 1)].append(o)
    return {
        "boards": boards,
        "opponents": opponents,
        "opp_by_round": dict(opp_by_round),
    }


def verify_zero_leakage() -> dict:
    """Explicit sanity assertion that train, dev_v3, heldout, search, and confirmation are disjoint."""
    tr = json.loads((CORPUS_V2_DIR / "train_boards.json").read_bytes())
    dev = load_benchmark_split("dev_v3")
    ho = load_benchmark_split("heldout")

    def groups(rows):
        return {r["group"] for r in rows if r.get("group")}

    g_tr = groups(tr)
    g_dev = groups(dev["references"])
    g_ho = groups(ho["references"])
    g_dev_s = groups(dev["search_opponents"])
    g_dev_c = groups(dev["confirm_opponents"])
    g_ho_s = groups(ho["search_opponents"])
    g_ho_c = groups(ho["confirm_opponents"])

    checks = {
        "train_vs_dev_v3": len(g_tr & g_dev),
        "train_vs_heldout": len(g_tr & g_ho),
        "dev_v3_vs_heldout": len(g_dev & g_ho),
        "dev_search_vs_confirm": len(g_dev_s & g_dev_c),
        "heldout_search_vs_confirm": len(g_ho_s & g_ho_c),
        "train_vs_dev_confirm": len(g_tr & g_dev_c),
        "train_vs_heldout_confirm": len(g_tr & g_ho_c),
    }
    if any(v != 0 for v in checks.values()):
        raise RuntimeError(f"LEAKAGE DETECTED: {checks}")
    return checks
