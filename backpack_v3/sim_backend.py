"""High-throughput v0.7.6 (1.1.10) native simulator backend with cached geometry packing."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from backpack_v3 import NATIVE_RUNTIME_DIR
from simulator import gd_core_engine as _gd_eng
from simulator.godot_order import sort_custom

_GEO_CACHE_V3: Dict[Tuple[int, str, int], Tuple] = {}


def _fast_place_of(data: dict, key: str, row: int, col: int, rot: int) -> dict:
    """Drop-in cached replacement for simulator.gd_core_engine._place_of (matches upstream v0.7.6)."""
    rot_norm = int(rot) % 360
    ck = (id(data), key, rot_norm)
    cached = _GEO_CACHE_V3.get(ck)
    if cached is None:
        ent = data["items"].get(key)
        if ent is None:
            raise _gd_eng._MissingItem(f"Unknown item {key}")
        r = ent["rot"][str(rot_norm)]
        anchor = tuple((int(c[0]), int(c[1])) for c in r["collision"])
        aff_t = tuple(
            (int(color), tuple((int(c[0]), int(c[1])) for c in cells))
            for color, cells in r["affected"].items()
        )
        occ_t = tuple(sorted(set(anchor)))
        cf = tuple(r.get("charge_frame") or (0, 0))
        cached = (ent["script"], int(ent["sockets"]), ent["descr"], cf, anchor, aff_t, occ_t)
        _GEO_CACHE_V3[ck] = cached
    script, sockets, descr, cf, anchor, aff_t, occ_t = cached
    return {
        "occupied": [(x + col, y + row) for x, y in occ_t],
        "collision": [[x + col, y + row] for x, y in anchor],
        "affected": {color: [[x + col, y + row] for x, y in cells] for color, cells in aff_t},
        "script": script,
        "sockets": sockets,
        "descr": descr,
        "charge_frame": cf,
    }


_SIM_SINGLETON = None
_SIM_MOD = None


def get_v3_simulator():
    """Load NativeSimulator for backpack_v3 (v0.7.6 DLL on Windows, native_sim .so/.dylib fallback on Linux/macOS)."""
    global _SIM_SINGLETON, _SIM_MOD
    if _SIM_SINGLETON is not None:
        return _SIM_SINGLETON

    # Install fast cached _place_of before loading sim module so it binds the fast version
    _gd_eng._place_of = _fast_place_of

    lib_name = "libgdcore.dll" if sys.platform == "win32" else ("libgdcore.dylib" if sys.platform == "darwin" else "libgdcore.so")
    native_lib = NATIVE_RUNTIME_DIR / lib_name
    manifest_path = NATIVE_RUNTIME_DIR / "manifest.json"
    runtime_json = NATIVE_RUNTIME_DIR / "gd_core_runtime.json"

    if native_lib.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_bytes())
        for fname, expected in manifest.get("sha256", {}).items():
            fpath = NATIVE_RUNTIME_DIR / fname
            if fpath.exists():
                actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
                if actual != expected:
                    raise RuntimeError(f"v0.7.6 checksum mismatch for {fname}: {actual} != {expected}")
        spec = importlib.util.spec_from_file_location("backpack_v3_native_sim", NATIVE_RUNTIME_DIR / "sim.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["backpack_v3_native_sim"] = mod
        spec.loader.exec_module(mod)
        _SIM_MOD = mod
        _SIM_SINGLETON = mod.NativeSimulator(native_lib, runtime_path=runtime_json)
        return _SIM_SINGLETON

    # Linux/macOS fallback: use locally compiled native_sim/libgdcore.{so,dylib} with 1.1.10 runtime JSON
    import native_sim.sim as nsim_mod
    nsim_mod._place_of = _fast_place_of
    _SIM_MOD = nsim_mod
    rt_arg = runtime_json if runtime_json.exists() else None
    _SIM_SINGLETON = nsim_mod.NativeSimulator(runtime_path=rt_arg)
    return _SIM_SINGLETON


def assemble_for_sim_v3(board: dict, bag_keys: frozenset[str]) -> dict:
    """Place bags before non-bags using Godot SortArray semantics matching v0.7.6."""
    entries = list(board.get("items") or [])
    sort_custom(entries, key=lambda it: -int((it.get("id") or it.get("key") or "") in bag_keys))
    return {**board, "items": entries}


class PackedOpponentCache:
    """Process-local cache of PackedSideHandle objects for opponent pools (maximizes v0.7.6 MT-2 LRU hits)."""

    def __init__(self, sim, bag_keys: frozenset[str]):
        self.sim = sim
        self.bag_keys = bag_keys
        self._by_id: Dict[int, object] = {}
        self._by_name: Dict[str, object] = {}

    def get(self, opp: dict):
        name = opp.get("name")
        if name is not None and name in self._by_name:
            return self._by_name[name]
        oid = id(opp)
        h = self._by_id.get(oid)
        if h is None:
            h = self.sim.pack_side(assemble_for_sim_v3(opp, self.bag_keys), strict=True)
            self._by_id[oid] = h
            if name is not None:
                self._by_name[name] = h
        return h


def evaluate_candidates_batch(
    state: dict,
    candidates: Sequence[dict],
    schedule_pairs: Sequence[Tuple[dict, int]],
    *,
    bag_keys: frozenset[str],
    opp_cache: Optional[PackedOpponentCache] = None,
    n_threads: int = 16,
    record_per_item: bool = False,
    training: bool = True,
) -> List[dict]:
    """Evaluate K candidate boards against M paired (opponent, seed) CRN fights in one C++ batch."""
    if not candidates or not schedule_pairs:
        return []
    sim = get_v3_simulator()
    if opp_cache is None:
        opp_cache = PackedOpponentCache(sim, bag_keys)

    rnd = int(state.get("round") or 1)
    rating = state.get("rating")
    below_master = (rating is not None) and (float(rating) < 400.0)

    opp_handles = [opp_cache.get(opp) for opp, _ in schedule_pairs]
    opts_per_m = [
        sim.make_options(
            seed=int(f_seed),
            round_id=rnd,
            below_master=below_master,
            formal_ev_gate=500000,
            max_time=90.0,
            record_per_item=record_per_item,
        )
        for _, f_seed in schedule_pairs
    ]

    cand_assembled = [assemble_for_sim_v3(c, bag_keys) for c in candidates]
    cand_handles = [sim.pack_side(ca, strict=True) for ca in cand_assembled]

    m = len(schedule_pairs)
    pairs = []
    for ch in cand_handles:
        for oh, opt in zip(opp_handles, opts_per_m):
            pairs.append((ch, oh, opt))

    # Chunk at 65536 (v0.7.6 training batch limit) or 1024 (StrictA limit)
    cap = 65536 if training else 1024
    if len(pairs) <= cap:
        results = sim.run_batch(pairs, n_threads=n_threads, training=training)
    else:
        results = []
        for off in range(0, len(pairs), cap):
            results.extend(sim.run_batch(pairs[off : off + cap], n_threads=n_threads, training=training))

    out: List[dict] = []
    for ci, ca in enumerate(cand_assembled):
        chunk = results[ci * m : (ci + 1) * m]
        n_placed = sum(1 for e in ca["items"] if not e.get("storage") and "at" in e)
        outcomes = [int(r.player_wins) for r in chunk]
        margins = [
            float(r.player_hp) / max(float(r.player_max_hp), 1.0)
            - float(r.opponent_hp) / max(float(r.opponent_max_hp), 1.0)
            for r in chunk
        ]
        ctimes = [float(r.combat_time) for r in chunk]
        oos_rates = [float(r.out_of_stamina_count) / max(float(r.combat_time), 1.0) for r in chunk]
        capped = sum(1 for r in chunk if r.formal_ev_capped)
        timeouts = sum(1 for r in chunk if r.timed_out)

        row = {
            "fights": m,
            "wins": sum(outcomes),
            "win_rate": float(sum(outcomes)) / m,
            "hp_margin": float(np.mean(margins)),
            "combat_time": float(np.mean(ctimes)),
            "oos_rate": float(np.mean(oos_rates)),
            "outcomes": outcomes,
            "margins": margins,
            "capped": capped,
            "timeouts": timeouts,
        }
        if record_per_item:
            acts = np.zeros(n_placed, dtype=np.float64)
            for r in chunk:
                lim = min(n_placed, int(r.n_placed_items), 64)
                for j in range(lim):
                    acts[j] += float(r.item_activations[j])
            row["item_acts"] = (acts / m).astype(np.float32)
        out.append(row)
    return out
