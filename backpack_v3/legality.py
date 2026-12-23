"""Strict 1.1.10 board legality & inventory conservation checks."""
from __future__ import annotations

from collections import Counter
import json
from typing import Dict, List, Optional, Sequence, Tuple

from backpack_v3 import ROTATIONS
from backpack_v3.catalog import UniversalCatalogV3, get_catalog_v3


def gem_key(g) -> Optional[str]:
    if g is None:
        return None
    if isinstance(g, str):
        return g
    if isinstance(g, dict):
        return g.get("id") or g.get("key")
    return None


def strip_entry_v3(entry: dict, *, keep_placement: bool = True) -> dict:
    out = {"id": entry.get("id") or entry.get("key")}
    if "gems" in entry:
        out["gems"] = [gem_key(g) for g in entry["gems"]]
    for k in ("crafted", "effects", "placement_effects", "pd", "instance_id", "fusion_locked"):
        if k in entry:
            out[k] = entry[k]
    if keep_placement and "at" in entry:
        out["at"] = [int(entry["at"][0]), int(entry["at"][1])]
        out["r"] = int(entry.get("r", 0) or 0) % 360
    return out


def is_valid_layout_v3(
    board: dict, cat: Optional[UniversalCatalogV3] = None, *, allow_stored_bags: bool = False
) -> bool:
    """Exact 7x9 bounds, non-overlap, bag coverage, mandatory bag placement, and socket count check."""
    if cat is None:
        cat = get_catalog_v3()
    bag_mask = 0
    item_mask = 0
    for e in board.get("items") or []:
        if e.get("storage") or "at" not in e:
            continue
        key = e.get("id") or e.get("key") or ""
        if key not in cat.key_to_idx:
            return False
        sp = cat.spec_of(key)
        r0, c0 = int(e["at"][0]), int(e["at"][1])
        rot = int(e.get("r", 0) or 0) % 360
        if rot not in ROTATIONS:
            return False
        om = cat.item_occ_mask(sp, r0, c0, rot)
        if om < 0:
            return False
        gems = e.get("gems") or []
        if len(gems) > sp.sockets:
            return False
        for g in gems:
            gk = gem_key(g)
            if gk is not None and gk not in cat.gem_ids:
                return False
        if sp.is_bag:
            if bag_mask & om:
                return False
            bag_mask |= om
        else:
            if item_mask & om:
                return False
            item_mask |= om
    if item_mask & ~bag_mask:
        return False
    for e in board.get("storage") or []:
        key = e.get("id") or e.get("key") or ""
        if key not in cat.key_to_idx:
            return False
        sp = cat.spec_of(key)
        # Placement benchmarks require all bags on board. Item.gd.pushToStorage
        # also handles bags during a shop run.
        if sp.is_bag and not allow_stored_bags:
            return False
        gems = e.get("gems") or []
        if len(gems) > sp.sockets:
            return False
        if allow_stored_bags and any(
            gem_key(g) is not None and gem_key(g) not in cat.gem_ids for g in gems
        ):
            return False
    return True


def _inventory_signature(board: dict, cat: UniversalCatalogV3, *, allow_gem_rearrange: bool) -> Tuple[Counter, Counter]:
    gear = Counter()
    gems = Counter()
    for e in list(board.get("items") or []) + list(board.get("storage") or []):
        key = e.get("id") or e.get("key") or ""
        sp = cat.spec_of(key)
        e_gems = [gem_key(g) for g in (e.get("gems") or [])]
        for gk in e_gems:
            if gk is not None:
                gems[gk] += 1
        if allow_gem_rearrange and sp.is_gem:
            gems[key] += 1
        else:
            meta = {
                "id": key,
                "crafted": bool(e.get("crafted", False)),
                "effects": e.get("effects"),
                "pd": e.get("pd"),
            }
            if not allow_gem_rearrange:
                meta["gems"] = e_gems
            gear[json.dumps(meta, sort_keys=True)] += 1
    for g in board.get("gem_pool") or []:
        gk = gem_key(g)
        if gk is not None:
            gems[gk] += 1
    return gear, gems


def verify_board_against_source(
    candidate: dict,
    source: dict,
    cat: Optional[UniversalCatalogV3] = None,
    *,
    allow_gem_rearrange: bool = True,
    allow_stored_bags: bool = False,
) -> Tuple[bool, str]:
    """Strict legality + exact inventory/gem/context conservation check."""
    if cat is None:
        cat = get_catalog_v3()
    if not is_valid_layout_v3(candidate, cat, allow_stored_bags=allow_stored_bags):
        return False, "invalid_layout_geometry_or_sockets"
    g1, m1 = _inventory_signature(candidate, cat, allow_gem_rearrange=allow_gem_rearrange)
    g0, m0 = _inventory_signature(source, cat, allow_gem_rearrange=allow_gem_rearrange)
    if g1 != g0 or m1 != m0:
        return False, "inventory_or_gem_mismatch"
    for field in ("character", "round", "health_override", "snapshot_stamina", "base_max_stamina"):
        if field in source and source[field] != candidate.get(field):
            return False, f"context_changed:{field}"
    return True, "ok"


def layout_signature_v3(board: dict) -> Tuple:
    """Canonical order-invariant layout key for exact deduplication (includes ordered gem slots)."""
    placed = []
    for e in board.get("items") or []:
        if e.get("storage") or "at" not in e:
            continue
        gems = tuple(gem_key(g) or "" for g in (e.get("gems") or []))
        eff = e.get("effects")
        eff_sig = json.dumps(eff, sort_keys=True) if eff else ""
        placed.append((
            e.get("id") or e.get("key") or "",
            int(e["at"][0]),
            int(e["at"][1]),
            int(e.get("r", 0) or 0) % 360,
            bool(e.get("crafted", False)),
            eff_sig,
            gems,
        ))
    placed.sort()
    sto = sorted((e.get("id") or e.get("key") or "") for e in (board.get("storage") or []))
    return (tuple(placed), tuple(sto))
