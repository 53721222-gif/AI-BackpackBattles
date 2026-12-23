"""Local HTTP server for the Backpack Battles v2 placement visualizer."""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import ctypes
from functools import partial
import gc
import gzip
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import random
import re
import secrets
import sys
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse
import webbrowser

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backpack_ai.board import validate_layout
from backpack_ai.inference import validate_instance_effects
from backpack_v2 import COLS, ROTATIONS, ROWS
from backpack_v2.corpus_v2 import sample_opponents_for_state
from backpack_v2.gems import gem_inventory, socket_catalog
from backpack_v2.semantics import STAR_COLORS, get_catalog
from backpack_v3 import OUTPUT_V3_DIR
from backpack_v3.affinity_placer import FastAffinityPlacer
from backpack_v3.catalog import get_catalog_v3, get_placement_table_v3
from backpack_v3.model import V5SurrogateScorer
from backpack_v3.search import solve_board_v3
from backpack_v3.sim_backend import get_v3_simulator
from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy
from backpack_v2.solver import SolverContext, approved_release, load_solver_context, solve_state
from backpack_v2.surrogate import CKPT_DIR
from engine.data import load_items
from engine.i18n import _RUNTIME_ZH_OVERRIDE
from web_tool.asset_opt import ensure_asset_cache
from web_tool.buy_runner import BUY_MODES, BUY_TIERS, BuyArenaRuntime, discover_buy_checkpoints
from web_tool.presets import delete_user_preset, load_presets, save_user_preset

STATIC_DIR = Path(__file__).resolve().parent / "static"
CACHE_DIR = Path(__file__).resolve().parent / "cache"
SPRITES_DIR = ROOT / "assets" / "sprites"

# Whitelisted game UI/tile textures from oracle/
ORACLE_TILES: Dict[str, Path] = {
    "PotentialSpace.png": ROOT / "oracle" / "Items" / "Tiles" / "PotentialSpace.png",
    "Slot.png": ROOT / "oracle" / "Items" / "Tiles" / "Slot.png",
    "FilledSlot.png": ROOT / "oracle" / "Items" / "Tiles" / "FilledSlot.png",
    "AffectedTile.png": ROOT / "oracle" / "Items" / "Tiles" / "AffectedTile.png",
    "AffectedTile_secondary.png": ROOT / "oracle" / "Items" / "Tiles" / "AffectedTile_secondary.png",
    "AffectedTile_tertiary.png": ROOT / "oracle" / "Items" / "Tiles" / "AffectedTile_tertiary.png",
    "AffectedTile_lightning.png": ROOT / "oracle" / "Items" / "Tiles" / "AffectedTile_lightning.png",
    "GoldStar.png": ROOT / "oracle" / "Interface" / "GoldStar.png",
    "SilverStar.png": ROOT / "oracle" / "Interface" / "SilverStar.png",
    "BronzeStar.png": ROOT / "oracle" / "Interface" / "BronzeStar.png",
    "Icon_Lightning.png": ROOT / "oracle" / "Assets" / "Icon_Lightning.png",
    "Socket.png": ROOT / "oracle" / "Items" / "Gems" / "Sprites" / "Socket.png",
    "League_Bronze.png": ROOT / "oracle" / "Assets" / "Leagues" / "League_Bronze.png",
    "League_Silver.png": ROOT / "oracle" / "Assets" / "Leagues" / "League_Silver.png",
    "League_Gold.png": ROOT / "oracle" / "Assets" / "Leagues" / "League_Gold.png",
    "League_Platinum.png": ROOT / "oracle" / "Assets" / "Leagues" / "League_Platinum.png",
    "League_Diamond.png": ROOT / "oracle" / "Assets" / "Leagues" / "League_Diamond.png",
    "League_Master.png": ROOT / "oracle" / "Assets" / "Leagues" / "League_Master.png",
    "League_Grandmaster.png": ROOT / "oracle" / "Assets" / "Leagues" / "League_Grandmaster.png",
    "RoundResultTriangle.png": ROOT / "oracle" / "Interface" / "BuildHistory" / "RoundResultTriangle.png",
    "RoundResultTriangle_Loss.png": ROOT / "oracle" / "Interface" / "BuildHistory" / "RoundResultTriangle_Loss.png",
    "RoundResultCursor.png": ROOT / "oracle" / "Interface" / "BuildHistory" / "RoundResultCursor.png",
    "Heart.png": ROOT / "oracle" / "Assets" / "Heart.png",
    "Heart_Slot.png": ROOT / "oracle" / "Assets" / "Heart_Slot.png",
    "Trophy.png": ROOT / "oracle" / "Assets" / "Trophy.png",
    "GoldCoin2.png": ROOT / "oracle" / "Assets" / "GoldCoin2.png",
    "SurvivalSkull.png": ROOT / "oracle" / "Assets" / "SurvivalSkull.png",
    "ReaperIcon.png": ROOT / "oracle" / "Assets" / "TitleScreen" / "ReaperIcon.png",
}

CHARACTER_OPTIONS = [
    {"id": "Ranger", "zh": "游侠"},
    {"id": "Reaper", "zh": "收割者"},
    {"id": "Berserker", "zh": "狂战士"},
    {"id": "Pyromancer", "zh": "火焰魔导士"},
    {"id": "Mage", "zh": "法师"},
    {"id": "Adventurer", "zh": "冒险者"},
    {"id": "Engineer", "zh": "工程师"},
]


def _resolve_names(key: str, bi_entry: dict) -> Tuple[str, str, List[str]]:
    """Return (zh_name, en_display, search_aliases) handling list-valued zh entries."""
    raw_zh = bi_entry.get("zh")
    en_display = key
    zh_primary = key
    aliases: List[str] = [key]

    if isinstance(raw_zh, list):
        if len(raw_zh) >= 2:
            en_display = str(raw_zh[0])
            zh_primary = str(raw_zh[-1])
            aliases.extend(str(x) for x in raw_zh)
        elif raw_zh:
            zh_primary = str(raw_zh[0])
            aliases.append(zh_primary)
    elif isinstance(raw_zh, str) and raw_zh:
        zh_primary = raw_zh
        aliases.append(raw_zh)

    if key in _RUNTIME_ZH_OVERRIDE:
        alt_zh = _RUNTIME_ZH_OVERRIDE[key]
        if alt_zh not in aliases:
            aliases.append(alt_zh)

    # Deduplicate preserving order
    seen = set()
    uniq_aliases = []
    for a in aliases:
        low = a.lower()
        if low not in seen:
            seen.add(low)
            uniq_aliases.append(a)
    return zh_primary, en_display, uniq_aliases


def _compute_origin_board_off(cell_px: List[List[float]], rot_deg: int) -> Tuple[float, float]:
    """Offset (in 80px game units) from rotated cell bbox top-left to Godot item origin."""
    tls = []
    for cx, cy in cell_px:
        if rot_deg == 0:
            nx, ny = cx, cy
        elif rot_deg == 90:
            nx, ny = -(cy + 80.0), cx
        elif rot_deg == 180:
            nx, ny = -(cx + 80.0), -(cy + 80.0)
        else:
            nx, ny = cy, -(cx + 80.0)
        tls.append((nx, ny))
    return round(-min(x for x, _ in tls), 3), round(-min(y for _, y in tls), 3)


def _extract_socket_offsets(idb_raw: dict, socket_counts: Dict[str, int]) -> Dict[str, List[List[float]]]:
    """Extract per-slot [dx, dy] offsets (in 80px Godot units from item origin) from oracle .tscn scenes."""
    import math

    oracle_items_dir = ROOT / "oracle" / "Items"
    tscn_by_stem = {p.stem: p for p in oracle_items_dir.rglob("*.tscn")} if oracle_items_dir.is_dir() else {}

    def _parse_tscn(text: str) -> List[dict]:
        ext = {m.group(3): m.group(1) for m in re.finditer(r'\[ext_resource path="([^"]+)" type="(\w+)" id=(\d+)\]', text)}
        nodes, cur = [], None
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("[node "):
                if cur is not None:
                    nodes.append(cur)
                head = s[6:-1] if s.endswith("]") else s[6:]
                nm = re.match(r'name="([^"]*)"', head)
                par = re.search(r' parent="([^"]*)"', head)
                inst = re.search(r' instance=ExtResource\(\s*(\d+)\s*\)', head)
                cur = {
                    "name": nm.group(1) if nm else "",
                    "parent": par.group(1) if par else None,
                    "instance": ext.get(inst.group(1)) if inst else None,
                    "body": [],
                }
            elif s.startswith("["):
                if cur is not None:
                    nodes.append(cur)
                    cur = None
            elif cur is not None:
                cur["body"].append(line)
        if cur is not None:
            nodes.append(cur)
        for n in nodes:
            props = {}
            for ln in n["body"]:
                mm = re.match(r'^([A-Za-z_/0-9]+) = (.*)$', ln.strip())
                if mm:
                    props[mm.group(1)] = mm.group(2).strip()
            n["props"] = props
        return nodes

    def _vec2(val: Optional[str], default: Tuple[float, float] = (0.0, 0.0)) -> Tuple[float, float]:
        if not val:
            return default
        m = re.search(r'Vector2\(\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*\)', val)
        return (float(m.group(1)), float(m.group(2))) if m else default

    def _mat_mul(m1: Tuple[float, ...], m2: Tuple[float, ...]) -> Tuple[float, ...]:
        a1, b1, c1, d1, e1, f1 = m1
        a2, b2, c2, d2, e2, f2 = m2
        return (
            a1 * a2 + c1 * b2,
            b1 * a2 + d1 * b2,
            a1 * c2 + c1 * d2,
            b1 * c2 + d1 * d2,
            a1 * e2 + c1 * f2 + e1,
            b1 * e2 + d1 * f2 + f1,
        )

    def _mat_node(props: dict) -> Tuple[float, ...]:
        px, py = _vec2(props.get("position"))
        rot = float(props.get("rotation", 0.0) or 0.0)
        sx, sy = _vec2(props.get("scale"), (1.0, 1.0))
        cr, sr = math.cos(rot), math.sin(rot)
        return (cr * sx, sr * sx, -sr * sy, cr * sy, px, py)

    tscn_cache: Dict[Path, List[dict]] = {}

    def _expand(path: Path, seen: set, out: dict, order: List[int]) -> dict:
        if path in seen or not path.is_file():
            return out
        seen.add(path)
        nodes = tscn_cache.get(path)
        if nodes is None:
            nodes = _parse_tscn(path.read_text(encoding="utf-8", errors="replace"))
            tscn_cache[path] = nodes
        root = next((n for n in nodes if n["parent"] is None), None)
        if root and root["instance"]:
            _expand(ROOT / "oracle" / root["instance"][6:], seen, out, order)
        for n in nodes:
            if n["parent"] is None:
                continue
            par = "" if n["parent"] in (".", "") else n["parent"]
            full = f"{par}/{n['name']}" if par else n["name"]
            if full not in out:
                out[full] = {"props": dict(n["props"]), "order": order[0]}
                order[0] += 1
            else:
                out[full]["props"].update(n["props"])
        return out

    result: Dict[str, List[List[float]]] = {}
    for k, cnt in socket_counts.items():
        if cnt <= 0 or k not in idb_raw:
            continue
        ent = idb_raw[k]
        gd_rel = str(ent.get("gd") or "").replace("res://", "").replace(".gd", ".tscn")
        tscn = (ROOT / "oracle" / gd_rel) if gd_rel else None
        if not tscn or not tscn.is_file():
            tscn = tscn_by_stem.get(Path(str(ent.get("sprite") or "")).stem)
        if tscn and tscn.is_file():
            nodes = _expand(tscn, set(), {}, [0])
            mats: Dict[str, Tuple[float, ...]] = {"": (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)}

            def _gm(p: str) -> Tuple[float, ...]:
                if p in mats:
                    return mats[p]
                par = p.rsplit("/", 1)[0] if "/" in p else ""
                props = dict(nodes[p]["props"]) if p in nodes else {}
                if p == "Icon/Sockets" and "Icon" in nodes:
                    isx, isy = _vec2(nodes["Icon"]["props"].get("scale"), (1.0, 1.0))
                    if "scale" not in props and (isx != 1.0 or isy != 1.0):
                        props["scale"] = f"Vector2({1.0 / isx}, {1.0 / isy})"
                m = _mat_mul(_gm(par), _mat_node(props))
                mats[p] = m
                return m

            socks: List[List[float]] = []
            for p, _ in sorted(nodes.items(), key=lambda kv: kv[1]["order"]):
                if p.startswith("Icon/Sockets/") and p.count("/") == 2:
                    m = _gm(p)
                    socks.append([round(m[4], 2), round(m[5], 2)])
            if socks:
                result[k] = socks
                continue

        # Fallback to layer_meta Socket entry if .tscn is unavailable
        ox, oy = ent.get("origin_px") or (0.0, 0.0)
        lm_socks = [
            [round(float(m["x"]) - float(ox), 2), round(float(m["y"]) - float(oy), 2)]
            for m in (ent.get("layer_meta") or [])
            if m.get("tex") == "Socket"
        ]
        if lm_socks:
            result[k] = lm_socks
    return result


def _bag_layer_priority(bi_entry: dict, is_bag: bool) -> int:
    """Match Bag.gd::getBagLayerPriority (0=normal, 1=has effect, 2=Unique)."""
    if not is_bag:
        return 0
    if bi_entry.get("rarity") == "Unique":
        return 2
    methods = (bi_entry.get("behavior") or {}).get("methods") or {}
    if any(k in methods for k in ("onCombatStart", "onItemPlaced", "canApplyEffect", "onCooldownTriggered")):
        return 1
    return 0


def _trim_memory() -> None:
    """Force Python GC and glibc heap trim on Linux to return freed pages to the OS."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except Exception:
            pass


def _current_rss_mb() -> float:
    """Return current process VmRSS in MiB on Linux, or 0.0 elsewhere."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fp:
            for line in fp:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return 0.0


class AppRuntime:
    """Holds preloaded catalog, sprites metadata, opponents bank, and backpack solver context."""

    def __init__(
        self,
        *,
        load_opponents: bool = True,
        password: str = "",
        max_budget_s: float = 28.0,
        max_queue: int = 4,
        surrogate_ckpt: Optional[Path] = None,
        policy_ckpt: Optional[Path] = None,
        affinity_ckpt: Optional[Path] = None,
        n_threads: Optional[int] = None,
        placement_method: Optional[str] = None,
        relations: Optional[Path] = None,
        reward_policy: Optional[Path] = None,
        max_opponents_per_round: int = 0,
        device: Optional[str] = None,
    ) -> None:
        t0 = time.monotonic()
        self.password = password or ""
        self.max_budget_s = max(2.0, min(60.0, float(max_budget_s)))
        self.max_queue = max(1, int(max_queue))
        self.cat = get_catalog()
        self.gem_ids, self.socket_counts = socket_catalog()
        self.item_db = load_items()
        bi_raw = json.loads((ROOT / "assets" / "battle_items.json").read_text(encoding="utf-8"))["items"]
        idb_raw = json.loads((ROOT / "assets" / "item_db.json").read_text(encoding="utf-8"))
        rt_v3_path = ROOT / "dist" / "native_1_1_10" / "gd_core_runtime.json"
        rt_path = rt_v3_path if rt_v3_path.exists() else (ROOT / "assets" / "gd_core_runtime.json")
        rt_raw = json.loads(rt_path.read_text(encoding="utf-8"))["items"]

        threads = int(n_threads) if n_threads is not None else min(10, max(2, os.cpu_count() or 2))
        self.n_threads = threads
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        use_v5 = placement_method in (None, "v5") and (
            surrogate_ckpt is None or "backpack_v3" in str(surrogate_ckpt) or "v5_" in Path(surrogate_ckpt).name
        )
        self.v3_cat = None
        self.v3_surrogate: Optional[V5SurrogateScorer] = None
        self.v3_affinity: Optional[FastAffinityPlacer] = None
        self.v3_spatial_policy: Optional[SpatialPolicyRunner] = None
        self.solver_ctx: Optional[SolverContext] = None
        self.affinity_ckpt_name = ""

        if use_v5:
            self.placement_method = "v5"
            v3_ckpt_dir = OUTPUT_V3_DIR / "checkpoints"
            def _pick_ckpt(explicit: Optional[Path], *names: str) -> Path:
                if explicit is not None:
                    return Path(explicit)
                for name in names:
                    cand = v3_ckpt_dir / name
                    if cand.exists():
                        return cand
                return v3_ckpt_dir / names[-1]

            s_path = _pick_ckpt(surrogate_ckpt, "v5_r5_best.pt", "v5_r3_best.pt")
            p_path = _pick_ckpt(policy_ckpt, "spatial_policy_v5_r5.pt", "spatial_policy_v4_r3.pt")
            a_path = _pick_ckpt(affinity_ckpt, "affinity_r5_best.pt", "affinity_r3_best.pt")
            if not s_path.exists():
                raise FileNotFoundError(f"Missing v5 surrogate checkpoint: {s_path}")
            dev = torch.device(device) if device else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
            self.v3_cat = get_catalog_v3()
            get_placement_table_v3()
            get_v3_simulator()
            self.v3_surrogate = V5SurrogateScorer.from_checkpoints([s_path], device=dev, cat=self.v3_cat)
            if a_path.exists():
                self.v3_affinity = FastAffinityPlacer.from_checkpoint(a_path, cat=self.v3_cat, use_causal_physics=True)
                self.affinity_ckpt_name = a_path.name
            if p_path.exists():
                pm, pdev, _ = load_spatial_policy(p_path, device=dev)
                self.v3_spatial_policy = SpatialPolicyRunner(pm, pdev, self.v3_cat)
            self.surrogate_ckpt_name = s_path.name
            self.policy_ckpt_name = p_path.name if self.v3_spatial_policy is not None else ""
            self.model_version = "v5"
            self.game_version = "1.1.10"
        else:
            release = approved_release() if surrogate_ckpt is None and policy_ckpt is None and placement_method is None else None
            if release:
                surrogate_ckpt, policy_ckpt = (Path(release[key]) for key in ("surrogate", "policy"))
            self.placement_method = placement_method or (release["method"] if release else "v3")
            s_path = Path(surrogate_ckpt) if surrogate_ckpt else (CKPT_DIR / "surrogate_v4_best.pt")
            p_path = Path(policy_ckpt) if policy_ckpt else (CKPT_DIR / "policy_v4.pt")
            self.surrogate_ckpt_name = s_path.name
            self.policy_ckpt_name = p_path.name
            if "_v4" in self.surrogate_ckpt_name and "_v4" in self.policy_ckpt_name:
                self.model_version = "v4"
            elif "_v3" in self.surrogate_ckpt_name and "_v3" in self.policy_ckpt_name:
                self.model_version = "v3"
            elif "_v2" in self.surrogate_ckpt_name and "_v2" in self.policy_ckpt_name:
                self.model_version = "v2"
            else:
                self.model_version = "custom"
            self.game_version = "1.1.9b"
            self.solver_ctx = load_solver_context(
                surrogate_ckpt=s_path,
                policy_ckpt=p_path,
                n_threads=threads,
                allow_missing=False,
                relations=relations, reward_policy=reward_policy,
                device=device or ("cpu" if self.placement_method.startswith("reward-") else None),
            )
        self.solve_lock = threading.Lock()
        self.queue_lock = threading.Lock()
        self.jobs_lock = threading.Lock()
        self.jobs: Dict[str, dict] = {}
        self.buy_jobs_lock = threading.Lock()
        self.buy_jobs: Dict[str, dict] = {}
        self.pending_solves = 0
        self.active_solves = 0
        self.buy_arena = BuyArenaRuntime(
            cat_v3=self.v3_cat,
            surrogate=self.v3_surrogate,
            spatial_policy=self.v3_spatial_policy,
            affinity=self.v3_affinity,
            items_by_id={},
            n_threads=self.n_threads,
        )

        self.opp_by_round: Dict[int, List[dict]] = defaultdict(list)
        if load_opponents:
            opps_v3_path = OUTPUT_V3_DIR / "corpus_1110" / "train_opponents.json"
            opps_v2_path = ROOT / "output" / "backpack_v2" / "corpus" / "train_opponents.json"
            opps_path = opps_v3_path if (use_v5 and opps_v3_path.exists()) else opps_v2_path
            if opps_path.exists():
                opps = json.loads(opps_path.read_text(encoding="utf-8"))
                for o in opps:
                    self.opp_by_round[int(o.get("round") or 1)].append(o)
                del opps
                if max_opponents_per_round > 0:
                    cap_rng = random.Random(42)
                    for r_key, r_list in list(self.opp_by_round.items()):
                        if len(r_list) > max_opponents_per_round:
                            self.opp_by_round[r_key] = cap_rng.sample(r_list, max_opponents_per_round)
                gc.collect()

        sprite_pairs = [
            (sp.key, SPRITES_DIR / idb_raw[sp.key]["sprite"])
            for sp in self.cat.specs
            if (SPRITES_DIR / idb_raw[sp.key]["sprite"]).is_file()
        ]
        self.atlas_meta = ensure_asset_cache(CACHE_DIR, sprite_pairs, ORACLE_TILES)
        atlas_index = self.atlas_meta["index"]
        socket_offsets = _extract_socket_offsets(idb_raw, self.socket_counts)

        self.items_catalog: List[dict] = []
        self.items_by_id: Dict[str, dict] = {}
        for sp in self.cat.specs:
            k = sp.key
            bi_ent = bi_raw[k]
            idb_ent = idb_raw[k]
            rt_ent = rt_raw[k]
            ds = rt_ent["descr"]
            zh, en_display, aliases = _resolve_names(k, bi_ent)
            cell_px = idb_ent["cell_px"]

            rotations: Dict[str, dict] = {}
            for ri, deg in enumerate(ROTATIONS):
                ox_off, oy_off = _compute_origin_board_off(cell_px, deg)
                rotations[str(deg)] = {
                    "h": int(sp.bbox_hw[ri][0]),
                    "w": int(sp.bbox_hw[ri][1]),
                    "occ": [list(rc) for rc in sp.occ_cells[ri]],
                    "aff": [[list(rc) for rc in sp.aff_cells[ri][ci]] for ci in STAR_COLORS],
                    "origin_off": [ox_off, oy_off],
                }

            sprite_name = str(idb_ent["sprite"])
            entry = {
                "id": k,
                "zh": zh,
                "en": en_display,
                "aliases": aliases,
                "is_bag": sp.is_bag,
                "category": bi_ent.get("category") or "unknown",
                "types": list(bi_ent.get("types") or []),
                "rarity": bi_ent.get("rarity") or "Common",
                "price": int(ds.get("price") or 0),
                "size": len(sp.occ_cells[0]),
                "cd": round(float(sp.cd), 2),
                "stamina": round(float(sp.stamina_cost), 2),
                "min_dam": int(ds.get("minDam") or 0),
                "max_dam": int(ds.get("maxDam") or 0),
                "block": int(ds.get("block") or 0),
                "sockets": self.socket_counts.get(k, 0),
                "socket_pos": socket_offsets.get(k, []),
                "has_star": list(sp.has_star_color),
                "bag_priority": _bag_layer_priority(bi_ent, sp.is_bag),
                "sprite": f"/sprites/{sprite_name}",
                "sprite_avif": f"/sprites_avif/{Path(sprite_name).stem}.avif",
                "atlas_idx": int(atlas_index.get(k, -1)),
                "img_w": int(idb_ent["img_w"]),
                "img_h": int(idb_ent["img_h"]),
                "origin_px": [float(idb_ent["origin_px"][0]), float(idb_ent["origin_px"][1])],
                "rotations": rotations,
            }
            self.items_catalog.append(entry)
            self.items_by_id[k] = entry

        # Sort catalog: bags first (by size asc, then zh), then non-bags (by rarity/zh)
        self.items_catalog.sort(key=lambda x: (0 if x["is_bag"] else 1, x["zh"], x["id"]))
        self.buy_arena.items_by_id = self.items_by_id

        self.buy_meta = {
            "tiers": BUY_TIERS,
            "modes": BUY_MODES,
            "checkpoints": discover_buy_checkpoints(),
        }
        self._catalog_lock = threading.Lock()
        self._rebuild_catalog_cache(load_presets())
        has_surr = self.v3_surrogate is not None if self.placement_method == "v5" else (self.solver_ctx and self.solver_ctx.surrogate is not None)
        has_pol = self.v3_spatial_policy is not None if self.placement_method == "v5" else (self.solver_ctx and self.solver_ctx.policy_net is not None)
        print(
            f"[web_tool] Ready in {time.monotonic() - t0:.2f}s | "
            f"model={self.model_version} ({self.surrogate_ckpt_name} + {self.policy_ckpt_name}"
            f"{' + ' + self.affinity_ckpt_name if self.affinity_ckpt_name else ''}) | "
            f"items={len(self.items_catalog)} | "
            f"opponents={sum(len(v) for v in self.opp_by_round.values())} | "
            f"surrogate={'Y' if has_surr else 'N'} | "
            f"policy={'Y' if has_pol else 'N'}"
        )

    def _rebuild_catalog_cache(self, presets: List[dict]) -> None:
        raw = json.dumps(
            {
                "rows": ROWS,
                "cols": COLS,
                "max_budget_s": self.max_budget_s,
                "model_version": self.model_version,
                "game_version": self.game_version,
                "surrogate_ckpt": self.surrogate_ckpt_name,
                "policy_ckpt": self.policy_ckpt_name,
                "affinity_ckpt": self.affinity_ckpt_name,
                "atlas": {
                    "url": self.atlas_meta["url"],
                    "png_url": self.atlas_meta["png_url"],
                    "cols": self.atlas_meta["cols"],
                    "rows": self.atlas_meta["rows"],
                    "cell": self.atlas_meta["cell"],
                },
                "items": self.items_catalog,
                "characters": CHARACTER_OPTIONS,
                "presets": presets,
                "buy_ai": self.buy_meta,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        gz = gzip.compress(raw, compresslevel=6)
        with self._catalog_lock:
            self.catalog_bytes = raw
            self.catalog_gzip = gz

    def save_preset(self, payload: dict) -> Tuple[int, dict]:
        try:
            entry, all_presets = save_user_preset(
                name=payload.get("name") or "",
                character=payload.get("character") or "Ranger",
                round_num=payload.get("round") or 10,
                items=payload.get("items") or [],
                valid_item_ids=set(self.items_by_id.keys()),
                valid_characters={c["id"] for c in CHARACTER_OPTIONS},
            )
            self._rebuild_catalog_cache(all_presets)
            return 200, {"preset": entry, "presets": all_presets}
        except ValueError as exc:
            return 400, {"error": str(exc)}

    def delete_preset(self, payload: dict) -> Tuple[int, dict]:
        try:
            deleted, all_presets = delete_user_preset(payload.get("id") or "")
        except ValueError as exc:
            return 400, {"error": str(exc)}
        if not deleted:
            return 404, {"error": "未找到对应的示例阵容，可能已被删除。"}
        self._rebuild_catalog_cache(all_presets)
        return 200, {"deleted": True, "presets": all_presets}

    def _enrich_solution(self, board: dict, solve_res: dict) -> dict:
        """Compile placed board to expose bag coverage, bridging, and star hit edges."""
        v = validate_layout(board.get("items") or [], self.item_db)
        cb = self.cat.compile_board(board)

        placed_entries = [e for e in (board.get("items") or []) if not e.get("storage") and "at" in e]
        bag_cells_count = int((cb.bag_occ >= 0).sum())
        filled_cells_count = int((cb.item_occ >= 0).sum())

        # Count how many bags each placed non-bag item overlaps (bridging)
        bag_overlap_map: Dict[int, List[dict]] = defaultdict(list)
        star_hits: List[dict] = []

        for ei in range(len(cb.edge_src)):
            src = int(cb.edge_src[ei])
            dst = int(cb.edge_dst[ei])
            et = int(cb.edge_type[ei])
            compat = bool(cb.edge_feat[ei, 0] > 0.5)
            if et in STAR_COLORS:
                star_hits.append({
                    "src": src,
                    "dst": dst,
                    "color": et,
                    "compat": compat,
                })
            elif et == 4:
                # Bag (src) contains item (dst)
                bag_id = placed_entries[src]["id"] if src < len(placed_entries) else ""
                bag_overlap_map[dst].append({
                    "bag_idx": src,
                    "bag_id": bag_id,
                    "bag_zh": self.items_by_id.get(bag_id, {}).get("zh", bag_id),
                    "compat": compat,
                })

        bridge_items = sum(1 for v_list in bag_overlap_map.values() if len(v_list) >= 2)
        compat_stars = sum(1 for s in star_hits if s["compat"])

        return {
            "board": board,
            "valid": bool(v.valid),
            "errors": list(v.errors),
            "star_hits": star_hits,
            "bag_overlaps": {str(k): val for k, val in bag_overlap_map.items()},
            "metrics": {
                "win_rate": float(solve_res.get("win_rate", 0.0)),
                "mean_margin": float(solve_res.get("mean_margin", 0.0)),
                "total_sims": int(solve_res.get("total_sims", 0)),
                "eval_count": int(solve_res.get("eval_count", 0)),
                "unique_seen": int(solve_res.get("unique_seen", 0)),
                "elapsed_s": round(float(solve_res.get("elapsed_s", 0.0)), 2),
                "origin": str(solve_res.get("origin", "")),
                "model_version": self.model_version,
                "bag_cells": bag_cells_count,
                "filled_cells": filled_cells_count,
                "bridge_items": bridge_items,
                "compat_stars": compat_stars,
                "total_stars": len(star_hits),
                "placed_count": len(placed_entries),
                "storage_count": len(board.get("storage") or []) + len(board.get("gem_pool") or []),
                "method": solve_res.get("method", "v3"),
            },
        }

    def _prepare_solve_inputs(self, payload: dict) -> Tuple[Optional[Tuple[int, dict]], Optional[Tuple[dict, list, int, float]]]:
        character = str(payload.get("character") or "Ranger")
        valid_chars = {c["id"] for c in CHARACTER_OPTIONS}
        if character not in valid_chars:
            return (400, {"error": f"未知职业: {character}"}), None

        try:
            rnd = max(1, min(18, int(payload.get("round") or 10)))
        except (TypeError, ValueError):
            rnd = 10

        try:
            budget_s = max(2.0, min(self.max_budget_s, float(payload.get("budget_s") or min(10.0, self.max_budget_s))))
        except (TypeError, ValueError):
            budget_s = min(10.0, self.max_budget_s)

        raw_seed = payload.get("seed")
        seed = int(raw_seed) if raw_seed is not None else random.randint(1, 999999)

        raw_items = payload.get("items") or []
        loose = payload.get("gem_pool", [])
        if not isinstance(raw_items, list):
            return (400, {"error": "items 必须是物品数组。"}), None
        if not isinstance(loose, list) or any(not isinstance(g, str) or g not in self.gem_ids for g in loose):
            return (400, {"error": "gem_pool 必须是有效的宝石 ID 数组。"}), None
        expanded_items: List[dict] = []
        bag_total_cells = 0
        for index, row in enumerate(raw_items):
            if not isinstance(row, dict):
                continue
            item_id = str(row.get("id") or "")
            if item_id not in self.items_by_id:
                return (400, {"error": f"未知物品 ID: {item_id}"}), None
            try:
                cnt = int(row.get("count", 1))
            except (TypeError, ValueError):
                cnt = 1
            if cnt <= 0:
                continue
            meta = self.items_by_id[item_id]
            if meta["is_bag"]:
                bag_total_cells += meta["size"] * cnt
            gems = row.get("gems", [])
            if not isinstance(gems, list) or len(gems) > self.socket_counts.get(item_id, 0) or any(
                g is not None and (not isinstance(g, str) or g not in self.gem_ids) for g in gems
            ):
                return (400, {"error": f"{item_id} 的宝石槽无效。"}), None
            instance = {key: row[key] for key in ("effects", "pd", "crafted") if key in row}
            if "effects" in instance or "pd" in instance:
                try:
                    validate_instance_effects({**instance, "id": item_id}, self.item_db, index)
                except (TypeError, ValueError) as exc:
                    return (400, {"error": str(exc)}), None
            for _ in range(cnt):
                expanded_items.append({"id": item_id, "gems": list(gems), **instance})

        if not expanded_items:
            return (400, {"error": "储物箱为空，请先在右侧添加至少一个背包或物品。"}), None

        if bag_total_cells > ROWS * COLS:
            return (
                400,
                {
                    "error": f"当前所选背包总占格数为 {bag_total_cells} 格，已超过棋盘上限 {ROWS * COLS} 格，请减少部分背包后再生成摆盘。"
                },
            ), None

        state = {
            "name": "web_tool_request",
            "character": character,
            "round": rnd,
            "rating": 450.0,
            "class_modifiers": {},
            "items": expanded_items,
            "storage": [],
        }

        if loose or "gem_pool" in payload or any(any(entry["gems"]) for entry in expanded_items):
            state["gem_pool"] = loose
            try:
                gem_inventory(state)
            except ValueError as exc:
                return (400, {"error": str(exc)}), None

        if self.opp_by_round.get(rnd):
            opp_pool = sample_opponents_for_state(state, self.opp_by_round, 48, random.Random(seed))
        else:
            all_opps = [o for lst in self.opp_by_round.values() for o in lst]
            if not all_opps:
                all_opps = [
                    {
                        "name": "fallback_opp",
                        "character": "Ranger",
                        "round": rnd,
                        "rating": 450.0,
                        "class_modifiers": {},
                        "items": [
                            {"id": "Leather Bag", "at": [2, 3], "r": 0},
                            {"id": "Wooden Sword", "at": [2, 3], "r": 0},
                        ],
                        "storage": [],
                    }
                ]
            opp_pool = random.Random(seed).sample(all_opps, min(48, len(all_opps)))

        return None, (state, opp_pool, seed, budget_s)

    def _run_solve_core(self, state: dict, opp_pool: list, seed: int, budget_s: float) -> Tuple[int, dict]:
        with self.queue_lock:
            self.active_solves += 1
        solve_res = None
        try:
            method = self.placement_method
            if method == "v5":
                if self.n_threads <= 4:
                    stage_fights = (8, 16, 32) if budget_s <= 6.5 else ((8, 16, 40) if budget_s <= 13.0 else (8, 18, 48))
                else:
                    stage_fights = (32, 64, 160)
                solve_res = solve_board_v3(
                    state,
                    opp_pool,
                    seed=seed,
                    budget_s=budget_s,
                    n_threads=self.n_threads,
                    stage_fights=stage_fights,
                    surrogate_fn=self.v3_surrogate,
                    affinity_placer=self.v3_affinity,
                    spatial_policy=self.v3_spatial_policy,
                )
                solve_res["board"].pop("gem_pool", None)
                solve_res.setdefault("method", "v5")
            else:
                if method == "v3" and "gem_pool" in state:
                    method = "gems"
                solve_res = solve_state(
                    state,
                    opp_pool,
                    seed=seed,
                    budget_s=budget_s,
                    ctx=self.solver_ctx,
                    method=method,
                    live_deferred=True,
                )
            res = self._enrich_solution(solve_res["board"], solve_res)
            return 200, res
        except RuntimeError as exc:
            msg_low = str(exc).lower()
            if any(k in msg_low for k in ("not enough memory", "out of memory", "can't allocate", "bad_alloc")):
                traceback.print_exc()
                return 500, {"error": f"服务器内存不足（请稍后重试或缩短思考时间）：{exc}"}
            return 400, {
                "error": f"背包形状无法拼入 7×9 棋盘（或模型无法找到合法摆盘）：{exc}。请调整背包组合后重试。"
            }
        except Exception as exc:
            traceback.print_exc()
            return 500, {"error": f"模型推理出错：{type(exc).__name__}: {exc}"}
        finally:
            del solve_res
            _trim_memory()
            with self.queue_lock:
                self.active_solves = max(0, self.active_solves - 1)

    def solve(self, payload: dict) -> Tuple[int, dict]:
        err, prepared = self._prepare_solve_inputs(payload)
        if err is not None:
            return err
        assert prepared is not None
        state, opp_pool, seed, budget_s = prepared

        with self.queue_lock:
            if self.pending_solves >= self.max_queue:
                return 429, {"error": f"当前已有 {self.pending_solves} 个摆盘任务在排队/计算中，请稍后再试。"}
            self.pending_solves += 1

        try:
            with self.solve_lock:
                return self._run_solve_core(state, opp_pool, seed, budget_s)
        finally:
            with self.queue_lock:
                self.pending_solves = max(0, self.pending_solves - 1)

    def start_solve_async(self, payload: dict) -> Tuple[int, dict]:
        err, prepared = self._prepare_solve_inputs(payload)
        if err is not None:
            return err
        assert prepared is not None
        state, opp_pool, seed, budget_s = prepared

        with self.queue_lock:
            if self.pending_solves >= self.max_queue:
                return 429, {"error": f"当前已有 {self.pending_solves} 个摆盘任务在排队/计算中，请稍后再试。"}
            self.pending_solves += 1
            pending_now = self.pending_solves

        job_id = secrets.token_urlsafe(12)
        now = time.monotonic()
        with self.jobs_lock:
            # Prune completed jobs older than 180s and keep at most 5 recent finished jobs
            finished = [
                (jid, j.get("finished_at", now))
                for jid, j in self.jobs.items()
                if j["status"] in ("done", "error")
            ]
            finished.sort(key=lambda kv: kv[1], reverse=True)
            for idx, (jid, fin_t) in enumerate(finished):
                if idx >= 5 or (now - fin_t) > 180.0:
                    del self.jobs[jid]
            self.jobs[job_id] = {
                "status": "queued",
                "created_at": now,
                "started_at": None,
                "finished_at": None,
                "budget_s": budget_s,
                "result": None,
                "error": None,
                "error_code": 500,
            }

        def worker() -> None:
            try:
                status = 500
                body: dict = {"error": "生成摆盘失败"}
                try:
                    with self.solve_lock:
                        with self.jobs_lock:
                            if job_id in self.jobs:
                                self.jobs[job_id]["status"] = "running"
                                self.jobs[job_id]["started_at"] = time.monotonic()
                        status, body = self._run_solve_core(state, opp_pool, seed, budget_s)
                except Exception as exc:
                    traceback.print_exc()
                    status, body = 500, {"error": f"模型推理出错：{type(exc).__name__}: {exc}"}
                with self.jobs_lock:
                    job = self.jobs.get(job_id)
                    if job is not None:
                        job["finished_at"] = time.monotonic()
                        if status == 200:
                            job["status"] = "done"
                            job["result"] = body
                        else:
                            job["status"] = "error"
                            job["error_code"] = status
                            job["error"] = body.get("error") or "生成摆盘失败"
            finally:
                with self.queue_lock:
                    self.pending_solves = max(0, self.pending_solves - 1)

        threading.Thread(target=worker, daemon=True).start()
        return 202, {"job_id": job_id, "budget_s": budget_s, "pending": pending_now}

    def get_solve_status(self, job_id: str) -> Tuple[int, dict]:
        with self.jobs_lock:
            job = self.jobs.get(job_id)
            if job is None:
                return 404, {"error": "任务不存在或已过期，请重新点击生成摆盘。"}
            now = time.monotonic()
            status = job["status"]
            ref_t = job["started_at"] if job["started_at"] is not None else job["created_at"]
            elapsed = round(max(0.0, (job["finished_at"] or now) - ref_t), 1)
            payload: Dict[str, Any] = {
                "job_id": job_id,
                "status": status,
                "elapsed_s": elapsed,
                "budget_s": job["budget_s"],
            }
            if status == "done":
                payload["result"] = job["result"]
            elif status == "error":
                payload["error"] = job["error"]
                payload["error_code"] = job["error_code"]
            return 200, payload

    def start_buy_run_async(self, payload: dict) -> Tuple[int, dict]:
        tier_id = str(payload.get("tier") or "diamond")
        if tier_id not in {t["id"] for t in BUY_TIERS}:
            return 400, {"error": f"未知段位: {tier_id}"}
        ckpt_id = str(payload.get("ckpt") or "")
        mode = str(payload.get("mode") or "balanced")
        if mode not in {m["id"] for m in BUY_MODES}:
            mode = "balanced"
        rule_mode = str(payload.get("rule_mode") or "ranked")
        if rule_mode not in ("ranked", "symmetric"):
            rule_mode = "ranked"
        try:
            temperature = max(0.0, min(1.0, float(payload.get("temperature") or 0.0)))
        except (TypeError, ValueError):
            temperature = 0.0
        raw_seed = payload.get("seed")
        try:
            seed = int(raw_seed) if raw_seed not in (None, "", "random") else None
        except (TypeError, ValueError):
            return 400, {"error": "随机种子必须为整数。"}

        with self.queue_lock:
            if self.pending_solves >= self.max_queue:
                return 429, {"error": f"当前已有 {self.pending_solves} 个计算任务在排队/运行中，请稍后再试。"}
            self.pending_solves += 1
            pending_now = self.pending_solves

        job_id = secrets.token_urlsafe(12)
        now = time.monotonic()
        with self.buy_jobs_lock:
            finished = [
                (jid, j.get("finished_at", now))
                for jid, j in self.buy_jobs.items()
                if j["status"] in ("done", "error")
            ]
            finished.sort(key=lambda kv: kv[1], reverse=True)
            for idx, (jid, fin_t) in enumerate(finished):
                if idx >= 4 or (now - fin_t) > 240.0:
                    del self.buy_jobs[jid]
            self.buy_jobs[job_id] = {
                "status": "queued",
                "created_at": now,
                "started_at": None,
                "finished_at": None,
                "rounds": [],
                "summary": None,
                "result": None,
                "error": None,
                "error_code": 500,
            }

        def _on_round(round_rec: dict, summary_now: dict) -> None:
            with self.buy_jobs_lock:
                job = self.buy_jobs.get(job_id)
                if job is not None:
                    job["rounds"].append(round_rec)
                    job["summary"] = summary_now

        def worker() -> None:
            try:
                with self.solve_lock:
                    with self.buy_jobs_lock:
                        if job_id in self.buy_jobs:
                            self.buy_jobs[job_id]["status"] = "running"
                            self.buy_jobs[job_id]["started_at"] = time.monotonic()
                    res = self.buy_arena.run_episode(
                        tier_id=tier_id,
                        ckpt_id=ckpt_id,
                        mode=mode,
                        rule_mode=rule_mode,
                        temperature=temperature,
                        seed=seed,
                        enrich_fn=self._enrich_solution,
                        on_round_done=_on_round,
                    )
                with self.buy_jobs_lock:
                    job = self.buy_jobs.get(job_id)
                    if job is not None:
                        job["finished_at"] = time.monotonic()
                        job["status"] = "done"
                        job["summary"] = res["summary"]
                        job["result"] = res
            except Exception as exc:
                traceback.print_exc()
                with self.buy_jobs_lock:
                    job = self.buy_jobs.get(job_id)
                    if job is not None:
                        job["finished_at"] = time.monotonic()
                        job["status"] = "error"
                        job["error_code"] = 500
                        job["error"] = f"购买 AI 运行出错：{type(exc).__name__}: {exc}"
            finally:
                _trim_memory()
                with self.queue_lock:
                    self.pending_solves = max(0, self.pending_solves - 1)

        threading.Thread(target=worker, daemon=True).start()
        return 202, {"job_id": job_id, "pending": pending_now}

    def get_buy_run_status(self, job_id: str) -> Tuple[int, dict]:
        with self.buy_jobs_lock:
            job = self.buy_jobs.get(job_id)
            if job is None:
                return 404, {"error": "对战任务不存在或已过期，请重新开始对战。"}
            now = time.monotonic()
            status = job["status"]
            ref_t = job["started_at"] if job["started_at"] is not None else job["created_at"]
            elapsed = round(max(0.0, (job["finished_at"] or now) - ref_t), 1)
            payload: Dict[str, Any] = {
                "job_id": job_id,
                "status": status,
                "elapsed_s": elapsed,
                "summary": job["summary"],
                "rounds": list(job["rounds"]),
            }
            if status == "done":
                payload["result"] = job["result"]
            elif status == "error":
                payload["error"] = job["error"]
                payload["error_code"] = job["error_code"]
            return 200, payload


class VisualizerHandler(SimpleHTTPRequestHandler):
    """Serves static UI, game sprite/tile assets, catalog API, and solve API."""

    timeout = 15.0

    def __init__(self, *args: Any, runtime: AppRuntime, **kwargs: Any) -> None:
        self.runtime = runtime
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep terminal clean unless HTTP 4xx/5xx or explicit error log
        if len(args) >= 2 and str(args[1]).startswith(("4", "5")):
            super().log_message(format, *args)

    def _accepts_gzip(self) -> bool:
        return "gzip" in (self.headers.get("Accept-Encoding") or "").lower()

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        data: bytes,
        cache: bool = False,
        gzipped: Optional[bytes] = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        payload = data
        if gzipped is not None and self._accepts_gzip():
            payload = gzipped
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        elif gzipped is None and len(data) > 2048 and self._accepts_gzip() and (
            content_type.startswith(("text/", "application/json", "application/javascript"))
        ):
            payload = gzip.compress(data, compresslevel=5)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(payload)))
        if cache:
            self.send_header("Cache-Control", "public, max-age=604800, immutable")
        self.end_headers()
        try:
            self.wfile.write(payload)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status: int, obj: Any) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _serve_file_safe(self, base_dir: Path, rel_name: str, *, cache: bool = True) -> None:
        clean = Path(unquote(rel_name)).name
        if not clean or clean != unquote(rel_name):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        target = base_dir / clean
        if not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(str(target))
        if clean.endswith(".js"):
            ctype = "application/javascript; charset=utf-8"
        elif clean.endswith(".css"):
            ctype = "text/css; charset=utf-8"
        elif clean.endswith(".html"):
            ctype = "text/html; charset=utf-8"
        elif clean.endswith(".avif"):
            ctype = "image/avif"
        self._send_bytes(200, ctype or "application/octet-stream", target.read_bytes(), cache=cache)

    def _check_auth(self) -> bool:
        pwd = self.runtime.password
        if not pwd:
            return True
        auth = self.headers.get("Authorization") or ""
        if auth.startswith("Basic "):
            try:
                decoded = base64.b64decode(auth[6:].strip()).decode("utf-8")
                if ":" in decoded:
                    _, sent_pwd = decoded.split(":", 1)
                    if secrets.compare_digest(sent_pwd, pwd):
                        return True
            except Exception:
                pass
        self.send_response(HTTPStatus.UNAUTHORIZED)
        self.send_header("WWW-Authenticate", 'Basic realm="Backpack Battles AI (Enter password, any username)"')
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        msg = "需要访问口令（用户名任意，密码为启动时设置的口令）".encode("utf-8")
        self.send_header("Content-Length", str(len(msg)))
        self.end_headers()
        self.wfile.write(msg)
        return False

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "public, max-age=604800")
            self.end_headers()
            return
        if path == "/api/health":
            with self.runtime.queue_lock:
                busy = self.runtime.active_solves > 0
                pending = self.runtime.pending_solves
            self._send_json(
                200,
                {
                    "ok": True,
                    "busy": busy,
                    "pending": pending,
                    "max_budget_s": self.runtime.max_budget_s,
                    "model_version": self.runtime.model_version,
                    "game_version": self.runtime.game_version,
                    "surrogate_ckpt": self.runtime.surrogate_ckpt_name,
                    "policy_ckpt": self.runtime.policy_ckpt_name,
                    "affinity_ckpt": self.runtime.affinity_ckpt_name,
                },
            )
            return
        if not self._check_auth():
            return
        if path == "/api/catalog":
            with self.runtime._catalog_lock:
                c_bytes = self.runtime.catalog_bytes
                c_gzip = self.runtime.catalog_gzip
            self._send_bytes(
                200,
                "application/json; charset=utf-8",
                c_bytes,
                cache=False,
                gzipped=c_gzip,
            )
            return
        if path == "/api/presets":
            self._send_json(200, {"presets": load_presets()})
            return
        if path == "/api/solve_status":
            qs = parse_qs(parsed.query)
            job_id = (qs.get("id") or [""])[0]
            status, resp = self.runtime.get_solve_status(job_id)
            self._send_json(status, resp)
            return
        if path == "/api/buy_meta":
            self._send_json(200, {
                "tiers": BUY_TIERS,
                "modes": BUY_MODES,
                "checkpoints": discover_buy_checkpoints(),
            })
            return
        if path == "/api/buy_run_status":
            qs = parse_qs(parsed.query)
            job_id = (qs.get("id") or [""])[0]
            status, resp = self.runtime.get_buy_run_status(job_id)
            self._send_json(status, resp)
            return
        if path in ("/static/thumbs_atlas.avif", "/static/thumbs_atlas.png"):
            self._serve_file_safe(CACHE_DIR, Path(path).name, cache=True)
            return
        if path.startswith("/sprites_avif/"):
            rel = path[len("/sprites_avif/"):]
            clean = Path(unquote(rel)).name
            if not clean or clean != unquote(rel):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            target = CACHE_DIR / "sprites_avif" / clean
            if target.is_file():
                self._send_bytes(200, "image/avif", target.read_bytes(), cache=True)
                return
            png_fallback = SPRITES_DIR / f"{Path(clean).stem}.png"
            if png_fallback.is_file():
                self._send_bytes(200, "image/png", png_fallback.read_bytes(), cache=True)
                return
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if path.startswith("/sprites/"):
            self._serve_file_safe(SPRITES_DIR, path[len("/sprites/"):])
            return
        if path.startswith("/tiles_avif/"):
            rel = path[len("/tiles_avif/"):]
            clean = Path(unquote(rel)).name
            if not clean or clean != unquote(rel):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            target = CACHE_DIR / "tiles_avif" / clean
            if target.is_file():
                self._send_bytes(200, "image/avif", target.read_bytes(), cache=True)
                return
            png_fallback = ORACLE_TILES.get(f"{Path(clean).stem}.png")
            if png_fallback and png_fallback.is_file():
                self._send_bytes(200, "image/png", png_fallback.read_bytes(), cache=True)
                return
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if path.startswith("/tiles/"):
            name = unquote(path[len("/tiles/"):])
            target = ORACLE_TILES.get(name)
            if not target or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(200, "image/png", target.read_bytes(), cache=True)
            return
        if path == "/" or path == "":
            self._serve_file_safe(STATIC_DIR, "index.html", cache=False)
            return
        if path.startswith("/static/"):
            self._serve_file_safe(STATIC_DIR, path[len("/static/"):], cache=False)
            return
        super().do_GET()

    def do_POST(self) -> None:
        if not self._check_auth():
            return
        parsed = urlparse(self.path)
        if parsed.path not in ("/api/solve", "/api/solve_start", "/api/buy_run_start", "/api/presets", "/api/presets/delete"):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length"})
            return
        if length <= 0 or length > 2 * 1024 * 1024:
            self._send_json(400, {"error": "Invalid request body size"})
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"JSON 解析失败: {exc}"})
            return

        if parsed.path == "/api/solve_start":
            status, resp = self.runtime.start_solve_async(body)
        elif parsed.path == "/api/buy_run_start":
            status, resp = self.runtime.start_buy_run_async(body)
        elif parsed.path == "/api/presets":
            status, resp = self.runtime.save_preset(body)
        elif parsed.path == "/api/presets/delete":
            status, resp = self.runtime.delete_preset(body)
        else:
            status, resp = self.runtime.solve(body)
        self._send_json(status, resp)


class FastHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, TimeoutError, OSError)):
            return
        super().handle_error(request, client_address)


def main() -> int:
    ap = argparse.ArgumentParser(description="Backpack Battles v5 placement web visualizer")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--password", default=os.environ.get("BPB_WEB_PASSWORD", ""), help="Optional HTTP Basic Auth password")
    ap.add_argument("--max-budget", type=float, default=float(os.environ.get("BPB_MAX_BUDGET", "28")), help="Max solve budget seconds")
    ap.add_argument("--max-queue", type=int, default=4, help="Max concurrent+queued solve requests")
    ap.add_argument("--surrogate", type=Path, default=None, help="Optional path to surrogate checkpoint")
    ap.add_argument("--policy", type=Path, default=None, help="Optional path to policy checkpoint")
    ap.add_argument("--affinity", type=Path, default=None, help="Optional path to affinity checkpoint (v5)")
    ap.add_argument("--relations", type=Path)
    ap.add_argument("--reward-policy", type=Path)
    ap.add_argument("--method", choices=("v5", "v3", "gems", "geometry", "joint", "reward-B", "reward-C", "reward-D"))
    ap.add_argument("--device", default=None, help="Optional torch device override (e.g. cpu, cuda)")
    ap.add_argument("--threads", type=int, default=0, help="Simulator threads (0=auto by CPU count)")
    ap.add_argument("--max-opponents-per-round", type=int, default=0, help="Optional cap per round to save RAM (0=all)")
    ap.add_argument("--recycle-rss-mb", type=float, default=0.0, help="If >0, exit cleanly when idle & VmRSS exceeds MB")
    ap.add_argument("--no-opponents", action="store_true", help="Skip loading train_opponents.json (debug only)")
    ap.add_argument("--open", action="store_true", help="Open web UI in default browser after startup")
    ap.add_argument("--no-open", action="store_true", help="Disable auto-opening browser")
    args = ap.parse_args()

    runtime = AppRuntime(
        load_opponents=not args.no_opponents,
        password=args.password,
        max_budget_s=args.max_budget,
        max_queue=args.max_queue,
        surrogate_ckpt=args.surrogate,
        policy_ckpt=args.policy,
        affinity_ckpt=args.affinity,
        n_threads=args.threads if args.threads > 0 else None,
        placement_method=args.method,
        relations=args.relations, reward_policy=args.reward_policy,
        max_opponents_per_round=max(0, args.max_opponents_per_round),
        device=args.device,
    )

    if args.recycle_rss_mb > 0:
        limit_mb = float(args.recycle_rss_mb)

        def _idle_recycler() -> None:
            while True:
                time.sleep(15.0)
                rss = _current_rss_mb()
                if rss <= limit_mb:
                    continue
                now = time.monotonic()
                with runtime.queue_lock:
                    busy_or_queued = runtime.pending_solves > 0 or runtime.active_solves > 0
                if busy_or_queued:
                    continue
                with runtime.jobs_lock:
                    recent_job = any(
                        j["status"] in ("queued", "running") or (now - j.get("finished_at", now)) < 35.0
                        for j in runtime.jobs.values()
                    )
                if recent_job:
                    continue
                print(f"[web_tool] Idle VmRSS={rss:.1f}MB > {limit_mb:.0f}MB; recycling worker cleanly.", flush=True)
                os._exit(0)

        threading.Thread(target=_idle_recycler, daemon=True).start()
    handler = partial(VisualizerHandler, runtime=runtime)
    server = FastHTTPServer((args.host, args.port), handler)
    auth_mode = "ON (Basic Auth)" if args.password else "OFF"
    browse_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    url = f"http://{browse_host}:{args.port}"
    print(f"[web_tool] Listening on http://{args.host}:{args.port} | auth={auth_mode} | max_budget={runtime.max_budget_s:.0f}s", flush=True)
    if args.open and not args.no_open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[web_tool] Shutting down.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
