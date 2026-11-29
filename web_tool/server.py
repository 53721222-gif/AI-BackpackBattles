"""Local HTTP server for the Backpack Battles v2 placement visualizer."""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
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
import secrets
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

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
from backpack_v2.solver import SolverContext, approved_release, load_solver_context, solve_state
from backpack_v2.surrogate import CKPT_DIR
from engine.data import load_items
from engine.i18n import _RUNTIME_ZH_OVERRIDE
from web_tool.asset_opt import ensure_asset_cache
from web_tool.presets import PRESETS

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


class AppRuntime:
    """Holds preloaded catalog, sprites metadata, opponents bank, and backpack v4 solver context."""

    def __init__(
        self,
        *,
        load_opponents: bool = True,
        password: str = "",
        max_budget_s: float = 28.0,
        max_queue: int = 4,
        surrogate_ckpt: Optional[Path] = None,
        policy_ckpt: Optional[Path] = None,
        n_threads: Optional[int] = None,
        placement_method: Optional[str] = None,
        relations: Optional[Path] = None,
        reward_policy: Optional[Path] = None,
        max_opponents_per_round: int = 0,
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
        rt_raw = json.loads((ROOT / "assets" / "gd_core_runtime.json").read_text(encoding="utf-8"))["items"]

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

        threads = int(n_threads) if n_threads is not None else min(10, max(2, os.cpu_count() or 2))
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        self.solver_ctx: SolverContext = load_solver_context(
            surrogate_ckpt=s_path,
            policy_ckpt=p_path,
            n_threads=threads,
            allow_missing=False,
            relations=relations, reward_policy=reward_policy,
            device="cpu" if self.placement_method.startswith("reward-") else None,
        )
        self.solve_lock = threading.Lock()
        self.queue_lock = threading.Lock()
        self.jobs_lock = threading.Lock()
        self.jobs: Dict[str, dict] = {}
        self.pending_solves = 0
        self.active_solves = 0

        self.opp_by_round: Dict[int, List[dict]] = defaultdict(list)
        if load_opponents:
            opps_path = ROOT / "output" / "backpack_v2" / "corpus" / "train_opponents.json"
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

        self.catalog_bytes = json.dumps(
            {
                "rows": ROWS,
                "cols": COLS,
                "max_budget_s": self.max_budget_s,
                "model_version": self.model_version,
                "surrogate_ckpt": self.surrogate_ckpt_name,
                "policy_ckpt": self.policy_ckpt_name,
                "atlas": {
                    "url": self.atlas_meta["url"],
                    "png_url": self.atlas_meta["png_url"],
                    "cols": self.atlas_meta["cols"],
                    "rows": self.atlas_meta["rows"],
                    "cell": self.atlas_meta["cell"],
                },
                "items": self.items_catalog,
                "characters": CHARACTER_OPTIONS,
                "presets": PRESETS,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        self.catalog_gzip = gzip.compress(self.catalog_bytes, compresslevel=6)
        print(
            f"[web_tool] Ready in {time.monotonic() - t0:.2f}s | "
            f"model={self.model_version} ({self.surrogate_ckpt_name} + {self.policy_ckpt_name}) | "
            f"items={len(self.items_catalog)} | "
            f"opponents={sum(len(v) for v in self.opp_by_round.values())} | "
            f"surrogate={'Y' if self.solver_ctx.surrogate else 'N'} | "
            f"policy={'Y' if self.solver_ctx.policy_net else 'N'}"
        )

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
        try:
            method = self.placement_method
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
        except RuntimeError as exc:
            return 400, {
                "error": f"背包形状无法拼入 7×9 棋盘（或模型无法找到合法摆盘）：{exc}。请调整背包组合后重试。"
            }
        except Exception as exc:
            return 500, {"error": f"模型推理出错：{type(exc).__name__}: {exc}"}
        finally:
            with self.queue_lock:
                self.active_solves = max(0, self.active_solves - 1)

        res = self._enrich_solution(solve_res["board"], solve_res)
        del solve_res
        gc.collect()
        return 200, res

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
                with self.solve_lock:
                    with self.jobs_lock:
                        if job_id in self.jobs:
                            self.jobs[job_id]["status"] = "running"
                            self.jobs[job_id]["started_at"] = time.monotonic()
                    status, body = self._run_solve_core(state, opp_pool, seed, budget_s)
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


class VisualizerHandler(SimpleHTTPRequestHandler):
    """Serves static UI, game sprite/tile assets, catalog API, and solve API."""

    timeout = 15.0

    def __init__(self, *args: Any, runtime: AppRuntime, **kwargs: Any) -> None:
        self.runtime = runtime
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep terminal clean unless error
        if args and str(args[1]).startswith(("4", "5")):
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
                    "surrogate_ckpt": self.runtime.surrogate_ckpt_name,
                    "policy_ckpt": self.runtime.policy_ckpt_name,
                },
            )
            return
        if not self._check_auth():
            return
        if path == "/api/catalog":
            self._send_bytes(
                200,
                "application/json; charset=utf-8",
                self.runtime.catalog_bytes,
                cache=False,
                gzipped=self.runtime.catalog_gzip,
            )
            return
        if path == "/api/solve_status":
            qs = parse_qs(parsed.query)
            job_id = (qs.get("id") or [""])[0]
            status, resp = self.runtime.get_solve_status(job_id)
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
        if parsed.path not in ("/api/solve", "/api/solve_start"):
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
    ap = argparse.ArgumentParser(description="Backpack Battles v4 placement web visualizer")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--password", default=os.environ.get("BPB_WEB_PASSWORD", ""), help="Optional HTTP Basic Auth password")
    ap.add_argument("--max-budget", type=float, default=float(os.environ.get("BPB_MAX_BUDGET", "28")), help="Max solve budget seconds")
    ap.add_argument("--max-queue", type=int, default=4, help="Max concurrent+queued solve requests")
    ap.add_argument("--surrogate", type=Path, default=None, help="Optional path to surrogate checkpoint")
    ap.add_argument("--policy", type=Path, default=None, help="Optional path to policy checkpoint")
    ap.add_argument("--relations", type=Path)
    ap.add_argument("--reward-policy", type=Path)
    ap.add_argument("--method", choices=("v3", "gems", "geometry", "joint","reward-B","reward-C","reward-D"))
    ap.add_argument("--threads", type=int, default=0, help="Simulator threads (0=auto by CPU count)")
    ap.add_argument("--max-opponents-per-round", type=int, default=0, help="Optional cap per round to save RAM (0=all)")
    ap.add_argument("--no-opponents", action="store_true", help="Skip loading train_opponents.json (debug only)")
    args = ap.parse_args()

    runtime = AppRuntime(
        load_opponents=not args.no_opponents,
        password=args.password,
        max_budget_s=args.max_budget,
        max_queue=args.max_queue,
        surrogate_ckpt=args.surrogate,
        policy_ckpt=args.policy,
        n_threads=args.threads if args.threads > 0 else None,
        placement_method=args.method,
        relations=args.relations, reward_policy=args.reward_policy,
        max_opponents_per_round=max(0, args.max_opponents_per_round),
    )
    handler = partial(VisualizerHandler, runtime=runtime)
    server = FastHTTPServer((args.host, args.port), handler)
    auth_mode = "ON (Basic Auth)" if args.password else "OFF"
    print(f"[web_tool] Listening on http://{args.host}:{args.port} | auth={auth_mode} | max_budget={runtime.max_budget_s:.0f}s")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[web_tool] Shutting down.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
