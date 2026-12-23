"""Preset loadout storage for web_tool placement visualizer."""
from __future__ import annotations

import json
from pathlib import Path
import secrets
import threading
import time
from typing import Dict, List, Optional, Set, Tuple

PRESETS: List[dict] = []

USER_PRESETS_PATH = Path(__file__).resolve().parent / "user_presets.json"
_PRESETS_LOCK = threading.Lock()


def _normalize_preset_row(row: AnyLike) -> Optional[dict]:
    if not isinstance(row, dict):
        return None
    pid = str(row.get("id") or "").strip()
    name = str(row.get("name") or "").strip()
    character = str(row.get("character") or "Ranger").strip()
    try:
        rnd = max(1, min(18, int(row.get("round") or 10)))
    except (TypeError, ValueError):
        rnd = 10
    raw_items = row.get("items") or []
    if not pid or not name or not isinstance(raw_items, list):
        return None
    items: List[dict] = []
    for it in raw_items:
        if not isinstance(it, dict):
            continue
        item_id = str(it.get("id") or "").strip()
        try:
            cnt = int(it.get("count") or 0)
        except (TypeError, ValueError):
            cnt = 0
        if item_id and cnt > 0:
            items.append({"id": item_id, "count": cnt})
    if not items:
        return None
    return {
        "id": pid,
        "name": name,
        "character": character,
        "round": rnd,
        "items": items,
        "custom": True,
    }


AnyLike = object


def _read_user_presets_unlocked() -> List[dict]:
    if not USER_PRESETS_PATH.is_file():
        return []
    try:
        raw = json.loads(USER_PRESETS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(raw, list):
        return []
    out: List[dict] = []
    seen: Set[str] = set()
    for row in raw:
        norm = _normalize_preset_row(row)
        if norm and norm["id"] not in seen:
            seen.add(norm["id"])
            out.append(norm)
    return out


def _write_user_presets_unlocked(rows: List[dict]) -> None:
    USER_PRESETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = USER_PRESETS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(USER_PRESETS_PATH)


def load_presets() -> List[dict]:
    """Return built-in presets (if any) followed by user-saved presets."""
    with _PRESETS_LOCK:
        return list(PRESETS) + _read_user_presets_unlocked()


def save_user_preset(
    *,
    name: str,
    character: str,
    round_num: int,
    items: List[dict],
    valid_item_ids: Optional[Set[str]] = None,
    valid_characters: Optional[Set[str]] = None,
) -> Tuple[dict, List[dict]]:
    """Validate and persist a custom preset to USER_PRESETS_PATH."""
    clean_name = " ".join(str(name or "").split())
    if not clean_name:
        raise ValueError("示例阵容名称不能为空。")
    if len(clean_name) > 60:
        raise ValueError("示例阵容名称不能超过 60 个字符。")

    clean_char = str(character or "Ranger").strip()
    if valid_characters is not None and clean_char not in valid_characters:
        raise ValueError(f"未知职业: {clean_char}")

    try:
        clean_round = max(1, min(18, int(round_num)))
    except (TypeError, ValueError) as exc:
        raise ValueError("回合数无效。") from exc

    if not isinstance(items, list):
        raise ValueError("items 必须是数组。")
    merged: Dict[str, int] = {}
    for row in items:
        if not isinstance(row, dict):
            continue
        item_id = str(row.get("id") or "").strip()
        if not item_id:
            continue
        if valid_item_ids is not None and item_id not in valid_item_ids:
            raise ValueError(f"未知物品 ID: {item_id}")
        try:
            cnt = int(row.get("count") or 0)
        except (TypeError, ValueError):
            cnt = 0
        if cnt > 0:
            merged[item_id] = merged.get(item_id, 0) + cnt
    if not merged:
        raise ValueError("当前储物箱为空，请先添加背包或物品后再保存示例阵容。")

    entry = {
        "id": f"custom_{int(time.time() * 1000)}_{secrets.token_hex(3)}",
        "name": clean_name,
        "character": clean_char,
        "round": clean_round,
        "items": [{"id": k, "count": v} for k, v in merged.items()],
        "custom": True,
    }

    with _PRESETS_LOCK:
        rows = _read_user_presets_unlocked()
        rows.insert(0, entry)
        _write_user_presets_unlocked(rows)
        all_presets = list(PRESETS) + rows
    return entry, all_presets


def delete_user_preset(preset_id: str) -> Tuple[bool, List[dict]]:
    """Delete a user-saved preset by ID. Returns (deleted, updated_list)."""
    pid = str(preset_id or "").strip()
    if not pid:
        raise ValueError("请先选择要删除的示例阵容。")
    with _PRESETS_LOCK:
        rows = _read_user_presets_unlocked()
        kept = [r for r in rows if r["id"] != pid]
        deleted = len(kept) != len(rows)
        if deleted:
            _write_user_presets_unlocked(kept)
        all_presets = list(PRESETS) + kept
    return deleted, all_presets
