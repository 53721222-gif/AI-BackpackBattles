"""7x9 board geometry and independent lineup validation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

ROWS, COLS = 7, 9
ROTATIONS = (0, 90, 180, 270)


def rotated_cells(item_db: dict, item_id: str, rotation: int) -> tuple[tuple[int, int], ...]:
    raw = ((item_db[item_id].get("grid") or {}).get("collision_cells") or [[0, 0]])
    points = []
    for x, y in raw:
        if rotation % 360 == 0:
            p = (x, y)
        elif rotation % 360 == 90:
            p = (-y, x)
        elif rotation % 360 == 180:
            p = (-x, -y)
        elif rotation % 360 == 270:
            p = (y, -x)
        else:
            raise ValueError("rotation must be 0/90/180/270")
        points.append(p)
    min_x = min(x for x, _ in points)
    min_y = min(y for _, y in points)
    return tuple(sorted((x - min_x, y - min_y) for x, y in points))


def occupied(item_db: dict, item_id: str, row: int, col: int,
             rotation: int) -> frozenset[tuple[int, int]]:
    return frozenset((row + y, col + x)
                     for x, y in rotated_cells(item_db, item_id, rotation))


def is_bag(item_db: dict, item_id: str) -> bool:
    item = item_db[item_id]
    return item.get("category") == "bag" or "bag" in (item.get("types") or [])


@dataclass
class Validation:
    valid: bool
    errors: list[str]


def validate_layout(items: list[dict], item_db: dict, rows: int = ROWS,
                    cols: int = COLS) -> Validation:
    errors: list[str] = []
    bag_cells: set[tuple[int, int]] = set()
    item_cells: set[tuple[int, int]] = set()
    deferred_contents = []
    for i, entry in enumerate(items):
        item_id = entry.get("id")
        if not item_id or item_id not in item_db:
            errors.append(f"items[{i}]: 未知物品 {item_id!r}")
            continue
        if entry.get("in") is not None:
            deferred_contents.append((i, entry))
            continue
        try:
            row, col = entry["at"]
            rotation = int(entry.get("r", 0)) % 360
            cells = occupied(item_db, item_id, int(row), int(col), rotation)
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"items[{i}]: 坐标或朝向无效 ({exc})")
            continue
        if rotation not in ROTATIONS:
            errors.append(f"items[{i}]: 朝向须为 0/90/180/270")
        outside = [(r, c) for r, c in cells if not (0 <= r < rows and 0 <= c < cols)]
        if outside:
            errors.append(f"items[{i}] {item_id}: 占格超出棋盘 {outside[:3]}")
            continue
        target = bag_cells if is_bag(item_db, item_id) else item_cells
        overlap = target.intersection(cells)
        if overlap:
            errors.append(f"items[{i}] {item_id}: 与同层物品重叠 {sorted(overlap)[:3]}")
        target.update(cells)
    # Board bounds alone do not create support. The corpus explicitly includes
    # all base bags; CoreGrid.bagCells uses those same footprints.
    for i, entry in enumerate(items):
        if entry.get('id') not in item_db or is_bag(item_db, entry['id']) or entry.get('in') is not None:
            continue
        try:
            cells = occupied(item_db, entry['id'], *entry['at'], int(entry.get('r', 0)))
            if not cells <= bag_cells:
                errors.append(f"items[{i}] {entry['id']}: 占格没有背包支撑 {sorted(cells - bag_cells)[:3]}")
        except (KeyError, TypeError, ValueError):
            pass
    # `in` 物品必须落在其父包的占格内，保持容器内容绑定。
    for i, entry in deferred_contents:
        parent = entry.get("in")
        if parent is None or not isinstance(parent, int) or parent < 0 or parent >= len(items):
            if parent is not None:
                errors.append(f"items[{i}]: 容器索引无效 {parent!r}")
            continue
        p = items[parent]
        if not is_bag(item_db, p.get("id", "")):
            errors.append(f"items[{i}]: 容器 {parent} 不是背包")
            continue
        try:
            pr, pc = p["at"]
            pcells = occupied(item_db, p["id"], int(pr), int(pc), int(p.get("r", 0)))
            row, col = entry["at"]
            cells = occupied(item_db, entry["id"], int(row), int(col), int(entry.get("r", 0)))
            overlap = item_cells.intersection(cells)
            if overlap:
                errors.append(f"items[{i}] {entry['id']}: 与其他物品重叠 {sorted(overlap)[:3]}")
            item_cells.update(cells)
            if not pcells.issuperset(cells):
                errors.append(f"items[{i}]: 占格没有完全落在背包 {parent} 内")
            if any(not (0 <= r < rows and 0 <= c < cols) for r, c in cells):
                errors.append(f"items[{i}]: 容器内物品超出棋盘")
        except (KeyError, TypeError, ValueError):
            errors.append(f"items[{i}]: 容器内物品坐标或朝向无效")
    return Validation(not errors, errors)


def to_engine_lineup(layout: dict, *, character: str, round_no: int,
                     class_modifiers: dict | None = None, name="Backpack AI") -> dict:
    """Convert flat v4 item references into the nested v3 format gd_core consumes."""
    entries = layout.get("items") or []
    nodes = []
    for item in entries:
        at = item.get("at", [0, 0])
        nodes.append({"id": item["id"], "row": int(at[0]), "col": int(at[1]),
                      "rotation": int(item.get("r", 0)), "quantity": 1,
                      "container": False, "contents": [],
                      "gems": [{"id": gem} if isinstance(gem, str) else gem
                               for gem in item.get("gems", [])]})
        for field in ("effects", "crafted", "pd"):
            if field in item:
                nodes[-1][field] = item[field]
    roots = []
    for i, (item, node) in enumerate(zip(entries, nodes)):
        parent = item.get("in")
        if parent is None:
            roots.append(node)
        elif not isinstance(parent, int) or parent < 0 or parent >= len(nodes) or parent == i:
            raise ValueError(f"items[{i}].in 容器索引无效: {parent!r}")
        else:
            nodes[parent]["contents"].append(node)
            nodes[parent]["container"] = True
    result = {"version": 3, "meta": {"name": name, "source": "backpack_ai"},
            "character": character, "round": int(round_no),
            "class_modifiers": class_modifiers or {}, "health_override": None,
            "backpack": {"grid": {"rows": ROWS, "cols": COLS}, "items": roots},
            "storage": layout.get("storage", [])}
    for field in ("health_override", "base_max_stamina", "snapshot_stamina"):
        if field in layout:
            result[field] = layout[field]
    return result


def placements(item_db: dict, item_id: str, rows: int = ROWS,
               cols: int = COLS) -> Iterable[dict]:
    for rotation in ROTATIONS:
        shape = rotated_cells(item_db, item_id, rotation)
        height = max(y for _, y in shape) + 1
        width = max(x for x, _ in shape) + 1
        for row in range(rows - height + 1):
            for col in range(cols - width + 1):
                yield {"id": item_id, "at": [row, col], "r": rotation}
