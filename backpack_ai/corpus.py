"""Streaming readers and leakage-safe run-level corpus preprocessing."""
from __future__ import annotations

import json
import hashlib
import importlib.util
import sys
from pathlib import Path

from .board import rotated_cells, validate_layout


def iter_rows(corpus_dir: Path):
    base = Path(corpus_dir)
    jsonl_files = sorted(base.glob("*.jsonl"))
    if jsonl_files:
        for path in jsonl_files:
            with path.open(encoding="utf-8") as f:
                for line_no, line in enumerate(f):
                    if line.strip():
                        row = json.loads(line)
                        row.setdefault("_source_shard", path.name)
                        row.setdefault("_source_index", line_no)
                        yield row
        return
    decoder = base / "decode_corpus.py"
    if not decoder.exists():
        decoder = Path(__file__).resolve().parents[1] / "output" / "corpus_official" / "decode_corpus.py"
    if not decoder.exists():
        raise RuntimeError("找不到官方解码器 decode_corpus.py。请放在语料目录，或先导出 JSONL。")
    spec = importlib.util.spec_from_file_location("backpack_ai_official_decoder", decoder)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载官方解码器: {decoder}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    official_iter = module.iter_shard_rows
    shards = sorted([*base.glob("*.bin.gz"), *base.glob("*.bin")])
    if not shards:
        raise FileNotFoundError(f"{base} 下没有 .bin.gz 或 .jsonl 语料分片")
    seen = set()
    for shard in shards:  # never include undated_parts; it duplicates undated.bin.gz
        for row_index, row in enumerate(official_iter(str(shard))):
            key = str(row.get("corpus_key") or "")
            if key and key in seen:
                continue
            if key:
                seen.add(key)
            row.setdefault("_source_shard", shard.name)
            row.setdefault("_source_index", row_index)
            yield row


def make_examples(row, gid_to_name, item_to_idx, item_db, rows=7, cols=9, index_map=None):
    from .snapshots import snapshot
    if index_map is None:
        raise ValueError("gem_order/empty_socket_id required; ordinary gid is not a gem index")
    examples = []
    for round_no in range(1, len(row.get("rounds") or []) + 1):
        try:
            snap = snapshot(row, round_no, index_map, item_db)
        except (ValueError, KeyError, TypeError):
            continue
        entries = snap['items']
        examples.append({"run": snap['run'], "round": round_no,
                         "class": int(row['class']) + 1,
                         "items": [item_to_idx[e["id"]] for e in entries],
                         "entries": [{k:v for k,v in e.items() if k not in ('at','r')} for e in entries],
                         "context": {k:snap[k] for k in ('character','health_override','snapshot_stamina','base_max_stamina')},
                         "targets": [[*e["at"], e["r"] // 90] for e in entries],
                         "shapes": [[[x, y] for x, y in rotated_cells(item_db, e["id"], e["r"])]
                                    for e in entries]})
    return examples


def split_run(run_key: str, validation_fraction: float = 0.05) -> str:
    value = int.from_bytes(hashlib.sha256(run_key.encode()).digest()[:8], "big")
    return "validation" if value / 2**64 < validation_fraction else "train"


def write_cache(corpus_dir: Path, output: Path, item_db: dict, index_map: dict,
                limit_runs: int | None = None):
    gid_to_name = {int(k): v for k, v in index_map["index_to_name"].items()}
    item_to_idx = {name: i + 1 for i, name in enumerate(sorted(item_db))}
    stats = {"runs": 0, "eligible_runs": 0, "skipped_rating": 0,
             "skipped_version": 0, "examples": 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as out:
        for row in iter_rows(corpus_dir):
            stats["runs"] += 1
            if row.get("rating") is None or float(row["rating"]) < 300:
                stats["skipped_rating"] += 1
                continue
            version = str(row.get("entry_version") or "")
            if version and version not in ("1.1.9", "1109"):
                stats["skipped_version"] += 1
                continue
            if limit_runs and stats["eligible_runs"] >= limit_runs:
                break
            stats["eligible_runs"] += 1
            for ex in make_examples(row, gid_to_name, item_to_idx, item_db, index_map=index_map):
                ex["split"] = split_run(ex["run"])
                out.write(json.dumps(ex, separators=(",", ":")) + "\n")
                stats["examples"] += 1
    return stats, item_to_idx
