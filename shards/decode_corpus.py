#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Backpack Battles 对局语料解析器：.bin.gz 分片 → JSONL。

分片是「自定义二进制帧容器 + gzip」，不是文本，直接用文本工具打不开。
本脚本把它还原成逐行 JSON：一行 = 一个 run（一局），结构与语料落库时一致
（对局内容 + 逐轮战斗前棋盘快照，物品含 gid/x/y/f 与可选宝石 g、宝石朝向 pd）。

用法（Python 3.8+，只用标准库）：

    python decode_corpus.py 2026-09-27.bin.gz                 # JSONL 输出到标准输出
    python decode_corpus.py 2026-09-27.bin.gz -o runs.jsonl   # 写入文件
    python decode_corpus.py 2026-09-27.bin.gz --limit 2 --pretty   # 前两局、带缩进
    python decode_corpus.py 2026-09-27.bin.gz --summary       # 只打统计
    python decode_corpus.py --all ./corpus/shards -o corpus.jsonl  # 目录内全部分片合并

输出编码固定 UTF-8。大分片（例如 undated.bin.gz）按帧流式解析，内存占用与该局
盘面同量级，不随文件体积增长。

还原后的数据可直接在 Python 里用 json.loads 读，也可转 CSV/Parquet，或用任何
语言的 JSON 库读（结构与原版语料相同：rounds 为数组，items 为对象数组）。
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import struct
import sys

MAGIC = b"BPBCRP01"
CODEC_VERSION = 1
GZIP_MAGIC = b"\x1f\x8b"

# 字段表：顺序 = field_id - 1（改动必须递增 CODEC_VERSION）
FIELDS: tuple[tuple[str, str], ...] = (
    ("rating", "f64"),
    ("class", "int"),
    ("entry_version", "str"),
    ("results", "intlist"),
    ("rounds", "rounds"),
    ("player_id", "str"),
    ("run_id", "str"),
    ("encoded_name", "str"),
    ("timestamp_ms", "f64n"),
    ("score_seq", "intn"),
    ("problems", "int"),
    ("meta_ok", "bool"),
    ("pool", "str"),
    ("main_pool", "bool"),
    ("source", "str"),
    ("sources", "strlist"),
    ("snapshots", "strlist"),
    ("corpus_key", "str"),
    ("corpus_key_kind", "str"),
    ("player_name", "strn"),
    ("name_decoded", "booln"),
    ("values", "flistn"),
    ("unknown_gids", "intlistn"),
)
FIELD_NAME = {i + 1: name for i, (name, _k) in enumerate(FIELDS)}
FIELD_KIND = {name: kind for name, kind in FIELDS}
NULLABLE_KINDS = {"f64n", "intn", "strn", "booln", "flistn", "intlistn"}


class CorpusDecodeError(ValueError):
    """分片格式/内容错误（版本不符、容器截断、字段非法）。"""


class _Src:
    """顺序读取源（标准输入流 / gzip 解压流 / 内存块皆可）。"""

    __slots__ = ("f",)

    def __init__(self, f) -> None:
        self.f = f

    def read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise CorpusDecodeError(f"容器截断：需 {n}B，仅得 {len(b)}B")
        return b

    def u8(self) -> int:
        return self.read(1)[0]

    def varint(self) -> int:
        shift = out = 0
        while True:
            x = self.u8()
            out |= (x & 0x7F) << shift
            if not x & 0x80:
                return out
            shift += 7
            if shift > 63:
                raise CorpusDecodeError("varint 超 64bit（数据损坏）")

    def f64(self) -> float:
        return float(struct.unpack("<d", self.read(8))[0])

    def blob(self) -> bytes:
        return self.read(self.varint())


def _json_obj(b: bytes, where: str) -> dict:
    try:
        obj = json.loads(b.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorpusDecodeError(f"{where} 附加字段 JSON 损坏：{exc}") from exc
    if not isinstance(obj, dict):
        raise CorpusDecodeError(f"{where} 附加字段非对象")
    return obj


def _dec_item(s: _Src, where: str) -> dict:
    flags = s.u8()
    if flags & 0xC0:
        raise CorpusDecodeError(f"{where} 物品标志保留位非零：{flags:#x}")
    f = flags & 3
    has_g = bool(flags & 4)
    has_pd = bool(flags & 8)
    packed = bool(flags & 16)
    has_extra = bool(flags & 32)
    gid = s.varint()
    if packed:
        v = s.u8()
        if v > 62:
            raise CorpusDecodeError(f"{where} 坐标打包值越界：{v}")
        x, y = v % 9, v // 9
    else:
        x, y = s.varint(), s.varint()
    it = {"gid": gid, "x": x, "y": y, "f": f}
    if has_g:
        it["g"] = [s.varint() for _ in range(s.varint())]
    if has_pd:
        it["pd"] = s.blob().decode("utf-8")
    if has_extra:
        it.update(_json_obj(s.blob(), f"{where} 物品"))
    return it


def _dec_rounds(s: _Src, where: str) -> list:
    n = s.varint()
    out: list[dict] = []
    prev: list[dict] | None = None
    for ri in range(n):
        flags = s.u8()
        if flags & 0xFE:
            raise CorpusDecodeError(f"{where} 轮标志保留位非零：{flags:#x}")
        health, stamina = s.varint(), s.varint()
        n_items = s.varint()
        items: list[dict] = []
        for ii in range(n_items):
            tag = s.varint()
            if tag == 0:
                items.append(_dec_item(s, f"{where} 第{ri + 1}轮 第{ii + 1}件"))
            else:
                if prev is None or tag - 1 >= len(prev):
                    raise CorpusDecodeError(
                        f"{where} 第{ri + 1}轮 第{ii + 1}件轮间引用越界（tag={tag}）")
                items.append(prev[tag - 1])
        rd = {"health": health, "stamina": stamina, "items": items}
        if flags & 1:
            rd.update(_json_obj(s.blob(), f"{where} 第{ri + 1}轮"))
        out.append(rd)
        prev = items
    return out


def _dec_value(s: _Src, kind: str, where: str):
    if kind == "f64":
        return s.f64()
    if kind == "int":
        return s.varint()
    if kind == "str":
        return s.blob().decode("utf-8")
    if kind == "intlist":
        return [s.varint() for _ in range(s.varint())]
    if kind == "bool":
        return bool(s.u8())
    if kind == "strlist":
        return [s.blob().decode("utf-8") for _ in range(s.varint())]
    if kind == "flistn":
        return [s.f64() for _ in range(s.varint())]
    if kind == "rounds":
        return _dec_rounds(s, where)
    if kind in ("f64n", "intn", "strn", "booln", "intlistn"):
        flag = s.u8()
        if flag == 0:
            return None
        if flag != 1:
            raise CorpusDecodeError(f"{where} 空值标志非法：{flag}")
        return _dec_value(s, kind[:-1], where)
    raise CorpusDecodeError(f"未知字段类型 {kind!r}")


def _dec_row(s: _Src) -> dict:
    row: dict = {}
    seen: set[int] = set()
    while True:
        fid = s.varint()
        if fid == 0:
            break
        if fid not in FIELD_NAME:
            raise CorpusDecodeError(f"未知字段编号 {fid}（语料版本不匹配）")
        name = FIELD_NAME[fid]
        if fid in seen:
            raise CorpusDecodeError(f"字段重复出现：{name}")
        seen.add(fid)
        row[name] = _dec_value(s, FIELD_KIND[name], name)
    n_extra = s.varint()
    if n_extra:
        row.update(_json_obj(s.read(n_extra), "run"))
    return row


def iter_shard_rows(path: str):
    """分片文件 → 逐条 run 字典（自动识别 gzip；多帧顺序拼接；流式）。"""
    with open(path, "rb") as raw:
        head = raw.read(2)
        raw.seek(0)
        stream = gzip.open(raw, "rb") if head == GZIP_MAGIC else raw
        src = _Src(io.BufferedReader(stream, buffer_size=1 << 20))
        frames = 0
        while True:
            magic = stream.read(len(MAGIC))
            if not magic:
                break
            if magic != MAGIC:
                raise CorpusDecodeError(
                    f"分片魔数不符（期望 {MAGIC!r}，得到 {magic!r}）")
            ver = src.u8()
            if ver != CODEC_VERSION:
                raise CorpusDecodeError(f"编码版本不符：{ver}（本解析器支持 {CODEC_VERSION}）")
            fbyte = src.read(1)
            if fbyte != b"B":
                raise CorpusDecodeError(
                    f"分片格式为 {fbyte!r}；本解析器处理二进制格式 'B'")
            n_rows = src.varint()
            for _ in range(n_rows):
                yield _dec_row(src)
            frames += 1
        if not frames:
            raise CorpusDecodeError("分片内没有数据帧（空文件？）")


def _shard_summary(path: str, rows_iter, limit: int | None):
    n_runs = n_rounds = 0
    last_items = []
    for row in rows_iter:
        n_runs += 1
        rounds = row.get("rounds") or []
        n_rounds += len(rounds)
        if rounds:
            last_items.append(len(rounds[-1].get("items") or []))
        if limit is not None and n_runs >= limit:
            break
    med = sorted(last_items)[len(last_items) // 2] if last_items else 0
    print(f"{os.path.basename(path)}: run={n_runs} 轮={n_rounds} 末轮件数中位={med}",
          file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="把 Backpack Battles 语料分片 .bin.gz 还原成 JSONL")
    p.add_argument("shard", nargs="?", help="单个分片文件（.bin.gz 或未压缩分片）")
    p.add_argument("--all", metavar="DIR", help="解析目录内全部分片（按文件名排序合并）")
    p.add_argument("-o", "--output", help="输出文件（缺省写标准输出）")
    p.add_argument("--limit", type=int, default=None, help="单个分片最多输出多少条 run")
    p.add_argument("--pretty", action="store_true", help="每行 JSON 带缩进（便于人读）")
    p.add_argument("--summary", action="store_true", help="只打印统计，不输出数据")
    args = p.parse_args(argv)

    if not args.shard and not args.all:
        p.error("需给出分片文件或 --all 目录")

    files: list[str] = []
    if args.all:
        for nm in sorted(os.listdir(args.all)):
            if nm.endswith(".bin.gz") or nm.endswith(".bin"):
                files.append(os.path.join(args.all, nm))
        if not files:
            p.error(f"目录内没有分片文件：{args.all}")
    else:
        files = [args.shard]

    out = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    try:
        for path in files:
            rows = iter_shard_rows(path)
            if args.summary:
                _shard_summary(path, iter_shard_rows(path), args.limit)
                continue
            n = 0
            for row in rows:
                text = json.dumps(row, ensure_ascii=False,
                                  indent=2 if args.pretty else None)
                out.write(text + "\n")
                n += 1
                if args.limit is not None and n >= args.limit:
                    break
    finally:
        if out is not sys.stdout:
            out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
