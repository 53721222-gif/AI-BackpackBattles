# -*- coding: utf-8 -*-
"""Backpack Battles 对局语料解析器（发布面版）：.bin.gz 件 → JSONL。

件是「自定义二进制帧容器 + gzip」，不是文本，直接用文本工具打不开。本脚本只依赖
标准库（Python 3.8+），把件还原成逐行 JSON：一行 = 一局（对局元数据 + 逐轮战斗前
棋盘快照；物品含 gid/x/y/f 与可选宝石 g、宝石朝向 pd）。字段面见同目录上级
`samples/schema.json`。

用法（Python 3.8+，只用标准库）：

    python decode_corpus.py part-000001.bin.gz                 # JSONL → 标准输出
    python decode_corpus.py part-000001.bin.gz -o runs.jsonl   # 写入文件
    python decode_corpus.py part-000001.bin.gz --limit 2 --pretty
    python decode_corpus.py part-000001.bin.gz --summary       # 只打统计
    python decode_corpus.py --all corpus/parts -o corpus.jsonl # 目录内全部件合并

输出编码固定 UTF-8。件内为多帧容器（发布面增量追加），本脚本按帧序流式读取，
内存与单帧同量级，不随文件体积增长。
"""

from __future__ import annotations

import argparse
import io
import json
import os
import struct
import sys
import zlib

MAGIC = b"BPBCRP01"
CODEC_VERSION = 1
GZIP_MAGIC = b"\x1f\x8b"

# 字段表：顺序 = field_id - 1（与发布面 samples/schema.json 同一份口径）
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
NULLABLE_KINDS = frozenset({"f64n", "intn", "strn", "booln", "intlistn"})


class CorpusDecodeError(ValueError):
    """件格式或内容错误（版本不符、容器截断、字段非法）。"""


class _Reader:
    """顺序读取源（BufferedReader 之上；逐字节/定长/varint/带长度块）。"""

    __slots__ = ("f",)

    def __init__(self, f) -> None:
        self.f = f

    def read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise CorpusDecodeError("容器截断：需 %dB，仅得 %dB" % (n, len(b)))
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
        raise CorpusDecodeError("%s 附加字段 JSON 损坏：%s" % (where, exc)) from exc
    if not isinstance(obj, dict):
        raise CorpusDecodeError("%s 附加字段非对象" % where)
    return obj


def _dec_item(s: _Reader, where: str) -> dict:
    flags = s.u8()
    if flags & 0xC0:
        raise CorpusDecodeError("%s 物品标志保留位非零：%#x" % (where, flags))
    f = flags & 3
    has_g = bool(flags & 4)
    has_pd = bool(flags & 8)
    packed = bool(flags & 16)
    has_extra = bool(flags & 32)
    gid = s.varint()
    if packed:
        v = s.u8()
        if v > 62:
            raise CorpusDecodeError("%s 坐标打包值越界：%d" % (where, v))
        x, y = v % 9, v // 9
    else:
        x, y = s.varint(), s.varint()
    it = {"gid": gid, "x": x, "y": y, "f": f}
    if has_g:
        it["g"] = [s.varint() for _ in range(s.varint())]
    if has_pd:
        it["pd"] = s.blob().decode("utf-8")
    if has_extra:
        it.update(_json_obj(s.blob(), "%s 物品" % where))
    return it


def _dec_rounds(s: _Reader, where: str) -> list:
    n = s.varint()
    out: list = []
    prev: list | None = None
    for ri in range(n):
        flags = s.u8()
        if flags & 0xFE:
            raise CorpusDecodeError("%s 轮标志保留位非零：%#x" % (where, flags))
        health, stamina = s.varint(), s.varint()
        n_items = s.varint()
        items: list = []
        for ii in range(n_items):
            tag = s.varint()
            if tag == 0:
                items.append(_dec_item(s, "%s 第%d轮 第%d件" % (where, ri + 1, ii + 1)))
            else:
                if prev is None or tag - 1 >= len(prev):
                    raise CorpusDecodeError(
                        "%s 第%d轮 第%d件轮间引用越界（tag=%d）" % (where, ri + 1, ii + 1, tag)
                    )
                items.append(prev[tag - 1])
        rd = {"health": health, "stamina": stamina, "items": items}
        if flags & 1:
            rd.update(_json_obj(s.blob(), "%s 第%d轮" % (where, ri + 1)))
        out.append(rd)
        prev = items
    return out


def _dec_value(s: _Reader, kind: str, where: str):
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
    if kind in NULLABLE_KINDS:
        flag = s.u8()
        if flag == 0:
            return None
        if flag != 1:
            raise CorpusDecodeError("%s 空值标志非法：%d" % (where, flag))
        return _dec_value(s, kind[:-1], where)
    raise CorpusDecodeError("未知字段类型 %r" % kind)


def _dec_row(s: _Reader) -> dict:
    row: dict = {}
    seen: set = set()
    while True:
        fid = s.varint()
        if fid == 0:
            break
        if fid not in FIELD_NAME:
            raise CorpusDecodeError("未知字段编号 %d（件版本不匹配）" % fid)
        name = FIELD_NAME[fid]
        if fid in seen:
            raise CorpusDecodeError("字段重复出现：%s" % name)
        seen.add(fid)
        row[name] = _dec_value(s, FIELD_KIND[name], name)
    n_extra = s.varint()
    if n_extra:
        row.update(_json_obj(s.read(n_extra), "run"))
    return row


def open_part(path: str) -> bytes:
    """件文件 → 压缩字节（整读；解压与解析按 gzip member 与帧流式进行）。"""
    with open(path, "rb") as raw:
        return raw.read()


def _iter_members(raw: bytes):
    """压缩字节 → 逐个 gzip member 载荷（非 gzip 件按单载荷产出）。"""
    if raw[:2] != GZIP_MAGIC:
        yield raw
        return
    pos = 0
    while pos < len(raw):
        d = zlib.decompressobj(31)  # wbits=31 → gzip 容器
        payload = d.decompress(raw[pos:])
        if not d.eof:
            raise CorpusDecodeError("gzip member 未正常结束（件截断？）")
        nxt = len(raw) - len(d.unused_data)
        if nxt <= pos:
            raise CorpusDecodeError("gzip member 解析未前进（内部错误）")
        pos = nxt
        yield payload


def iter_part_rows(stream) -> object:
    """二进制读取流（单个 member 载荷）→ 逐条 run 字典（多帧顺序拼接；帧内流式）。"""
    s = _Reader(stream)
    frames = 0
    while True:
        magic = stream.read(len(MAGIC))
        if not magic:
            break
        if magic != MAGIC:
            raise CorpusDecodeError("件魔数不符（期望 %r，得到 %r）" % (MAGIC, magic))
        ver = s.u8()
        if ver != CODEC_VERSION:
            raise CorpusDecodeError("编码版本不符：%d（本解析器支持 %d）" % (ver, CODEC_VERSION))
        fbyte = s.read(1)
        if fbyte != b"B":
            raise CorpusDecodeError("件内帧格式为 %r；本解析器处理二进制格式 'B'" % fbyte)
        n_rows = s.varint()
        for _ in range(n_rows):
            yield _dec_row(s)
        frames += 1
    if not frames:
        raise CorpusDecodeError("件内没有数据帧（空文件？）")


def iter_part_blob_rows(raw: bytes):
    """件文件字节 → 逐条 run 字典（多 gzip member × 多帧；帧内流式）。"""
    frames = 0
    for payload in _iter_members(raw):
        for row in iter_part_rows(io.BufferedReader(io.BytesIO(payload), buffer_size=1 << 20)):
            yield row
        frames += 1
    if not frames:
        raise CorpusDecodeError("件内没有 gzip member（空文件？）")


def _read_rows(path: str, limit: int | None = None):
    for i, row in enumerate(iter_part_blob_rows(open_part(path))):
        if limit is not None and i >= limit:
            return
        yield row


def _summary(path: str, limit: int | None = None) -> dict:
    n_runs = n_rounds = 0
    last_items: list = []
    for row in _read_rows(path, limit):
        n_runs += 1
        rounds = row.get("rounds") or []
        n_rounds += len(rounds)
        if rounds:
            last_items.append(len(rounds[-1].get("items") or []))
    med = sorted(last_items)[len(last_items) // 2] if last_items else 0
    return {
        "part": os.path.basename(path),
        "runs": n_runs,
        "rounds": n_rounds,
        "last_round_items_median": med,
    }


def _part_files(directory: str) -> list:
    names = sorted(n for n in os.listdir(directory) if n.endswith((".bin.gz", ".bin")))
    if not names:
        raise SystemExit("目录内没有件文件：%s" % directory)
    return [os.path.join(directory, n) for n in names]


def main(argv: list | None = None) -> int:
    p = argparse.ArgumentParser(description="把 Backpack Battles 语料件 .bin.gz 还原成 JSONL")
    p.add_argument("part", nargs="?", help="单个件文件（.bin.gz 或未压缩件）")
    p.add_argument("--all", metavar="DIR", help="解析目录内全部件（按文件名排序合并）")
    p.add_argument("-o", "--output", help="输出文件（缺省写标准输出）")
    p.add_argument("--limit", type=int, default=None, help="每件最多输出多少条 run")
    p.add_argument("--pretty", action="store_true", help="每行 JSON 带缩进（便于人读）")
    p.add_argument("--summary", action="store_true", help="只打印统计，不输出数据")
    args = p.parse_args(argv)

    if not args.part and not args.all:
        p.error("需给出件文件或 --all 目录")

    files = _part_files(args.all) if args.all else [args.part]
    if args.summary:
        for path in files:
            print(json.dumps(_summary(path, args.limit), ensure_ascii=False), file=sys.stderr)
        return 0

    out = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    try:
        for path in files:
            for row in _read_rows(path, args.limit):
                text = json.dumps(row, ensure_ascii=False, indent=2 if args.pretty else None)
                out.write(text + "\n")
    finally:
        if out is not sys.stdout:
            out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
