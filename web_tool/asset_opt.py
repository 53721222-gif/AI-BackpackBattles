"""Offline/startup image optimizer and thumbnail atlas builder for web_tool."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import struct
import subprocess
import time
from typing import Dict, Iterable, List, Tuple
import zlib

import numpy as np


def _decode_png_rgba(path: Path) -> np.ndarray:
    """Decode an 8-bit PNG (grayscale/RGB/RGBA/palette) into an HxWx4 uint8 RGBA array."""
    data = path.read_bytes()
    pos = 8
    idat = bytearray()
    w = h = depth = ctype = interlace = 0
    palette = None
    trns = None
    while pos < len(data):
        ln, chunk_type = struct.unpack(">I4s", data[pos : pos + 8])
        chunk = data[pos + 8 : pos + 8 + ln]
        if chunk_type == b"IHDR":
            w, h, depth, ctype, _comp, _filt, interlace = struct.unpack(">IIBBBBB", chunk)
        elif chunk_type == b"PLTE":
            palette = np.frombuffer(chunk, dtype=np.uint8).reshape(-1, 3)
        elif chunk_type == b"tRNS":
            trns = chunk
        elif chunk_type == b"IDAT":
            idat.extend(chunk)
        elif chunk_type == b"IEND":
            break
        pos += 12 + ln

    if depth != 8 or interlace != 0:
        raise ValueError(f"Unsupported PNG format in {path}: depth={depth} interlace={interlace}")

    bpp_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    bpp = bpp_map[ctype]
    raw = zlib.decompress(bytes(idat))
    stride = w * bpp
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, stride + 1)
    ftypes = arr[:, 0]
    raw_rows = arr[:, 1:].reshape(h, w, bpp)

    out = np.empty((h, w, bpp), dtype=np.uint8)
    prev = np.zeros((w, bpp), dtype=np.int16)
    for y in range(h):
        ft = int(ftypes[y])
        row = raw_rows[y].astype(np.int16)
        if ft == 0:
            recon = row
        elif ft == 1:
            recon = np.empty_like(row)
            cur = np.zeros(bpp, dtype=np.int16)
            for x in range(w):
                cur = (cur + row[x]) & 0xFF
                recon[x] = cur
        elif ft == 2:
            recon = (row + prev) & 0xFF
        elif ft == 3:
            recon = np.empty_like(row)
            left = np.zeros(bpp, dtype=np.int16)
            for x in range(w):
                left = (row[x] + ((left + prev[x]) >> 1)) & 0xFF
                recon[x] = left
        elif ft == 4:
            recon = np.empty_like(row)
            a = np.zeros(bpp, dtype=np.int16)
            c = np.zeros(bpp, dtype=np.int16)
            for x in range(w):
                b = prev[x]
                p = a + b - c
                pa = np.abs(p - a)
                pb = np.abs(p - b)
                pc = np.abs(p - c)
                pr = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))
                val = (row[x] + pr) & 0xFF
                recon[x] = val
                a = val
                c = b
        else:
            raise ValueError(f"Unsupported PNG filter {ft} in {path}")
        out[y] = recon.astype(np.uint8)
        prev = recon

    if ctype == 6:
        return out
    if ctype == 2:
        alpha = np.full((h, w, 1), 255, dtype=np.uint8)
        return np.concatenate([out, alpha], axis=-1)
    if ctype == 3 and palette is not None:
        idx = out[:, :, 0]
        rgb = palette[idx]
        alpha_lut = np.full(len(palette), 255, dtype=np.uint8)
        if trns:
            t_arr = np.frombuffer(trns, dtype=np.uint8)
            alpha_lut[: len(t_arr)] = t_arr
        return np.concatenate([rgb, alpha_lut[idx][..., None]], axis=-1)
    raise ValueError(f"Unsupported PNG color type {ctype} in {path}")


def _encode_png_rgba(rgba: np.ndarray, level: int = 9) -> bytes:
    h, w, _ = rgba.shape
    raw_rows = np.concatenate([np.zeros((h, 1), dtype=np.uint8), rgba.reshape(h, w * 4)], axis=1)
    comp = zlib.compress(raw_rows.tobytes(), level=level)

    def chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", comp) + chunk(b"IEND", b"")


def _resize_contain(rgba: np.ndarray, cell: int = 40) -> np.ndarray:
    """Premultiplied-alpha bilinear resize preserving aspect ratio inside cell x cell."""
    h, w, _ = rgba.shape
    scale = min((cell - 2) / w, (cell - 2) / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))

    ys = (np.arange(nh) + 0.5) * (h / nh) - 0.5
    xs = (np.arange(nw) + 0.5) * (w / nw) - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]

    f = rgba.astype(np.float32)
    a = f[..., 3:4] / 255.0
    pm = np.concatenate([f[..., :3] * a, f[..., 3:4]], axis=-1)
    tl = pm[np.ix_(y0, x0)]
    tr = pm[np.ix_(y0, x1)]
    bl = pm[np.ix_(y1, x0)]
    br = pm[np.ix_(y1, x1)]
    interp = tl * (1 - wy) * (1 - wx) + tr * (1 - wy) * wx + bl * wy * (1 - wx) + br * wy * wx

    alpha = np.clip(interp[..., 3:4], 0.0, 255.0)
    rgb = np.zeros_like(interp[..., :3])
    alpha_mask = np.broadcast_to(alpha > 1.0, rgb.shape)
    alpha_div = np.broadcast_to(alpha / 255.0, rgb.shape)
    np.divide(interp[..., :3], alpha_div, out=rgb, where=alpha_mask)
    np.clip(rgb, 0.0, 255.0, out=rgb)

    thumb = np.concatenate([rgb, alpha], axis=-1).round().astype(np.uint8)
    canvas = np.zeros((cell, cell, 4), dtype=np.uint8)
    oy = (cell - nh) // 2
    ox = (cell - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = thumb
    return canvas


def _convert_avif(src: Path, dst: Path, quality: int = 55) -> bool:
    try:
        res = subprocess.run(
            ["sips", "-s", "format", "avif", "-s", "formatOptions", str(quality), str(src), "--out", str(dst)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return res.returncode == 0 and dst.is_file() and dst.stat().st_size > 0
    except OSError:
        return False


def ensure_asset_cache(
    cache_dir: Path,
    sprite_items: Iterable[Tuple[str, Path]],
    tile_items: Dict[str, Path],
    *,
    cell: int = 28,
    cols: int = 24,
) -> dict:
    """Build or reuse AVIF sprites/tiles and single thumbnail atlas for fast web loading."""
    sprites_list = sorted(sprite_items, key=lambda kv: kv[0])
    sprites_avif_dir = cache_dir / "sprites_avif"
    tiles_avif_dir = cache_dir / "tiles_avif"
    atlas_png = cache_dir / "thumbs_atlas.png"
    atlas_avif = cache_dir / "thumbs_atlas.avif"
    index_json = cache_dir / "atlas_index.json"

    sprites_avif_dir.mkdir(parents=True, exist_ok=True)
    tiles_avif_dir.mkdir(parents=True, exist_ok=True)

    # Check if manifest and atlas already match
    cached_index: Dict[str, int] = {}
    need_atlas = not (atlas_png.is_file() and atlas_avif.is_file() and index_json.is_file())
    if not need_atlas:
        try:
            meta = json.loads(index_json.read_text(encoding="utf-8"))
            cached_index = {str(k): int(v) for k, v in (meta.get("items") or {}).items()}
            if (
                meta.get("cell") != cell
                or meta.get("cols") != cols
                or any(k not in cached_index for k, _ in sprites_list)
            ):
                need_atlas = True
        except Exception:
            need_atlas = True

    t0 = time.monotonic()

    # 1. Convert missing individual sprites + tiles to compact AVIF in parallel
    conv_jobs: List[Tuple[Path, Path, int]] = []
    for _item_id, src in sprites_list:
        dst = sprites_avif_dir / f"{src.stem}.avif"
        if not dst.is_file() and src.is_file():
            conv_jobs.append((src, dst, 55))
    for name, src in tile_items.items():
        dst = tiles_avif_dir / f"{Path(name).stem}.avif"
        if not dst.is_file() and src.is_file():
            conv_jobs.append((src, dst, 65))

    if conv_jobs:
        print(f"[web_tool] Optimizing {len(conv_jobs)} sprites/tiles to AVIF cache...")
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda job: _convert_avif(*job), conv_jobs))

    # 2. Build thumbnail atlas if needed
    rows = max(1, math.ceil(len(sprites_list) / cols))
    if need_atlas and sprites_list:
        print(f"[web_tool] Building {cols}x{rows} ({cell}px) thumbnail atlas for {len(sprites_list)} items...")
        atlas = np.zeros((rows * cell, cols * cell, 4), dtype=np.uint8)

        def render_thumb(idx_item: Tuple[int, Tuple[str, Path]]) -> Tuple[int, str, np.ndarray]:
            idx, (item_id, src) = idx_item
            rgba = _decode_png_rgba(src)
            return idx, item_id, _resize_contain(rgba, cell)

        new_index: Dict[str, int] = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            for idx, item_id, tile in pool.map(render_thumb, enumerate(sprites_list)):
                r, c = divmod(idx, cols)
                atlas[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = tile
                new_index[item_id] = idx

        atlas_png.write_bytes(_encode_png_rgba(atlas, level=9))
        _convert_avif(atlas_png, atlas_avif, quality=38)
        manifest = {"cell": cell, "cols": cols, "rows": rows, "items": new_index}
        index_json.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        cached_index = new_index
        print(
            f"[web_tool] Asset cache ready in {time.monotonic() - t0:.2f}s | "
            f"atlas PNG={atlas_png.stat().st_size / 1024:.1f}KB, "
            f"AVIF={(atlas_avif.stat().st_size / 1024) if atlas_avif.is_file() else 0:.1f}KB"
        )
    else:
        rows = max(1, math.ceil(len(cached_index) / cols))

    return {
        "cols": cols,
        "rows": rows,
        "cell": cell,
        "url": "/static/thumbs_atlas.avif" if atlas_avif.is_file() else "/static/thumbs_atlas.png",
        "png_url": "/static/thumbs_atlas.png",
        "index": cached_index,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sprites_dir = root / "assets" / "sprites"
    idb = json.loads((root / "assets" / "item_db.json").read_text(encoding="utf-8"))
    sprite_pairs = [(k, sprites_dir / ent["sprite"]) for k, ent in idb.items() if (sprites_dir / ent["sprite"]).is_file()]
    tiles = {
        "PotentialSpace.png": root / "oracle" / "Items" / "Tiles" / "PotentialSpace.png",
        "Slot.png": root / "oracle" / "Items" / "Tiles" / "Slot.png",
        "FilledSlot.png": root / "oracle" / "Items" / "Tiles" / "FilledSlot.png",
        "AffectedTile.png": root / "oracle" / "Items" / "Tiles" / "AffectedTile.png",
        "AffectedTile_secondary.png": root / "oracle" / "Items" / "Tiles" / "AffectedTile_secondary.png",
        "AffectedTile_tertiary.png": root / "oracle" / "Items" / "Tiles" / "AffectedTile_tertiary.png",
        "AffectedTile_lightning.png": root / "oracle" / "Items" / "Tiles" / "AffectedTile_lightning.png",
        "GoldStar.png": root / "oracle" / "Interface" / "GoldStar.png",
        "SilverStar.png": root / "oracle" / "Interface" / "SilverStar.png",
        "BronzeStar.png": root / "oracle" / "Interface" / "BronzeStar.png",
        "Icon_Lightning.png": root / "oracle" / "Assets" / "Icon_Lightning.png",
    }
    res = ensure_asset_cache(Path(__file__).resolve().parent / "cache", sprite_pairs, tiles)
    print(f"Done: {len(res['index'])} atlas entries, {res['cols']}x{res['rows']} ({res['cell']}px)")
