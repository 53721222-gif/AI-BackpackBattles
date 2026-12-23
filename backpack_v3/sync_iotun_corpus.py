"""Download, SHA-256 verify, and inspect the public 1.1.10 corpus from https://bpb.iotun.com."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sqlite3
import urllib.request
from pathlib import Path

BASE_URL = "https://bpb.iotun.com/download"
DEFAULT_DEST = Path(__file__).resolve().parents[1] / "data" / "bpb_1_1_10"


def _fetch_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) bpb-corpus-sync/1.0",
            "Accept": "*/*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def sync_corpus(dest: Path, workers: int = 4) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / "MANIFEST.json"
    print(f"[sync] fetching {BASE_URL}/MANIFEST.json ...", flush=True)
    m_bytes = _fetch_bytes(f"{BASE_URL}/MANIFEST.json")
    manifest_path.write_bytes(m_bytes)
    manifest = json.loads(m_bytes)
    print(
        f"[sync] release={manifest.get('release_id')} generated_at={manifest.get('generated_at')} "
        f"versions={manifest.get('keep_versions')} rows={manifest.get('rows')} "
        f"rounds={manifest.get('rounds')} parts={len(manifest.get('parts', []))}",
        flush=True,
    )

    tasks = [
        (f"{BASE_URL}/decode_corpus.py", dest / "decode_corpus.py", manifest.get("decoder_sha256")),
        (f"{BASE_URL}/corpus-index.sqlite3", dest / "corpus-index.sqlite3", None),
    ]
    for p in manifest.get("parts", []):
        tasks.append((f"{BASE_URL}/parts/{p['name']}", dest / p["name"], p.get("sha256")))

    def worker(item):
        url, path, expected_sha = item
        if path.exists():
            cur_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if expected_sha and cur_sha == expected_sha:
                return (path.name, path.stat().st_size, "cached_ok")
            if expected_sha is None and path.stat().st_size > 0 and path.name == "corpus-index.sqlite3":
                # Re-download index if manifest updated, keep simple: always check/fetch below
                pass
        data = _fetch_bytes(url, timeout=90)
        got_sha = hashlib.sha256(data).hexdigest()
        if expected_sha and got_sha != expected_sha:
            raise RuntimeError(f"SHA256 mismatch for {path.name}: got {got_sha}, expected {expected_sha}")
        path.write_bytes(data)
        return (path.name, len(data), "downloaded_ok")

    total_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for name, nbytes, status in ex.map(worker, tasks):
            total_bytes += nbytes
            print(f"  {name:24s} {nbytes/1e6:6.2f} MB  [{status}]", flush=True)

    print(f"[sync] DONE. total={total_bytes/1e6:.2f} MB in {dest}", flush=True)
    return manifest


def inspect_index(dest: Path) -> None:
    db_path = dest / "corpus-index.sqlite3"
    if not db_path.exists():
        print("[inspect] no corpus-index.sqlite3")
        return
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    print(f"[inspect] sqlite tables: {tables}")
    for t in tables:
        cols = [r[1] for r in cur.execute(f"PRAGMA table_info({t})").fetchall()]
        cnt = cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"  table {t}: {cnt} rows, cols={cols}")
        sample = cur.execute(f"SELECT * FROM {t} LIMIT 2").fetchall()
        for s in sample:
            print(f"    sample: {s}")
    con.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    sync_corpus(args.dest, workers=args.workers)
    inspect_index(args.dest)


if __name__ == "__main__":
    main()
