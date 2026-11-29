"""Supplement legacy fingerprints with a complete source/dependency manifest.

Captured at delivery; historical experiment fingerprints are never retagged.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PATTERNS=('oracle/**/*.gd','oracle/**/*.tscn','oracle/**/*.tres','oracle/**/*.csv','oracle/project.godot',
    'gd_core/**/*.gd','gd_core_items/**/*.gd','gd_core_py/**/*.py',
    'engine/**/*.py','simulator/**/*.py','assets/gd_core_runtime.json','assets/battle_items.json',
    'assets/characters.json','backpack_ai/board.py','backpack_ai/protocol.py')


def snapshot(root=ROOT):
    paths=sorted({p for pattern in PATTERNS for p in root.glob(pattern) if p.is_file()})
    files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    digest=hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {'schema':1,'digest':digest,'files':files,'patterns':list(PATTERNS),
        'scope':'delivery-time original sources/scenes/CSV and production code/data; supplements historical narrower fingerprints'}


def verify_current_sources(root=ROOT,path=None):
    path=Path(path) if path else root/'output/backpack_ai/round7/complete-source-manifest.json'
    if not path.exists():return None  # The initial run predates the supplement.
    expected=json.loads(path.read_text());current=snapshot(root)
    if expected['digest']!=current['digest']:
        changed=sorted(k for k in set(expected['files'])|set(current['files']) if expected['files'].get(k)!=current['files'].get(k))
        raise ValueError('source/dependency manifest changed; regenerate evidence in a new experiment: '+', '.join(changed[:12]))
    return current['digest']


def main():
    p=argparse.ArgumentParser();p.add_argument('--write',action='store_true');a=p.parse_args()
    target=ROOT/'output/backpack_ai/round7/complete-source-manifest.json'
    if a.write:
        if target.exists():raise ValueError('manifest already exists; preserve it and use a new experiment for source changes')
        target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(snapshot(),indent=2)+'\n')
    print(json.dumps({'passed':True,'digest':verify_current_sources()}))


if __name__=='__main__':main()
