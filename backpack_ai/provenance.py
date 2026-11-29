"""Stable experiment identities and lossless inventory checks."""
from __future__ import annotations
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSITION_FIELDS = {'at', 'r', 'rotation', 'row', 'col', '_input_index', '_instance'}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def unpositioned(entry):
    return {k: v for k, v in entry.items() if k not in POSITION_FIELDS}


def inventory(entries):
    return collections.Counter(json.dumps(unpositioned(e), sort_keys=True,
                                         separators=(',', ':')) for e in entries)


def layout_key(layout):
    # Instance order matters to combat assembly/RNG. Do not fold rotations or
    # reorder entries just to deduplicate geometry.
    return digest({'items': layout['items'], 'storage': layout.get('storage', [])})


def fingerprints():
    groups = {
        'items': ['assets/gd_core_runtime.json', 'assets/battle_items.json'],
        'rules': ['gd_core/*.gd', 'gd_core_items/**/*.gd', 'gd_core_py/**/*.py',
                  'simulator/gd_core_engine.py', 'backpack_ai/board.py'],
        'search': ['backpack_ai/lns.py', 'backpack_ai/budget.py',
                   'backpack_ai/semantics.py', 'backpack_ai/static_rules.py',
                   'backpack_ai/round10_search.py', 'backpack_ai/round11.py'],
        'pipeline': ['backpack_ai/stage4.py','backpack_ai/inference.py','backpack_ai/experiment.py',
                     'backpack_ai/repair_policy.py','backpack_ai/value.py','backpack_ai/combat_training.py',
                     'backpack_ai/round5.py','backpack_ai/round5_data.py','backpack_ai/joint_policy.py',
                     'backpack_ai/round5_opponents.py','backpack_ai/prefix_teacher.py',
                     'backpack_ai/legacy_value_r5.py','backpack_ai/legacy_value_r6.py','backpack_ai/legacy_static_rules_r5.py',
                     'backpack_ai/legacy_static_rules_r6.py','backpack_ai/action_policy.py',
                     'backpack_ai/round10_training.py'],
    }
    groups['rules'].append('backpack_ai/protocol.py')
    groups['oracle']=['oracle/Items/**/*.gd','oracle/Core/*.gd','oracle/Sheets/ItemBook.gd']
    result = {}
    for key, patterns in groups.items():
        h = hashlib.sha256()
        paths = sorted({p for pattern in patterns for p in ROOT.glob(pattern)})
        for p in paths:
            h.update(str(p.relative_to(ROOT)).encode()); h.update(p.read_bytes())
        result[key] = h.hexdigest()
    return result


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)
