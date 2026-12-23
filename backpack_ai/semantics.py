"""Snapshot stats describe pre-combat base stats, not item combat bonuses.

Character.recalculateMaxStamina adds one per Stamina Sack; all bags are
mandatory. Item.giveMaxHealth calls changeMaxHealthTemporary in combat, whereas
historical permanent gains are already in health_override and must survive
storage changes. Never subtract combat temporary bonuses from a base snapshot.
"""
from __future__ import annotations
import re
from pathlib import Path
from .board import is_bag
from .provenance import ROOT


def mandatory_ids(item_db):
    required = {name for name in item_db if is_bag(item_db, name)}
    # Conservatively retain any item whose inventory hooks change base stats.
    # Combat temporary max-health/stamina effects are intentionally excluded.
    for name, data in item_db.items():
        script = Path(str(data.get('script', ''))).name
        for p in (ROOT / 'oracle' / 'Items').rglob(script) if script else []:
            source = p.read_text(encoding="utf-8")
            for part in re.split(r'(?m)^func ', source)[1:]:
                method = part.split('(', 1)[0]
                if method in ('addToInventory', 'onAddToInventory', 'onRemoveFromInventory'):
                    if re.search(r'changeBaseMaxStamina|\.giveMaxHealth|\.giveMaxStamina|\.reduceMax', part):
                        required.add(name)
    return required


def check_snapshot(layout, source, item_db, required=()):
    from .provenance import inventory
    if inventory(layout['items'] + layout.get('storage', [])) != inventory(source['items']):
        raise ValueError('inventory/instance bindings changed')
    for e in layout.get('storage', []):
        if is_bag(item_db, e['id']) or e['id'] in required:
            raise ValueError('snapshot-dependent item cannot be stored: ' + e['id'])
    for field in ('health_override', 'snapshot_stamina', 'base_max_stamina', 'class_modifiers'):
        if field in source and layout.get(field) != source[field]:
            raise ValueError('snapshot context changed: ' + field)
