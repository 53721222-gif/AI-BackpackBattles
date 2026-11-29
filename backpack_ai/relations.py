"""Translation-invariant directed layout graph, using exact engine star geometry.

Orientations are retained. Whole-board rotation is never treated as equivalent.
Edges expose potential relations; item embeddings learn which type combinations
benefit. Combat labels, rather than raw star counts, supervise the value model.
"""
from __future__ import annotations
import numpy as np
from .board import occupied, is_bag
from .snapshots import CLASS_NAMES

NODE_DIM = 35
EDGE_DIM = 14


def features(layout, item_db, runtime, item_to_idx):
    active = layout['items']
    entries = list(active) + list(layout.get('storage') or [])
    active_count = len(active)
    n = len(entries)
    ids = np.array([item_to_idx[e['id']] for e in entries], dtype=np.int64)
    gems = np.zeros((n, 8), dtype=np.int64)
    nodes = np.zeros((n, NODE_DIM), dtype=np.float32)
    edges = np.zeros((n, n, EDGE_DIM), dtype=np.float32)
    cells, stars, bags = [], [], []
    for i, e in enumerate(entries):
        active_item = i < active_count
        r, c = e.get('at', [0, 0]); rot = int(e.get('r', 0)) % 360
        cells.append(occupied(item_db, e['id'], r, c, rot) if active_item else frozenset())
        geo = runtime['items'][e['id']]['rot'][str(rot)]
        stars.append([{(r + y, c + x) for x, y in geo['affected'].get(str(color), [])}
                      for color in range(4)] if active_item else [set() for _ in range(4)])
        bags.append(is_bag(item_db, e['id']))
        bound = e.get('gems') or []
        if len(bound) > 8:
            raise ValueError('more than eight sockets unsupported')
        for j, g in enumerate(bound):
            if g is not None:
                name = g['id'] if isinstance(g, dict) else g
                gems[i, j] = item_to_idx[name]
        nodes[i, rot // 90] = float(active_item)
        nodes[i, 4:8] = [float(bags[-1]), len(cells[-1]) / 10, len(bound) / 8,
                         sum(g is not None for g in bound) / 8]
        link = item_db[e['id']].get('linkage', {})
        nodes[i, 8:10] = [float(link.get('global', False)), float(link.get('related_columns', False))]
        nodes[i, 10:20] = 0
        nodes[i, 20:24] = 0
        for effect in e.get('effects') or []:
            nodes[i, 10 + int(effect['stackType']) - 101] += 0.25
            nodes[i, 20 + int(effect['triggerType'])] += 0.25
        nodes[i, 24] = float(e.get('crafted', False))
        nodes[i, 25] = float(item_db[e['id']].get('can_activate', False))
        nodes[i, 34] = float(i < active_count)
    support = set().union(*(cells[i] for i in range(active_count) if bags[i]))
    filled = set().union(*(cells[i] for i in range(active_count) if not bags[i]))
    for i, e in enumerate(entries):
        for color in range(4):
            nodes[i, 26 + color] = len(stars[i][color] & (support - filled)) / 10
            nodes[i, 30 + color] = len(stars[i][color] & support) / 10
        r, c = e.get('at', [0, 0])
        if i >= active_count:
            r, c = 0, 0
        for j, target in enumerate(entries):
            if i == j or i >= active_count or j >= active_count:
                continue
            rr, cc = target['at']
            overlap = len(cells[i] & cells[j])
            edges[i, j] = [
                (rr-r)/6, (cc-c)/8,
                float(any(a == b for a, _ in cells[i] for b, _ in cells[j])),
                float(any(a == b for _, a in cells[i] for _, b in cells[j])),
                *[len(star & cells[j]) / max(1, len(cells[j])) for star in stars[i]],
                float(bags[i] and overlap > 0),
                overlap / len(cells[j]) if bags[i] else 0,
                float(bags[i] and cells[j] <= cells[i]),
                float(bags[j] and cells[i] <= cells[j]),
                float(item_db[e['id']].get('linkage', {}).get('global', False)),
                float(any(abs(a-b)+abs(c-d)==1 for a,c in cells[i] for b,d in cells[j]))]
    context = np.zeros(10, dtype=np.float32)
    context[CLASS_NAMES.index(layout['character'])] = 1
    context[7:] = [layout['round']/20, float(layout.get('health_override') or 25)/400,
                   float(layout.get('snapshot_stamina', 5))/10]
    return ids, gems, nodes, edges, context


def heuristic(layout, item_db, runtime, item_to_idx):
    _, _, nodes, edge, _ = features(layout, item_db, runtime, item_to_idx)
    return float(edge[:, :, 4:8].sum() + 0.5*edge[:, :, 9].sum() + nodes[:, 26:30].sum())
