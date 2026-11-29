"""Cheap layout-dependent fitness features and a learned linear archive ranker.

`lns.Geometry.score` is a hand-tuned heuristic.  The search keeps/prunes its
archive with it, so every weighting mistake becomes a candidate-generation
error.  This module extracts the same geometric quantities the heuristic already
walks (star hits per colour, bag-effect links, empty-star realisations, deck
chain, fill) and lets a fitted linear model re-weight them against paired combat
evidence collected from the search's own candidate pool.

The model is deliberately linear: scoring one candidate is a dot product, so it
can be called hundreds of times inside a 30s search without changing the budget
profile that produced the training pool.
"""
from __future__ import annotations
import json
from pathlib import Path

from .board import is_bag
from .lns import COMBAT_BAGS, SPEED_BAGS

FEATURES = (
    'score',       # geometry total per non-bag item
    'importance',  # mean importance per non-bag item
    'fill',        # placed area / bag-supported area
    'star0',       # valid colour-0 star hits per non-bag item
    'star1',
    'star2',
    'star3',
    'starw',       # weighted star relation score per non-bag item
    'hitfrac',     # fraction of emitted star colours that hit a legal target
    'bag_speed',   # valid links into speed bags per bag
    'bag_combat',
    'bag_other',
    'bagw',        # weighted bag relation score per bag
    'empty',       # realised empty-bag-cell bonus per non-bag item
    'deck',        # Deck-of-Cards chain length / 10
    'linked',      # fraction of non-bag items with at least one valid star hit
)


def extract(layout, geo):
    """Return a float list in FEATURES order.

    Pure function of the layout and the item database.  One `geo` instance may be
    shared across an entire state: positions are cached by (item, rotation) and
    predicates by (source, target, colour, bag).
    """
    es = layout['items']; ps = [geo.position(e) for e in es]
    bags = [is_bag(geo.db, e['id']) for e in es]
    n = len(es); nbags = sum(bags); nnon = max(1, n - nbags)
    filled = support = 0
    for e, p, b in zip(es, ps, bags):
        if b: support |= p.mask
        else: filled |= p.mask
    empty = support & ~filled
    star = [0, 0, 0, 0]; star_weight = 0.; emitted = hit = 0
    linked = [False] * n
    bag_speed = bag_combat = bag_other = 0; bag_weight = 0.
    deck_len = 0
    for i, (e, p) in enumerate(zip(es, ps)):
        eid = e['id']; types = geo.db[eid].get('types', [])
        if bags[i]:
            for j, (o, q) in enumerate(zip(es, ps)):
                if i == j or bags[j] or not (p.mask & q.mask): continue
                if not geo.valid_target(eid, o['id'], 0, True, o): continue
                imp = geo.importance(o)
                bag_weight += (.25 if 'card' in types else .75 if eid in SPEED_BAGS else .45) * imp
                if eid in SPEED_BAGS: bag_speed += 1
                elif eid in COMBAT_BAGS: bag_combat += 1
                else: bag_other += 1
            continue
        e_is_card = 'card' in types
        for color in range(4):
            if not p.stars[color]: continue
            emitted += 1; color_hit = False
            for j, (o, q) in enumerate(zip(es, ps)):
                if i == j or bags[j] or not (p.stars[color] & q.mask): continue
                if (e_is_card or eid == 'Deck of Cards') and 'card' in geo.db[o['id']].get('types', []): continue
                if not geo.valid_target(eid, o['id'], color, False, o): continue
                color_hit = True; linked[j] = True
                star[color] += 1
                star_weight += (1 + .18 * geo.importance(e) + .18 * geo.importance(o)) * min(2.2, 1 / max(.5, geo.db[o['id']].get('cd', 0) or 0))
            if color_hit: hit += 1; linked[i] = True
        if eid == 'Deck of Cards':
            cur = i; visited = {i}
            while True:
                s0 = ps[cur].stars[0]
                nxt = next((j for j, (oe, oq) in enumerate(zip(es, ps))
                            if j not in visited and 'card' in geo.db[oe['id']].get('types', [])
                            and (s0 & oq.mask)), None)
                if nxt is None: break
                visited.add(nxt); cur = nxt
            deck_len = len(visited)
    empty_bonus = 0.
    for e, p, b in zip(es, ps, bags):
        if b or not geo.wants_empty(e['id'], 0): continue
        w = .35 * geo.importance(e) if 'weapon' in geo.db[e['id']].get('types', []) else .3
        empty_bonus += w * (p.stars[0] & empty).bit_count()
    score = 2 * sum(geo.importance(e) for e, b in zip(es, bags) if not b)
    score += star_weight + bag_weight + empty_bonus
    if deck_len: score += 3.5 + .35 * deck_len
    return [
        score / nnon,
        sum(geo.importance(e) for e, b in zip(es, bags) if not b) / nnon,
        filled.bit_count() / max(1, support.bit_count()),
        star[0] / nnon, star[1] / nnon, star[2] / nnon, star[3] / nnon,
        star_weight / nnon,
        hit / max(1, emitted),
        bag_speed / max(1, nbags), bag_combat / max(1, nbags), bag_other / max(1, nbags),
        bag_weight / max(1, nbags),
        empty_bonus / nnon,
        deck_len / 10.,
        sum(linked) / nnon,
    ]


class LinearFitness:
    """Dot product of FEATURES; `__call__` matches `Geometry.score`'s interface."""

    kind = 'layout-fitness-linear-v1'

    def __init__(self, weights, bias=0.0, metadata=None):
        if len(weights) != len(FEATURES): raise ValueError('weight length does not match FEATURES')
        self.weights = [float(x) for x in weights]; self.bias = float(bias)
        self.metadata = dict(metadata or {})

    def __call__(self, layout, geo):
        import numpy as np
        return float(np.dot(self.weights, extract(layout, geo)) + self.bias)

    def to_dict(self):
        return {'kind': self.kind, 'features': list(FEATURES),
                'weights': list(self.weights), 'bias': self.bias, 'metadata': self.metadata}

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path):
        row = json.loads(Path(path).read_text())
        if row.get('kind') != cls.kind: raise ValueError(f"unexpected fitness kind {row.get('kind')}")
        if tuple(row.get('features', ())) != FEATURES: raise ValueError('fitness feature order mismatch')
        return cls(row['weights'], row.get('bias', 0.0), row.get('metadata'))
