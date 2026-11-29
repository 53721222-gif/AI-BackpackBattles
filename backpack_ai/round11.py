"""Geometry-first proposals with battle simulation reserved for the final race."""
from __future__ import annotations

from collections import Counter
import math
import random
import time

from .board import is_bag, validate_layout
from .budget import _rank_key, confirm, race
from .lns import (CHARGE_PATHS, COMBAT_BAGS, SPEED_BAGS, Geometry, _entry, _index_layout,
                  _quarter_turn, _serialize, improve, repair, shortlist)
from .provenance import digest, fingerprints, layout_key, unpositioned
from .round10_search import cluster_variants
from .semantics import check_snapshot

VERSION = 'round11-geometry-first-v1'
FAMILIES = ('bag_assignment', 'core_cluster', 'card_path', 'charge_path')
SPECIAL_BAGS = SPEED_BAGS | COMBAT_BAGS | {'Engineer Box'}
MODES = ('win', 'margin', 'macro', 'macro-margin')


def margin_rank(wins, margins):
    """Preserve wins as the dominant signal and use bounded HP as a secondary signal."""
    base = _rank_key(wins)
    if wins and len(margins) == len(wins) and all(x is not None for x in margins):
        return base + .25 * sum(max(-1., min(1., x)) for x in margins) / len(margins)
    return base


class Region:
    def __init__(self, entries, board, geo):
        self.entries, self.geo = entries, geo
        self.active, _ = _index_layout(entries, board)
        self.bags = {i: geo.position(e) for i, e in self.active.items() if is_bag(geo.db, e['id'])}
        self.objects = {i: geo.position(e) for i, e in self.active.items() if i not in self.bags}
        self.support = sum(p.mask for p in self.bags.values())
        self._options = {}

    def options(self, i):
        if i not in self._options:
            self._options[i] = [p for p in self.geo.positions(self.entries[i]['id'])
                                if not p.mask & ~self.support]
        return self._options[i]

    def blockers(self, mask):
        return {i for i, p in self.objects.items() if p.mask & mask}

    def assignment(self, group):
        mask = sum(p.mask for p in group.values())
        removed = self.blockers(mask) | group.keys()
        if len(removed) > 8 or all(self.objects.get(i) == p for i, p in group.items()):
            return None
        fixed = {i: e for i, e in self.active.items() if i not in removed}
        fixed.update({i: _entry(self.entries[i], p) for i, p in group.items()})
        return fixed, 0, sorted(removed)


def bag_assignments(region, deadline):
    """Match useful recipients to disjoint supported footprints, including large items."""
    geo, entries = region.geo, region.entries
    bags = {i: p for i, p in region.bags.items() if entries[i]['id'] in SPECIAL_BAGS}
    if not bags:
        return
    options = []
    for i, entry in enumerate(entries):
        if time.monotonic() >= deadline:
            return
        if i in region.bags:
            continue
        compatible = [p.mask for j, p in bags.items() if geo.valid_target(
            entries[j]['id'], entry['id'], bag=True, target_entry=entry) is True]
        if not compatible:
            continue
        current = region.objects.get(i)
        old = sum(bool(current and current.mask & mask) for mask in compatible)
        ranked = []
        for p in region.options(i):
            gain = sum(bool(p.mask & mask) for mask in compatible) - old
            if gain > 0:
                score = gain * geo.importance(entry) - .4 * len(region.blockers(p.mask) - {i})
                ranked.append((score, p))
        ranked.sort(key=lambda row: -row[0])
        options.extend((score, i, p) for score, p in ranked[:3])
    options.sort(key=lambda row: -row[0])
    options = options[:24]
    for score, i, p in options[:6]:
        additions = [(gain, j, q) for gain, j, q in options if j != i and not (q.mask & p.mask)]
        for _, j, q in additions[:2]:
            plan = region.assignment({i: p, j: q})
            if plan:
                yield plan
        plan = region.assignment({i: p})
        if plan:
            yield plan


def _known_card(region, i):
    return 'card' in region.geo.db[region.entries[i]['id']].get('types', [])


def _card_chain_length(region, deck, objects):
    used = {deck}
    source = deck
    while objects[source].stars[0].bit_count() == 1:
        star = objects[source].stars[0]
        target = next((i for i, p in objects.items() if p.mask & star), None)
        if target is None or target in used or not _known_card(region, target):
            break
        used.add(target)
        source = target
    return len(used)-1


def card_assignments(region, deadline):
    """Build a bounded, single-successor path from a deck using actual star cells."""
    decks = [i for i in region.objects if region.entries[i]['id'] == 'Deck of Cards']
    cards = [i for i in range(len(region.entries)) if _known_card(region, i)]
    if len(cards) < 2:
        return
    for deck in decks[:2]:
        deck_pos = region.objects[deck]
        current_length = _card_chain_length(region, deck, region.objects)
        beam = [(0, deck_pos.mask, deck_pos.stars[0], {})]
        for _ in range(min(5, len(cards))):
            if time.monotonic() >= deadline:
                return
            next_beam = []
            for _, used, star, group in beam:
                if star.bit_count() != 1:
                    continue
                for i in cards:
                    if i in group:
                        continue
                    for p in region.options(i):
                        if not p.mask & star or p.mask & used or p.stars[0] & used:
                            continue
                        new_group = {**group, i: p}
                        occupied = used | p.mask
                        blockers = region.blockers(occupied) - new_group.keys() - {deck}
                        if len(blockers) + len(new_group) > 8:
                            continue
                        priority = len(blockers) - .1 * bool(p.stars[0] & region.support)
                        next_beam.append((priority, occupied, p.stars[0], new_group))
            if not next_beam:
                break
            next_beam.sort(key=lambda x: x[0])
            beam = next_beam[:12]
            if len(beam[0][3]) >= max(2, current_length):
                for _, _, _, group in beam[:3]:
                    plan = region.assignment(group)
                    if plan:
                        yield plan


def charge_mask(region, i, p):
    name = region.entries[i]['id']
    frame = region.geo.runtime['items'][name]['rot'][str(p.rotation)].get('charge_frame') or (0, 0)
    mask = 0
    for path in CHARGE_PATHS[name]:
        for x, y in path:
            dx, dy = _quarter_turn(x, y, p.rotation)
            r, c = p.row+dy-frame[1], p.col+dx-frame[0]
            if 0 <= r < 7 and 0 <= c < 9:
                mask |= 1 << (9*r+c)
    return mask & region.support & ~p.mask


def charge_assignments(region, deadline):
    """Route a known emitter through an optional splitter to actual receiver footprints."""
    entries, geo = region.entries, region.geo
    sources = [i for i in region.objects if entries[i]['id'] in CHARGE_PATHS
               and entries[i]['id'] not in ('Charge Splitter', 'Mana Crystal')]
    sources.sort(key=lambda i: -geo.importance(entries[i]))
    relays = [i for i, e in enumerate(entries) if e['id'] == 'Charge Splitter'][:2]
    receivers = [i for i, e in enumerate(entries) if i not in region.bags
                 and (e['id'] in ('Tesla Coil', 'Coil', 'Chainsaw', 'Robodog', 'Thunder Drake')
                      or float(geo.db[e['id']].get('cd') or 0) > 0)]
    receivers.sort(key=lambda i: (entries[i]['id'] not in ('Tesla Coil', 'Coil'),
                                  -geo.importance(entries[i]), i))
    receivers = receivers[:5]
    ranked = []
    for source in sources[:2]:
        old = region.objects[source]
        positions = [p for p in region.options(source) if (p.row, p.col) == (old.row, old.col)]
        for origin in positions:
            if time.monotonic() >= deadline:
                return
            path = charge_mask(region, source, origin)
            if not path:
                continue
            assignments = [({source: origin}, path)]
            for relay in relays:
                options = [p for p in region.options(relay) if p.mask & path and not p.mask & origin.mask]
                options.sort(key=lambda p: -charge_mask(region, relay, p).bit_count())
                assignments.extend(({source: origin, relay: p}, path | charge_mask(region, relay, p))
                                   for p in options[:2])
            for fixed, reach in assignments:
                group = dict(fixed)
                used = sum(p.mask for p in group.values())
                for i in receivers:
                    if i in group:
                        continue
                    choices = [p for p in region.options(i) if p.mask & reach and not p.mask & used]
                    if not choices:
                        continue
                    p = min(choices, key=lambda pos: len(region.blockers(pos.mask) - {i}))
                    group[i] = p
                    used |= p.mask
                    if len(group) >= len(fixed)+2:
                        break
                if len(group) > len(fixed):
                    plan = region.assignment(group)
                    if plan:
                        ranked.append((2*(len(group)-1) - .3*len(plan[2]), plan))
    ranked.sort(key=lambda x: -x[0])
    yield from (plan for _, plan in ranked[:8])


def augment(state, roots, geo, seed, deadline, *, root_limit=3, per_family=3):
    """Use a frozen bag board for anchors, lock linked items, then refill the rest."""
    rng = random.Random(seed)
    known = {layout_key(b) for b in roots}
    options = []
    attempts = Counter()
    entries = state['items']
    for parent in roots[:root_limit]:
        if time.monotonic() >= deadline:
            break
        region = Region(entries, parent, geo)
        # The Round 10 cluster locks the core and its known directed partners,
        # with explicit preservation of a supported empty star through refill.
        candidates = (
            bag_assignments(region, deadline),
            ((fixed, reserve, a['released']) for fixed, _, reserve, a in
             cluster_variants(entries, region.active, geo, rng, deadline)),
            card_assignments(region, deadline),
            charge_assignments(region, deadline),
        )
        for family, variants in zip(FAMILIES, candidates):
            for number, (fixed, reserved, removed) in enumerate(variants):
                if number == per_family or time.monotonic() >= deadline:
                    break
                attempts[family] += 1
                packed = repair(entries, geo, rng, deadline, fixed=fixed, reserved_empty=reserved)
                if packed is None or time.monotonic() >= deadline:
                    continue
                board = _serialize(state, entries, *packed, VERSION)
                key = layout_key(board)
                if key in known:
                    continue
                known.add(key)
                check_snapshot(board, state, geo.db, geo.required)
                if not validate_layout(board['items'], geo.db).valid:
                    raise AssertionError('macro repair produced an illegal board')
                board['proposal_family'] = family
                options.append((geo.score(board), board, {'family': family, 'released': removed}))
    options.sort(key=lambda x: -x[0])
    return options, dict(attempts)


def merge_shortlist(roots, proposals, *, count=8, reserve=4):
    """Protect existing roots and give each available mechanism an initial slot."""
    kept = list(roots[:max(1, count-reserve)])
    options = [board for _, board, _ in proposals]
    distinct = {}
    for board in options:
        distinct.setdefault(board['proposal_family'], board)
    seen = {layout_key(b) for b in kept}
    for board in [*distinct.values(), *options, *roots]:
        if len(kept) >= count:
            break
        key = layout_key(board)
        if key not in seen:
            kept.append(board)
            seen.add(key)
    return kept


def solve(payload, db, chars, *, checkpoint, opponents, seed=1, seconds=30.,
          combat_workers=1, fights=64, mode='macro', split_digest=None):
    """Cold experimental CLI path. All simulated battles happen after generation."""
    import torch
    from simulator.gd_core_engine import runtime_data
    from .budget import CombatPool
    from .inference import validate_request
    from .repair_policy import PolicyAdapter
    start = time.monotonic()
    if mode not in MODES or not checkpoint or not opponents:
        raise ValueError('Round 11 requires a valid mode, checkpoint and opponent pool')
    if not math.isfinite(seconds) or seconds <= 0 or fights < 1 or combat_workers < 1:
        raise ValueError('invalid Round 11 budgets')
    torch.set_num_threads(1)
    runtime = runtime_data()
    state = {k: v for k, v in payload.items() if k not in ('items', 'storage', 'human_reference')}
    state.update(items=[unpositioned(e) for e in validate_request(payload, db, runtime)], storage=[])
    pool = [o for o in opponents if o['round'] == state['round']
            and (not state.get('run') or o.get('run') != state['run'])
            and (not state.get('group') or o.get('group') != state['group'])]
    if not pool:
        raise ValueError('no independent round-matched opponents')
    policy = PolicyAdapter(checkpoint, db, runtime, state, split_digest=split_digest)
    geo = Geometry(db, runtime)
    initial_limit = seconds * (5.5/30 if 'macro' in mode else 7.5/30)
    initial, gen = improve(state, db, runtime, seed=seed, policy=policy, count=16,
                           seconds=max(.001, start+initial_limit-time.monotonic()))
    candidates = [initial[i] for i in shortlist(initial, geo, 8, seed+103)]
    options, attempts = [], {}
    if 'macro' in mode:
        options, attempts = augment(state, candidates, geo, seed+103, start+seconds*7.5/30)
        candidates = merge_shortlist(candidates, options)
    generated = time.monotonic()-start
    workers = CombatPool(combat_workers) if combat_workers > 1 else None
    try:
        batch = workers.batch if workers else None
        best, selection = race(candidates, pool, db, chars, seed=seed,
                               deadline=start+seconds*.9, stages=(6,16,64), batch_fn=batch,
                               ranker=margin_rank if 'margin' in mode else _rank_key)
        evidence = confirm(best, pool, db, chars, seed=seed+1000003, fights=fights,
                           deadline=start+seconds, batch_fn=batch)
    finally:
        if workers:
            workers.close()
    check_snapshot(best, state, db, geo.required)
    return {'status': 'ok', 'game_version': '1.1.9', 'board': [7,9], 'layout': best['items'],
            'storage': best['storage'], 'evaluation': evidence,
            'search': {'generator': VERSION, 'mode': mode, 'cold_start': True,
                       'operations': gen['operations'], 'legal_candidates': gen['legal_candidates']+len(options),
                       'macro_attempts': attempts, 'macro_candidates': len(options), 'selection': selection,
                       'generation_seconds': generated, 'elapsed_seconds': time.monotonic()-start,
                       'combat_workers': combat_workers, 'time_budget_seconds': seconds},
            'fingerprints': {**fingerprints(), 'split': policy.split_digest},
            'notice': None if evidence['fights'] else '未完成独立战斗确认'}
