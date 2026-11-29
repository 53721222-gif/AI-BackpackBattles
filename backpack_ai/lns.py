"""Cold construction and bounded destroy/repair search on a 63-bit board."""
from __future__ import annotations
import collections
import copy
import math
import os
import random
import time
from dataclasses import dataclass

from .board import is_bag, occupied, placements, validate_layout
from .provenance import unpositioned, layout_key
from .semantics import mandatory_ids, check_snapshot
from .static_rules import predicate, affects_empty

GENERATOR_VERSION = 'cold-lns-v5-synergy'

SPEED_BAGS = {'Fanny Pack', 'Vineweave Basket', 'Scholar Bag', 'Sewing Case', 'Toolbox', 'Potion Belt'}
COMBAT_BAGS = {'Ranger Bag', 'Berserker Bag', 'Relic Case', 'Puzzlebag J', 'Puzzlebag L', 'Puzzlebag S', 'Puzzlebag T', 'Puzzlebag Z'}

# CoreItem.sendCharge walks these cells (x=col, y=row) from the emitter, rotating
# the vector by the item's quarter turn and subtracting charge_frame[rotation].
# The runtime's collision is already normalized, so the raw frame offset is what
# maps the authored cells onto the board.  Source: gd_core_py item scripts.
CHARGE_PATHS = {
    'Battery': (((-1, -1), (-1, -2), (-1, -3), (-1, -4), (-1, -5)),),
    'Generator': (((-1, -1), (-1, -2), (-2, -3), (-2, -4), (-1, -5), (0, -5)),),
    'Lightning Staff': (((0, -2), (1, -2), (2, -1), (3, -2), (4, -1), (5, 0), (4, 1)),),
    'Charge Splitter': (((-1, -1), (-2, -1), (-2, 0), (-2, 1), (-3, 1), (-4, 1), (-4, 0)),
                        ((-1, -1), (0, -1), (0, -2), (0, -3), (1, -3), (2, -3), (2, -2))),
    'Cog Badge': (((-1, -1), (-1, -2), (-1, -3), (-1, -4), (-2, -3), (-3, -2), (-4, -1),
                   (-3, 0), (-2, 1), (-1, 2), (0, 1), (1, 0), (2, -1), (1, -2)),),
    'Con-Trap-Tron': (((-1, -1), (0, -2), (1, -3), (2, -2), (2, -1)),
                      ((-1, 0), (-1, 1), (0, 2), (1, 1), (2, 1))),
    'Mana Crystal': (((0, 0), (-1, 0), (-2, 0), (-3, 0)), ((0, 0), (0, -1), (0, -2)),
                     ((0, 0), (1, 0), (2, 0), (3, 0)), ((0, 0), (0, 1), (0, 2))),
}


# Building the rotated charge path for every placement is measurable search
# overhead when the term is off, so the whole experiment is gated once.
_CHARGE_ENABLED = os.environ.get('BACKPACK_AI_CHARGE_GEOM', '0') == '1'
_CHARGE_OP = os.environ.get('BACKPACK_AI_CHARGE_OP', '0') == '1'
_ORDER_PRIOR = os.environ.get('BACKPACK_AI_ORDER_PRIOR', 'importance')


def _quarter_turn(x: int, y: int, rotation: int) -> tuple[int, int]:
    """Godot's _rotVecQuarterTurns: clockwise in y-down screen space."""
    rotation %= 360
    if rotation == 90:
        return -y, x
    if rotation == 180:
        return -x, -y
    if rotation == 270:
        return y, -x
    return x, y


@dataclass(frozen=True)
class Position:
    row: int
    col: int
    rotation: int
    mask: int
    stars: tuple[int, ...]
    paths: tuple[tuple[int, ...], ...] = ()


class Geometry:
    def __init__(self, item_db, runtime):
        self.db, self.runtime = item_db, runtime
        self.options = {}; self.by_anchor = {}; self.predicates = {}; self.empty_affect = {}
        self.required = mandatory_ids(item_db)

    def positions(self, name):
        if name not in self.options:
            result = []
            chain = self.db[name].get('behavior', {}).get('extends_chain', [])
            is_potion = 'Potion' in chain
            is_stone_bag = name == 'Bag of Stones'
            for p in placements(self.db, name):
                r, c = p['at']; rotation = p['r']
                cells = occupied(self.db, name, r, c, rotation)
                mask = sum(1 << (rr * 9 + cc) for rr, cc in cells)
                affected = self.runtime['items'][name]['rot'][str(rotation)]['affected']
                star_masks = []
                for color in range(4):
                    pts = set(map(tuple, affected.get(str(color), [])))
                    if color == 0 and not pts:
                        if is_potion:
                            ordered=self.runtime['items'][name]['rot'][str(rotation)]['collision']
                            x,y=ordered[1 if rotation==180 else 0]
                            pts={(x,y-1)}
                        elif is_stone_bag:
                            ordered=set(map(tuple,self.runtime['items'][name]['rot'][str(rotation)]['collision']))
                            pts={(x,y-1) for x,y in ordered if (x,y-1) not in ordered}
                    star_masks.append(sum(1 << ((r+y)*9+c+x) for x, y in pts
                                          if 0 <= r+y < 7 and 0 <= c+x < 9))
                path_cells = []
                if _CHARGE_ENABLED and name in CHARGE_PATHS:
                    frame = (self.runtime['items'][name]['rot'][str(rotation)]
                             .get('charge_frame') or (0, 0))
                    for path in CHARGE_PATHS[name]:
                        cells = []
                        for x, y in path:
                            dx, dy = _quarter_turn(x, y, rotation)
                            rr, cc = r + dy - frame[1], c + dx - frame[0]
                            if 0 <= rr < 7 and 0 <= cc < 9:
                                cells.append(rr * 9 + cc)
                        path_cells.append(tuple(cells))
                pos = Position(r, c, rotation, mask, tuple(star_masks), tuple(path_cells))
                result.append(pos); self.by_anchor[name, r, c, rotation] = pos
            self.options[name] = result
        return self.options[name]

    def position(self, entry):
        self.positions(entry['id'])
        return self.by_anchor[entry['id'], *entry['at'], entry.get('r', 0)]

    def valid_target(self, source, target, color=0, bag=False, target_entry=None):
        if target_entry is not None and 'crafted' in target_entry:
            return predicate(self.db, source, target, color, bag,
                             target_entry=target_entry, runtime=self.runtime)
        key = source, target, color, bag
        if key not in self.predicates:
            self.predicates[key] = predicate(self.db, source, target, color, bag,
                                             runtime=self.runtime)
        return self.predicates[key]

    def wants_empty(self, name, color=0):
        key = name, color
        if key not in self.empty_affect:
            self.empty_affect[key] = affects_empty(self.db, name, color)
        return self.empty_affect[key]

    def importance(self, entry):
        d = self.db[entry['id']]
        cd = float(d.get('cd') or 0)
        dps = (float(d.get('min_dam') or 0) + float(d.get('max_dam') or 0)) / (2*max(cd, .5))
        return 1 + math.sqrt(max(0, float(d.get('price') or 0))) + .3*dps + .5*len(entry.get('gems') or [])

    def charge_relation(self, a, pa, b, pb):
        """Charge emitters pay off when cooldown items sit on their authored paths.

        Each cell a charge crosses delivers speed to the first item standing on
        it, growing with the cell index.  Only a behaviourally relevant target
        (cooldown/weapon) is worth a full link; anything else still gets a
        smaller reward so emitters do not strand their rays on empty floor.
        """
        # Disabled by default: the clean 28-state A/B with the original race tie-break
        # measured 38.20% with charges vs 40.18% without, so the hand-authored charge
        # paths are kept as an opt-in experiment only (BACKPACK_AI_CHARGE_GEOM=1).
        if not pa.paths or not _CHARGE_ENABLED:
            return 0.
        bmask = pb.mask
        d = self.db[b['id']]
        if is_bag(self.db, b['id']):
            return 0.  # bags have no use for the speed a charge delivers.
        cd = float(d.get('cd') or 0)
        if cd > 0 or 'weapon' in d.get('types', []):
            weight = 1.
        elif b['id'] in CHARGE_PATHS or 'accessory' in d.get('types', []):
            weight = .6   # another emitter/accessory: useful, but not a payoff.
        else:
            weight = .25
        imp = self.importance(b)
        best = 0.
        for path in pa.paths:
            for index, cell in enumerate(path):
                if (bmask >> cell) & 1 and not (pa.mask >> cell) & 1:
                    gain = (1. + .12*min(index, 6)) * (1. + .15*imp) * weight
                    best = max(best, gain)
                    break
        return .5 * best

    def relation(self, a, pa, b, pb):
        score = 0.
        if is_bag(self.db, a['id']):
            if pa.mask & pb.mask and self.valid_target(a['id'], b['id'], bag=True, target_entry=b) is True:
                imp = self.importance(b)
                if a['id'] in SPEED_BAGS or a['id'] in COMBAT_BAGS:
                    score += (.25 if 'card' in self.db[b['id']].get('types', []) else .75) * imp
                else:
                    score += .45 * imp
            return score
        if pa.paths:
            score += self.charge_relation(a, pa, b, pb)
        a_types = self.db[a['id']].get('types', [])
        b_types = self.db[b['id']].get('types', [])
        if 'card' in a_types and 'card' in b_types and (pa.stars[0] & pb.mask) and (pb.stars[0] & pa.mask):
            return 0.
        for color, star in enumerate(pa.stars):
            if star & pb.mask and self.valid_target(a['id'], b['id'], color, target_entry=b) is True:
                frequency = 1/max(.5, float(self.db[b['id']].get('cd') or 3))
                chain = self.db[a['id']].get('behavior', {}).get('extends_chain', [])
                if (a['id'] == 'Goobert' or 'Goobert' in chain) and is_bag(self.db, b['id']):
                    frequency = 0.  # Bag.activate does not emit the item activation signal.
                score += (1 + .18*self.importance(a) + .18*self.importance(b)) * min(2.2, frequency)
        return score

    def score(self, layout):
        es = layout['items']; ps = [self.position(e) for e in es]
        result = sum(2*self.importance(e) for e in es if not is_bag(self.db, e['id']))
        filled = 0; support = 0
        for other, q in zip(es, ps):
            if not is_bag(self.db, other['id']): filled |= q.mask
            else: support |= q.mask
        empty_bag_cells = support & ~filled
        for i, (e, p) in enumerate(zip(es, ps)):
            e_is_card = 'card' in self.db[e['id']].get('types', [])
            for j, (other, q) in enumerate(zip(es, ps)):
                if i != j:
                    if (e_is_card or e['id'] == 'Deck of Cards') and 'card' in self.db[other['id']].get('types', []):
                        continue
                    result += self.relation(e, p, other, q)
            if e['id'] == 'Deck of Cards':
                cur = i; visited = {i}
                while True:
                    star = ps[cur].stars[0]
                    nxt = next((j for j, (oe, oq) in enumerate(zip(es, ps))
                                if j not in visited and 'card' in self.db[oe['id']].get('types', [])
                                and (star & oq.mask)), None)
                    if nxt is None: break
                    visited.add(nxt); cur = nxt
                    result += 3.5 + 0.35 * len(visited)
            if not is_bag(self.db, e['id']) and self.wants_empty(e['id'], 0):
                weight = .35 * self.importance(e) if 'weapon' in self.db[e['id']].get('types', []) else .3
                result += weight * (p.stars[0] & empty_bag_cells).bit_count()
        return result


def _entry(entry, p):
    return {**unpositioned(entry), 'at': [p.row, p.col], 'r': p.rotation}


def translated_key(layout):
    """Whole-layout translation is equivalent within the supported 7x9 board.

    Retain direction, instance order and every binding. Empty-cell effects only
    see supported cells, which translate together with their bags.
    """
    dr=min(e['at'][0] for e in layout['items']);dc=min(e['at'][1] for e in layout['items'])
    return layout_key({'items':[{**e,'at':[e['at'][0]-dr,e['at'][1]-dc]} for e in layout['items']],
                       'storage':layout.get('storage',[])})


def _pack_bags(entries, geo, rng, deadline, fixed=(), node_limit=15000, policy=None):
    answer = dict(fixed); fixed_mask = 0
    for e in answer.values(): fixed_mask |= geo.position(e).mask
    remaining = [i for i, e in enumerate(entries) if is_bag(geo.db, e['id']) and i not in answer]
    bag_area = {i: len(occupied(geo.db, entries[i]['id'], 0, 0, 0)) for i in remaining}
    trail = []
    if policy is not None and getattr(policy,'joint_bags',False):
        learned=dict(answer);mask=fixed_mask;rest=list(remaining)
        while rest and time.monotonic()<deadline:
            opts={i:[p for p in geo.positions(entries[i]['id']) if not p.mask&mask] for i in rest}
            avail=[i for i in rest if opts[i]]
            if not avail:break
            max_sz=max(bag_area[i] for i in avail)
            tier=[i for i in avail if bag_area[i]>=max_sz-1]
            i,p=policy.choose_next(entries,learned,{},tier,opts,rng)
            if p is None or i not in rest or p.mask&mask:break
            learned[i]=_entry(entries[i],p);mask|=p.mask;rest.remove(i);trail.append((i,p))
        if not rest:return learned
        # Learned partial bag placements can dead-end. Try repairing from the
        # longest solvable learned prefix before falling back to fixed bags.
    remaining.sort(key=lambda i: -bag_area[i])
    row_masks = [0x1FF << (r * 9) for r in range(7)]
    col_masks = [sum(1 << (r * 9 + c) for r in range(7)) for c in range(9)]
    def bounds(m):
        if not m: return 7, -1, 9, -1
        r0 = next(r for r in range(7) if m & row_masks[r])
        r1 = next(r for r in range(6, -1, -1) if m & row_masks[r])
        c0 = next(c for c in range(9) if m & col_masks[c])
        c1 = next(c for c in range(8, -1, -1) if m & col_masks[c])
        return r0, r1, c0, c1
    p_bounds = {p.mask: bounds(p.mask) for i in remaining for p in geo.positions(entries[i]['id'])}
    nodes = 0
    def visit(k, mask, order, limit):
        nonlocal nodes
        if k == len(order): return True
        if nodes >= limit or time.monotonic() >= deadline: return False
        i = order[k]; opts = [p for p in geo.positions(entries[i]['id']) if not p.mask & mask]
        if not opts: return False
        # Compact bags leave long connected corridors for large weapons.
        rng.shuffle(opts)
        mr0, mr1, mc0, mc1 = bounds(mask)
        def compact(p):
            pr0, pr1, pc0, pc1 = p_bounds[p.mask]
            r0 = pr0 if pr0 < mr0 else mr0
            r1 = pr1 if pr1 > mr1 else mr1
            c0 = pc0 if pc0 < mc0 else mc0
            c1 = pc1 if pc1 > mc1 else mc1
            return (r1 - r0 + 1) * (c1 - c0 + 1) + rng.random()*4
        opts.sort(key=compact)
        for p in opts:
            nodes += 1; answer[i] = _entry(entries[i], p)
            if visit(k+1, mask | p.mask, order, limit): return True
            answer.pop(i)
        return False
    if trail:
        for keep_n in range(len(trail)-1, max(-1, len(trail)-3), -1):
            if time.monotonic() >= deadline: break
            answer = dict(fixed); mask = fixed_mask; kept = set()
            for idx, p in trail[:keep_n]:
                answer[idx] = _entry(entries[idx], p); mask |= p.mask; kept.add(idx)
            order = [i for i in remaining if i not in kept]
            nodes = 0
            if visit(0, mask, order, min(400, node_limit)):
                return answer
    spent = 0
    for limit in (300, 300, 400, 500, 700, 1000, 1800, 4000, 6000):
        budget = min(limit, node_limit - spent)
        if budget <= 0 or time.monotonic() >= deadline: break
        answer = dict(fixed); nodes = 0
        if visit(0, fixed_mask, remaining, budget):
            return answer
        spent += nodes
    return None


def repair(entries, geo, rng, deadline, *, fixed=None, guided=True, policy=None, force_storage=(), degree=None, reserved_empty=0):
    """Repack removed entries; fixed contains only internally generated positions."""
    fixed = dict(fixed or {})
    force_storage=set(force_storage)
    if any(entries[i]['id'] in geo.required for i in force_storage):return None
    fixed={i:e for i,e in fixed.items() if i not in force_storage}
    fixed_bags = {i:e for i,e in fixed.items() if is_bag(geo.db, e['id'])}
    answer = _pack_bags(entries, geo, rng, deadline, fixed_bags.items(),policy=policy)
    if answer is None: return None
    support = 0
    for e in answer.values(): support |= geo.position(e).mask
    filled = 0
    for i,e in fixed.items():
        if is_bag(geo.db, e['id']): continue
        try:p = geo.position(e)
        except KeyError:return None  # Unequal-shape anchor swaps may cross bounds.
        if p.mask & ~support or p.mask & (filled | reserved_empty): return None
        answer[i] = e; filled |= p.mask
    if reserved_empty & ~support: return None
    rest = [i for i,e in enumerate(entries) if not is_bag(geo.db, e['id']) and i not in answer and i not in force_storage]
    rng.shuffle(rest)
    item_area = {i: len(occupied(geo.db, entries[i]['id'], 0, 0, 0)) for i in rest}
    item_imp = {i: geo.importance(entries[i]) for i in rest}
    if guided:
        priority = {i: (item_imp[i] + 0.35 * item_area[i] + (3.0 if entries[i]['id'] == 'Deck of Cards' else 0.0)) * (.85 + .3 * rng.random()) for i in rest}
        if _ORDER_PRIOR == 'degree' and degree:
            # Hub-first: place items that can affect (or be affected by) many
            # others first, so their star pattern is not blocked by later items.
            # Degrees are precomputed once per solve; computing them per repair
            # costs more than the whole operation budget under wall-clock search.
            priority = {i: priority[i] + 0.35 * degree.get(entries[i]['id'], 0) for i in rest}
        rest.sort(key=lambda i: (entries[i]['id'] not in geo.required, item_area[i] == 1, -priority[i]))
    else:
        rest.sort(key=lambda i: entries[i]['id'] not in geo.required)
    storage = {i:unpositioned(entries[i]) for i in force_storage}
    while rest:
        if time.monotonic() >= deadline:
            storage.update({j:unpositioned(entries[j]) for j in rest if j not in answer})
            break
        if policy is not None and hasattr(policy,'choose_next'):
            all_options={j:[p for p in geo.positions(entries[j]['id']) if not (p.mask&~support or p.mask&(filled | reserved_empty))]
                         for j in rest}
            unfit=[j for j in rest if not all_options[j]]
            if unfit:
                if any(entries[j]['id'] in geo.required for j in unfit): return None
                for j in unfit:
                    rest.remove(j); storage[j]=unpositioned(entries[j])
                if not rest: break
            req_tier=[j for j in rest if entries[j]['id'] in geo.required]
            core_tier=[j for j in rest if item_area[j]>=3 or entries[j]['id']=='Deck of Cards']
            mid_tier=[j for j in rest if item_area[j]==2]
            tier=req_tier or core_tier or mid_tier or rest
            i,chosen=policy.choose_next(entries,answer,storage,tier,all_options,rng)
            rest.remove(i)
            if chosen is None:
                storage[i]=unpositioned(entries[i]);continue
            answer[i]=_entry(entries[i],chosen);filled|=chosen.mask
            continue
        i=rest.pop(0)
        e = entries[i]
        options = [p for p in geo.positions(e['id']) if not (p.mask & ~support or p.mask & (filled | reserved_empty))]
        if not options:
            if e['id'] in geo.required: return None
            storage[i] = unpositioned(e); continue
        rng.shuffle(options)
        if guided:
            existing = [(other, geo.position(other)) for other in answer.values()]
            e_wants_empty = geo.wants_empty(e['id'], 0)
            e_is_card = 'card' in geo.db[e['id']].get('types', [])
            empty_support = support & ~filled
            card_tails = 0
            if e_is_card:
                cards_on_board = [(other, q) for other, q in existing if 'card' in geo.db[other['id']].get('types', [])]
                decks = [(other, q) for other, q in existing if other['id'] == 'Deck of Cards']
                for _, dq in decks:
                    cur_q = dq; vis = set()
                    while True:
                        nxt = next(((idx, cq) for idx, (_, cq) in enumerate(cards_on_board)
                                    if idx not in vis and (cur_q.stars[0] & cq.mask)), None)
                        if nxt is None: break
                        vis.add(nxt[0]); cur_q = nxt[1]
                    card_tails |= cur_q.stars[0]
            def gain(p):
                value = 0.
                for other,q in existing:
                    if e_is_card and 'card' in geo.db[other['id']].get('types', []):
                        continue
                    value += geo.relation(e,p,other,q) + geo.relation(other,q,e,p)
                if e_is_card:
                    if p.mask & card_tails:
                        value += 5.0
                    if p.stars[0] & empty_support & ~p.mask:
                        value += 2.2
                elif e['id'] == 'Deck of Cards':
                    if p.stars[0] & empty_support & ~p.mask:
                        value += 2.5
                if e_wants_empty:
                    value += 1.4 * (p.stars[0] & empty_support & ~p.mask).bit_count()
                for other,q in existing:
                    if not is_bag(geo.db, other['id']) and geo.wants_empty(other['id'], 0):
                        if not geo.valid_target(other['id'], e['id'], 0, False, e):
                            value -= 1.4 * (q.stars[0] & p.mask).bit_count()
                # Keep ordinary packing compact without outweighing real links.
                return value - .015*(p.row+p.col) + rng.random()*.15
            # Bounded positional shortlist keeps large inventories responsive.
            options.sort(key=gain, reverse=True)
        if policy is not None:
            chosen = policy.choose(entries, answer, storage, i, options, rng)
        else:
            chosen = options[0]
        answer[i] = _entry(e, chosen); filled |= chosen.mask
    if any(entries[i]['id'] in geo.required for i in storage): return None
    return answer, storage


def _serialize(state, entries, answer, storage, method):
    context = {k:v for k,v in state.items() if k not in ('items','storage','human_reference')}
    return {**context, 'items':[answer[i] for i in sorted(answer)],
            'storage':[storage[i] for i in sorted(storage)], 'method':method}


def _index_layout(entries, layout):
    slots = collections.defaultdict(list)
    for i,e in enumerate(entries): slots[repr(sorted(unpositioned(e).items()))].append(i)
    active, stored = {}, {}
    for field, target in [('items',active),('storage',stored)]:
        for e in layout.get(field,[]):
            i = slots[repr(sorted(unpositioned(e).items()))].pop(0)
            target[i] = e
    return active, stored


def bag_pattern(layout, db):
    bags=[e for e in layout['items'] if is_bag(db,e['id'])]
    dr=min(e['at'][0] for e in bags);dc=min(e['at'][1] for e in bags)
    return tuple((e['id'],e['at'][0]-dr,e['at'][1]-dc,e.get('r',0)) for e in bags)


def shortlist(layouts, geo, count, seed, scores=None):
    """Keep ranking quality, bag diversity, bench alternatives and exploration."""
    n=min(count,len(layouts));rng=random.Random(seed)
    if scores is None:scores=[geo.score(x) for x in layouts]
    order=sorted(range(len(layouts)),key=lambda i:(-scores[i],i));chosen=[]
    def add(i):
        if i not in chosen and len(chosen)<n:chosen.append(i)
    # Reserve the last slots BEFORE a model/heuristic can truncate them away.
    policy_indices=[i for i in order if layouts[i].get('proposal_family')=='policy']
    reserve_policy=min(2 if n>=6 else int(n>=4),len(policy_indices))
    reserve_bag=2 if n>=8 else int(n>=4)
    reserve_storage=int(n>=4 and any(x.get('storage') for x in layouts))
    reserve_random=int(n>=3)
    main=max(1,n-reserve_policy-reserve_bag-reserve_storage-reserve_random)
    for i in order[:main]:add(i)
    if reserve_policy:
        have_policy=sum(layouts[i].get('proposal_family')=='policy' for i in chosen)
        for i in policy_indices:
            if have_policy>=reserve_policy:break
            if i not in chosen:add(i);have_policy+=1
    patterns={bag_pattern(layouts[i],geo.db) for i in chosen}
    for i in order:
        if len(chosen)>=main+reserve_policy+reserve_bag:break
        p=bag_pattern(layouts[i],geo.db)
        if p not in patterns:add(i);patterns.add(p)
    if reserve_storage:
        # Already selected bench candidates satisfy this quota.
        if not any(layouts[i].get('storage') for i in chosen):
            add(next(i for i in order if layouts[i].get('storage')))
    if reserve_random:
        rest=[i for i in order if i not in chosen]
        if rest:add(rng.choice(rest))
    for i in order:add(i)
    return chosen


def neighborhood(entries, parent, geo, rng, mode=None):
    """Yield the legacy move constraints, then its ordinary repair constraints."""
    active, _ = _index_layout(entries, parent)
    item_db = geo.db
    forced = ()
    modes=('move','swap','cluster','bag','storage')+((('charge',)) if _CHARGE_OP else ())
    mode = rng.choice(modes) if mode is None else mode
    available = [i for i in active if not is_bag(item_db,entries[i]['id'])]
    remove = set()
    if mode == 'bag':
        bag_ids = [i for i in active if is_bag(item_db,entries[i]['id'])]
        if bag_ids:
            special_bags = [i for i in bag_ids if entries[i]['id'] in (SPEED_BAGS | COMBAT_BAGS)]
            if special_bags and available and rng.random() < 0.55:
                sb = rng.choice(special_bags); sb_mask = geo.position(active[sb]).mask
                in_sb = [j for j in available if geo.position(active[j]).mask & sb_mask]
                out_sb = [j for j in available if not (geo.position(active[j]).mask & sb_mask)
                          and geo.valid_target(entries[sb]['id'], entries[j]['id'], 0, True, entries[j]) is True]
                out_sb.sort(key=lambda j: -geo.importance(entries[j]))
                remove.update(in_sb)
                if out_sb: remove.update(out_sb[:2])
                else: remove.add(sb)
            else:
                i=rng.choice(bag_ids); remove.add(i); mask=geo.position(active[i]).mask
                remove.update(j for j in available if geo.position(active[j]).mask & mask)
    elif available:
        if mode == 'cluster':
            core_candidates = sorted(available, key=lambda i: -geo.importance(entries[i]))
            anchor = rng.choice(core_candidates[:max(1, len(core_candidates)//2)])
            p=geo.position(active[anchor])
            near=sorted(available,key=lambda i:abs(active[i]['at'][0]-p.row)+abs(active[i]['at'][1]-p.col))
            remove.update(near[:rng.randint(2,5)])
            partners = [j for j in available if j != anchor and j not in remove and (
                geo.valid_target(entries[anchor]['id'], entries[j]['id'], 0, False, entries[j]) is True or
                geo.valid_target(entries[j]['id'], entries[anchor]['id'], 0, False, entries[anchor]) is True)]
            if partners:
                rng.shuffle(partners); remove.update(partners[:2])
        elif mode == 'charge':
            # Mechanics operator: move a cooldown consumer onto an emitter's charge
            # path (or swap it with a non-consumer on the path); repair verifies.
            emitters=[i for i in available if entries[i]['id'] in CHARGE_PATHS]
            consumers=[i for i in available if entries[i]['id'] not in CHARGE_PATHS and
                       float((item_db.get(entries[i]['id']) or {}).get('cd') or 0)>0]
            if emitters and consumers:
                em=rng.choice(emitters)
                cells=[bit for path in geo.position(active[em]).paths for bit in path]
                path_mask=sum(1<<bit for bit in cells)
                masks={j:geo.position(active[j]).mask for j in available}
                occ_mask=0
                for j in available:occ_mask|=masks[j]
                off=[j for j in consumers if not (masks[j]&path_mask)]
                far=[j for j in available if j!=em and not (masks[j]&path_mask)]
                off.sort(key=lambda j:-geo.importance(entries[j]))
                far.sort(key=lambda j:geo.importance(entries[j]))
                tries=[]
                for bit in [b for b in cells if not (occ_mask&(1<<bit))][:3]:
                    row,col=divmod(bit,9)
                    if off:
                        for rot in (0,1,2,3):tries.append((off[0],{'at':[row,col],'r':rot*90}))
                if far:
                    for bit in cells[:4]:
                        row,col=divmod(bit,9)
                        for rot in (0,1,2,3):tries.append((far[0],{'at':[row,col],'r':rot*90}))
                rng.shuffle(tries)
                base={i:e for i,e in active.items()}
                for moved,at in tries[:8]:
                    cand=dict(base);cand[moved]={**active[moved],**at}
                    if (yield mode, cand, (), True):
                        break
        else:
            anchor=rng.choice(available)
            remove.update(rng.sample(available,min(len(available),2 if mode in ('swap','storage') else 1)))
    if mode=='storage':
        # A deliberate bench action is useful even if the item fits:
        # a weak weapon may consume stamina needed by the main weapon.
        eligible=[i for i in available if entries[i]['id'] not in geo.required]
        if eligible:
            eligible.sort(key=lambda i: (geo.importance(entries[i]), -float((item_db.get(entries[i]['id']) or {}).get('stamina', 0) or 0)))
            pool = eligible[:max(1, len(eligible)//2)] if rng.random() < 0.7 else eligible
            forced=(rng.choice(pool),);remove.update(forced)
    fixed = {i:e for i,e in active.items() if i not in remove}
    if mode=='swap' and len(remove)==2:
        i,j=sorted(remove)
        # Try a real anchor swap; repair still verifies unequal shapes.
        swapped={**fixed,i:{**active[i],'at':active[j]['at']},j:{**active[j],'at':active[i]['at']}}
        yield mode, swapped, (), True
    yield mode, fixed, forced, False


def improve(state, item_db, runtime, *, seed=1, count=16, seconds=8,
            max_operations=256, policy=None, initial_layouts=(), repair_fn=repair):
    start = time.monotonic(); deadline = start+seconds
    if not math.isfinite(seconds) or seconds <= 0 or count < 1: raise ValueError('positive finite search budget required')
    # Strip before any constructor or policy sees the inventory.
    entries = [copy.deepcopy(unpositioned(e)) for e in state['items']]
    bag_area=sum(len(occupied(item_db,e['id'],0,0,0)) for e in entries if is_bag(item_db,e['id']))
    if bag_area>63:raise ValueError('无可行布局：全部背包占格超过 63')
    geo = Geometry(item_db,runtime); rng = random.Random(seed)
    degree = None
    if _ORDER_PRIOR == 'degree':
        names = sorted({e['id'] for e in entries})
        degree = {n: sum(1 for o in names if o != n and any(
            geo.valid_target(n, o, c) or geo.valid_target(o, n, c) for c in range(4)))
            for n in names}
    archive = {}; bench_archive={}; traces = []; attempts = collections.Counter()
    def keep(layout, operation, family='heuristic'):
        check_snapshot(layout, {**state,'items':entries}, item_db, geo.required)
        if not validate_layout(layout['items'], item_db).valid:
            raise AssertionError('repair produced illegal geometry')
        key = translated_key(layout)
        if key not in archive:
            layout={**layout,'proposal_family':family}
            scored=(geo.score(layout),layout);archive[key] = scored
            if layout.get('storage'):
                pattern=tuple(sorted(repr(sorted(unpositioned(e).items())) for e in layout['storage']))
                if pattern not in bench_archive or scored[0]>bench_archive[pattern][0]:
                    bench_archive[pattern]=scored
                if len(bench_archive)>max(8,count):
                    worst=min(bench_archive,key=lambda k:bench_archive[k][0]);bench_archive.pop(worst)
            traces.append({'operation':operation, 'family':family,'layout':layout})
            if len(archive) > max(16,count*4):
                families=collections.Counter(x[1].get('proposal_family') for x in archive.values())
                largest=max(families,key=families.get)
                ranked=sorted((k for k in archive if archive[k][1].get('proposal_family')==largest),
                              key=lambda k:archive[k][0])
                remove=ranked[:max(1,len(ranked)//8)]
                for k in remove: archive.pop(k)
    for layout in initial_layouts:keep(copy.deepcopy(layout),'seed',layout.get('proposal_family','combat_seed'))
    for operation in range(max_operations):
        if time.monotonic() >= deadline: break
        fixed = {}; forced=(); mode = 'construct'
        cycle=operation%16
        family=('policy' if cycle<6 and policy is not None else 'heuristic' if cycle<11 else 'random')
        if operation<3:family=('policy' if policy else 'heuristic','heuristic','random')[operation]
        if archive and operation % 8 and operation>=3:
            matching=[x for x in archive.values() if x[1].get('proposal_family')==family]
            elites = sorted(matching or archive.values(),key=lambda x:x[0],reverse=True)
            parent = rng.choice(initial_layouts) if initial_layouts and operation%4==1 else rng.choice(elites[:min(8,len(elites))])[1]
            variants = neighborhood(entries, parent, geo, rng)
            mode, fixed, forced, preliminary = next(variants)
            while preliminary:
                trial = repair_fn(entries, geo, rng, deadline, fixed=fixed, guided=True, degree=degree)
                if trial:
                    keep(_serialize(state, entries, *trial, 'cold_lns'), mode, family)
                mode, fixed, forced, preliminary = variants.send(trial)
        attempts[mode]+=1
        packed=repair_fn(entries,geo,rng,deadline,fixed=fixed,guided=family!='random',
                      policy=policy if family=='policy' else None,force_storage=forced,degree=degree)
        if packed:
            keep(_serialize(state,entries,*packed,'cold_lns' if mode!='construct' else 'cold_construct'),mode,family)
    if not archive:
        raise ValueError('搜索预算内未找到保留所有必需物品的合法布局；增加时间预算')
    ranked=sorted(archive.values(),key=lambda x:x[0],reverse=True)
    # Independent proposal channels cannot disappear through global ranking.
    seeds=[];seen=set()
    quotas={'policy':6,'heuristic':5,'random':5} if policy else {'heuristic':10,'random':6}
    for family,quota in quotas.items():
        for row in [x for x in ranked if x[1].get('proposal_family')==family][:max(1,round(count*quota/16))]:
            key=translated_key(row[1])
            if key not in seen:seeds.append(row);seen.add(key)
    for row in ranked:
        if len(seeds)>=max(count,16):break
        key=translated_key(row[1])
        if key not in seen:seeds.append(row);seen.add(key)
    ranked=seeds
    # Reserve 1/8 for uniform archive exploration rather than model/heuristic elitism.
    n=min(count,len(ranked));elite=max(1,n-n//8)
    selected=ranked[:elite]
    if n>elite:selected+=rng.sample(ranked[elite:],n-elite)
    # Counterfactual active sets need representation despite a packing heuristic
    # favoring full inventories. Combat, not missing-item price, decides them.
    alternatives=sorted(bench_archive.values(),key=lambda x:x[0],reverse=True)
    if alternatives and n>=4:
        reserve=min(max(1,n//4),len(alternatives))
        kept=selected[:n-reserve];seen={translated_key(x[1]) for x in kept}
        for row in alternatives:
            if translated_key(row[1]) not in seen:
                kept.append(row);seen.add(translated_key(row[1]))
                if len(kept)==n:break
        for row in selected:
            if len(kept)==n:break
            if translated_key(row[1]) not in seen:kept.append(row);seen.add(translated_key(row[1]))
        selected=kept
    return [x[1] for x in selected], {'generator':GENERATOR_VERSION,'operations':sum(attempts.values()),
        'operations_by_type':dict(attempts),'legal_candidates':len(traces),
        'seconds':time.monotonic()-start,'stop_reason':'time_budget' if time.monotonic()>=deadline else 'operation_budget',
        'traces':traces,'heuristic_scores':[x[0] for x in selected]}
