"""Combat-guided search over legal full boards, with a fixed-work experiment mode."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import random
import time

from .board import is_bag, validate_layout
from .budget import battle, confirm, schedule, stats
from .lns import Geometry, _entry, _index_layout, _serialize, improve, neighborhood, repair, shortlist
from .provenance import digest, fingerprints, layout_key, unpositioned
from .semantics import check_snapshot

VERSION = 'round10-board-search-v1'
ARMS = ('a', 'b', 'c')
ROOT_REPAIRS, EXPANSIONS, REPAIRS_PER_EXPANSION = 96, 16, 8
PROBE_FIGHTS, RACE_STAGES, FIGHT_LIMIT = 4, (6, 14, 30), 208


def _indices(positions, mask):
    return {i for i, p in positions.items() if p.mask & mask}


def _known_colors(geo, source, target):
    return tuple(c for c in range(4)
                 if geo.valid_target(source['id'], target['id'], c, target_entry=target) is True)


def cluster_variants(entries, active, geo, rng, deadline):
    """Yield fixed anchor/partner assignments and an optional protected star cell."""
    positions = {i: geo.position(e) for i, e in active.items()}
    bags = [i for i in active if is_bag(geo.db, entries[i]['id'])]
    ordinary = {i: p for i, p in positions.items() if i not in bags}
    support = sum(positions[i].mask for i in bags)
    priority = [geo.importance(e) for e in entries]
    anchors = sorted(
        (i for i in ordinary if geo.db[entries[i]['id']].get('cd') or
         any(ordinary[i].stars)),
        key=lambda i: (-priority[i], i),
    )[:4]
    if not anchors:
        return
    # Seeded rotation of the short list lets repeat expansions try another core.
    core = rng.choice(anchors)
    item, old = entries[core], ordinary[core]
    useful_bags = [positions[i] for i in bags
                   if geo.valid_target(entries[i]['id'], item['id'], bag=True,
                                       target_entry=item) is True]
    empty_colors = [c for c in range(4) if geo.wants_empty(item['id'], c) is True]
    partners = []
    for i, target in enumerate(entries):
        if i == core or i in bags:
            continue
        outgoing = _known_colors(geo, item, target)
        incoming = _known_colors(geo, target, item)
        if outgoing or incoming:
            partners.append((i, outgoing, incoming))
    partners.sort(key=lambda row: (-priority[row[0]], row[0]))
    partners = partners[:4]
    if not (useful_bags or empty_colors or partners):
        return

    def empty_stars(p):
        mask = 0
        for color in empty_colors:
            mask |= p.stars[color]
        return mask & support & ~p.mask

    def positions_on_board(i):
        return [p for p in geo.positions(entries[i]['id']) if not p.mask & ~support]

    core_options = positions_on_board(core)
    rng.shuffle(core_options)
    # Rank by inexpensive constraints first, with several positions per rotation.
    core_options.sort(key=lambda p: (
        -sum(bool(p.mask & b.mask) for b in useful_bags),
        -(empty_stars(p).bit_count()), len(_indices(ordinary, p.mask) - {core}),
        abs(p.row-old.row) + abs(p.col-old.col)))
    per_rotation = Counter()
    partner_options = {i: positions_on_board(i) for i, _, _ in partners}
    ranked = []
    occupied = sum(q.mask for q in ordinary.values())
    for p in core_options:
        if time.monotonic() >= deadline:
            break
        if per_rotation[p.rotation] == 5:
            continue
        per_rotation[p.rotation] += 1
        matches = []
        for i, outgoing, incoming in partners:
            viable = []
            for q in partner_options[i]:
                if q.mask & p.mask:
                    continue
                links = sum(bool(p.stars[c] & q.mask) for c in outgoing)
                links += sum(bool(q.stars[c] & p.mask) for c in incoming)
                if links:
                    blockers = _indices(ordinary, q.mask | p.mask) - {i, core}
                    viable.append((links, len(blockers), q))
            viable.sort(key=lambda row: (-row[0], row[1]))
            matches.extend((i, q, links) for links, _, q in viable[:2])

        # Pair candidates also try a second compatible partner. Existing
        # placements outside the released set remain fixed.
        for first in [*matches, None]:
            group = {core: p}
            links = 0
            if first is not None:
                i, q, links = first
                group[i] = q
                for j, r, extra in matches:
                    if j != i and not r.mask & q.mask:
                        group[j] = r
                        links += extra
                        break
            used = sum(q.mask for q in group.values())
            empty = empty_stars(p) & ~used
            # Keep one actual supported star cell open through the refill.
            existing_empty = empty & ~occupied
            options = existing_empty or empty
            reserve = options & -options
            released = set(group) | _indices(ordinary, used | reserve)
            if len(released) > 6:
                continue
            bag_hits = sum(bool(p.mask & b.mask) for b in useful_bags)
            if not (links or bag_hits or reserve):
                continue
            if not reserve and all(ordinary.get(i) == q for i, q in group.items()) and released == set(group):
                continue
            score = 2 * links + bag_hits + bool(reserve) - .35 * (len(released) - len(group))
            ranked.append((score, group, released, reserve))
    ranked.sort(key=lambda row: -row[0])
    seen = set()
    for _, group, released, reserve in ranked:
        key = tuple(sorted((i, p.row, p.col, p.rotation) for i, p in group.items())), reserve
        if key in seen:
            continue
        seen.add(key)
        fixed = {i: e for i, e in active.items() if i not in released}
        fixed.update({i: _entry(entries[i], p) for i, p in group.items()})
        yield fixed, (), reserve, {'kind': 'cluster_link', 'core': core,
                                  'released': sorted(released), 'locked': sorted(group),
                                  'reserved_empty': reserve}


@dataclass
class Node:
    key: str
    score: float
    depth: int = 0
    visits: int = 0
    total: float = 0.
    attempts: int = 0
    children: list[Node] = field(default_factory=list)

    def uct(self, parent_visits):
        if not self.visits:
            return self.score + 1.
        return self.total / self.visits + .5 * math.sqrt(math.log1p(parent_visits) / self.visits)


def _path(roots, tree):
    """Select an expandable path. Both controllers share the depth limit."""
    if not tree:
        candidates = [[r] for r in roots if r.attempts < 4]
        candidates += [[r, c] for r in roots for c in r.children if c.attempts < 4]
        return max(candidates, key=lambda p: (p[-1].score, -p[-1].attempts), default=[])
    eligible = [r for r in roots if r.attempts < 4 or any(c.attempts < 4 for c in r.children)]
    if not eligible:
        return []
    parent = max(eligible, key=lambda r: r.uct(sum(n.visits for n in roots)))
    children = [c for c in parent.children if c.attempts < 4]
    width = min(4, 1 + math.isqrt(max(0, parent.visits - 1)))
    if parent.attempts < 4 and (len(parent.children) < width or not children):
        return [parent]
    return [parent, max(children, key=lambda c: c.uct(parent.visits))]


class SearchCombat:
    """Completed individual battles are cached; only complete groups are ranked."""

    def __init__(self, db, chars, batch_fn=None, battle_fn=battle, limit=FIGHT_LIMIT):
        self.db, self.chars, self.batch_fn, self.battle_fn = db, chars, batch_fn, battle_fn
        self.cache = {}
        self.calls = Counter()
        self.completed = Counter()
        self.partial = Counter()
        self.hits = 0
        self.limit = limit

    def play(self, jobs, phase, deadline):
        keys = [(layout_key(board), seed) for board, _, seed in jobs]
        if time.monotonic() >= deadline:
            return None
        missing = {}
        for key, job in zip(keys, jobs):
            if key in self.cache:
                self.hits += 1
            else:
                missing[key] = job
        scheduled = [(*job, deadline) for job in missing.values()]
        if self.calls.total() + len(scheduled) > self.limit:
            raise AssertionError('combat budget exceeded')
        if self.batch_fn and scheduled:
            self.calls[phase] += len(scheduled)
            answers = self.batch_fn(scheduled)
        else:
            answers = []
            for board, opponent, seed, limit in scheduled:
                if time.monotonic() >= limit:
                    break
                self.calls[phase] += 1
                try:
                    answers.append(self.battle_fn(board, opponent, self.db, self.chars, seed, limit))
                except TimeoutError:
                    break
        for key, answer in zip(missing, answers):
            if answer is not None:
                self.cache[key] = answer[0]
                self.completed[phase] += 1
        if any(key not in self.cache for key in keys):
            self.partial[phase] += sum(key in self.cache for key in keys)
            return None
        return [self.cache[key] for key in keys]


def _race(candidates, pool, combat, seed, deadline):
    plan = schedule(pool, RACE_STAGES[-1], seed)
    live = list(candidates)
    outcomes = {layout_key(x): [] for x in live}
    completed_stage = 0
    for target in RACE_STAGES:
        first = len(outcomes[layout_key(live[0])])
        for opponent, battle_seed in plan[first:target]:
            result = combat.play([(board, opponent, battle_seed) for board in live], 'race', deadline)
            if result is None:
                return max(live, key=lambda b: sum(outcomes[layout_key(b)])), outcomes, completed_stage
            for board, win in zip(live, result):
                outcomes[layout_key(board)].append(win)
        live.sort(key=lambda b: -sum(outcomes[layout_key(b)]))
        completed_stage = target
        live = live[:(len(live) + 1) // 2]
    return live[0], outcomes, completed_stage


def _expand(state, parent, geo, rng, deadline, use_cluster, score_action, known):
    entries = state['items']
    active, _ = _index_layout(entries, parent)
    counts = Counter()
    legacy_modes = ['move', 'swap', 'cluster', 'bag', 'storage']
    rng.shuffle(legacy_modes)
    variants = []
    if use_cluster:
        cluster_rng = random.Random()
        cluster_rng.setstate(rng.getstate())
        variants.extend(list(cluster_variants(entries, active, geo, cluster_rng, deadline))[:4])
    for mode in legacy_modes:
        for kind, fixed, forced, _ in neighborhood(entries, parent, geo, rng, mode=mode):
            variants.append((fixed, forced, 0, {'kind': kind,
                             'released': sorted(i for i in active if fixed.get(i) != active[i])}))
    if score_action is not None:
        variants.sort(key=lambda row: -score_action(entries, row[3]))
    for fixed, forced, reserve, action in variants[:REPAIRS_PER_EXPANSION]:
        if time.monotonic() >= deadline:
            break
        counts[action['kind']] += 1
        packed = repair(entries, geo, rng, deadline, fixed=fixed, force_storage=forced,
                        reserved_empty=reserve)
        if packed is None:
            counts['failed'] += 1
            continue
        if reserve and any(geo.position(e).mask & reserve for e in packed[0].values()
                           if not is_bag(geo.db, e['id'])):
            raise AssertionError('refill occupied a protected star cell')
        layout = _serialize(state, entries, *packed, VERSION)
        check_snapshot(layout, state, geo.db, geo.required)
        if not validate_layout(layout['items'], geo.db).valid:
            raise AssertionError('invalid expanded layout')
        key = layout_key(layout)
        if key in known:
            counts['duplicate'] += 1
            if key == layout_key(parent):
                continue
        return layout, action, counts
    return None, None, counts


def initial_candidates(state, geo, policy, seed, deadline, repair_limit=ROOT_REPAIRS):
    used = 0
    def counted(*args, **kwargs):
        nonlocal used
        if used >= repair_limit:
            return None
        used += 1
        return repair(*args, **kwargs)
    candidates, report = improve(
        state, geo.db, geo.runtime, seed=seed, count=16,
        seconds=(max(.001, deadline-time.monotonic()) if math.isfinite(deadline) else 3600),
        max_operations=repair_limit,
        policy=policy, repair_fn=counted)
    roots = [candidates[i] for i in shortlist(candidates, geo, 8, seed+103)]
    return roots, {'repair_calls': used, 'legal_candidates': report['legal_candidates']}


def search_boards(state, geo, chars, pool, roots, *, arm, seed, start,
                  seconds=None, batch_fn=None, score_action=None, trace=False,
                  battle_fn=battle, expansion_limit=EXPANSIONS):
    if arm not in ARMS:
        raise ValueError(f'unknown Round 10 arm {arm!r}')
    if not roots:
        raise ValueError('no legal initial board')
    search_end = start + seconds*.65 if seconds is not None else math.inf
    race_end = start + seconds*.90 if seconds is not None else math.inf
    combat = SearchCombat(geo.db, chars, batch_fn, battle_fn,
                          limit=FIGHT_LIMIT+(expansion_limit-EXPANSIONS)*PROBE_FIGHTS)
    probe = schedule(pool, PROBE_FIGHTS, seed+3000017)
    boards = {layout_key(b): b for b in roots}
    root_results = []
    # All roots in a probe round face the same opponent and RNG seed.
    for opponent, battle_seed in probe:
        result = combat.play([(b, opponent, battle_seed) for b in roots], 'roots', search_end)
        if result is None:
            break
        root_results.append(result)
    evidence = {layout_key(b): [r[i] for r in root_results] for i, b in enumerate(roots)}
    root_keys = tuple(evidence)
    nodes = [Node(key, sum(wins)/len(wins) if wins else 0.) for key, wins in evidence.items()]
    attempts, edges = Counter(), set()
    history = []
    expansions = 0
    for step in range(expansion_limit):
        if len(root_results) < PROBE_FIGHTS or time.monotonic() >= search_end:
            break
        path = _path(nodes, arm == 'c')
        if not path:
            break
        parent = path[-1]
        parent.attempts += 1
        expansions += 1
        rng = random.Random(digest([seed, parent.key, parent.attempts]))
        action_prior = score_action if (step + 1) % 4 else None
        child, action, work = _expand(state, boards[parent.key], geo, rng, search_end,
                                      arm != 'a' and parent.attempts % 2 == 1, action_prior, boards)
        attempts.update(work)
        if child is None:
            continue
        key = layout_key(child)
        if key in {n.key for n in path} or (parent.key, key) in edges:
            continue
        wins = combat.play([(child, o, s) for o, s in probe], 'expansion', search_end)
        if wins is None:
            break
        edges.add((parent.key, key))
        boards.setdefault(key, child)
        evidence[key] = wins
        score = sum(wins)/len(wins)
        node = Node(key, score, parent.depth+1, visits=1, total=score)
        if node.depth < 2:
            parent.children.append(node)
        for ancestor in path:
            ancestor.visits += 1
            ancestor.total += score
        if trace:
            history.append({'parent': boards[parent.key], 'child': child, 'action': action,
                            'probe_outcomes': wins, 'depth': node.depth})

    ranked = sorted(boards, key=lambda key: -(sum(evidence[key])/max(1, len(evidence[key]))))
    # Four-fight probes create many ties. Preserve the best root and up to
    # two generated boards so the race can resolve these with fresh samples.
    incumbent = max(nodes, key=lambda n: n.score).key
    reserved = {incumbent}
    reserved.update([key for key in ranked if key not in root_keys][:2])
    for key in ranked:
        if len(reserved) == 8:
            break
        reserved.add(key)
    finalists = [boards[key] for key in ranked if key in reserved]
    winner, final_outcomes, stage = _race(finalists, pool, combat, seed, race_end)
    return winner, {
        'arm': arm, 'generator': VERSION, 'expansions': expansions,
        'expansion_repair_calls': sum(v for k, v in attempts.items() if k not in ('failed', 'duplicate')),
        'repairs_by_type': dict(attempts), 'legal_candidates': len(boards),
        'combat_calls': combat.calls.total(), 'combat_calls_by_phase': dict(combat.calls),
        'completed_by_phase': dict(combat.completed), 'partial_by_phase': dict(combat.partial),
        'combat_cache_hits': combat.hits, 'completed_stage': stage,
        'root_keys': list(root_keys), 'winner_key': layout_key(winner),
        'shortlist': [{'layout': b, **stats(final_outcomes[layout_key(b)])} for b in finalists],
        'stop_reason': 'time_budget' if time.monotonic() >= search_end else 'fixed_budget',
        **({'trace': history, 'inventory': state['items']} if trace else {}),
    }


def solve(payload, db, chars, *, arm, checkpoint, opponents, seed=647, seconds=30.,
          combat_workers=1, split_digest=None, fights=64, score_action=None, trace=False,
          teacher=False):
    """Experimental CLI path with the same inventory and layout formats as LNS."""
    import torch
    from simulator.gd_core_engine import runtime_data
    from .budget import CombatPool
    from .inference import validate_request
    from .repair_policy import PolicyAdapter

    start = time.monotonic()
    if not checkpoint or not opponents:
        raise ValueError('Round 10 search requires a policy checkpoint and opponents')
    if not math.isfinite(seconds) or seconds <= 0 or combat_workers < 1 or fights < 1:
        raise ValueError('positive solve time, worker count and confirmation count required')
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
    roots, root_report = initial_candidates(state, geo, policy, seed, start+seconds*.25,
                                            repair_limit=ROOT_REPAIRS*(4 if teacher else 1))
    worker_pool = CombatPool(combat_workers) if combat_workers > 1 else None
    try:
        batch_fn = worker_pool.batch if worker_pool else None
        layout, report = search_boards(state, geo, chars, pool, roots, arm=arm, seed=seed,
                                      start=start, seconds=seconds, batch_fn=batch_fn,
                                      score_action=score_action, trace=trace,
                                      expansion_limit=EXPANSIONS*(4 if teacher else 1))
        independent = confirm(layout, pool, db, chars, seed=seed+1000003, fights=fights,
                              deadline=start+seconds, batch_fn=batch_fn)
    finally:
        if worker_pool:
            worker_pool.close()
    report.update(initial=root_report, elapsed_seconds=time.monotonic()-start,
                  cold_start=True, time_budget_seconds=seconds, combat_workers=combat_workers)
    import hashlib
    from pathlib import Path
    return {'status': 'ok', 'game_version': '1.1.9', 'board': [7, 9], 'layout': layout['items'],
            'storage': layout['storage'], 'evaluation': independent, 'search': report,
            'fingerprints': {**fingerprints(), 'split': policy.split_digest,
                             'policy': hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()},
            'notice': None if independent['fights'] else '未完成独立战斗确认'}
