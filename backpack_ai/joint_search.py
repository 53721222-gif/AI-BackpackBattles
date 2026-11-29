"""Experimental cold search with joint bag/item neighborhoods and combat selection."""
from __future__ import annotations

from collections import Counter
import math
import random
import time

from .board import is_bag, validate_layout
from .budget import CombatPool, joint_battle, race
from .inference import validate_request
from .lns import (
    CHARGE_PATHS, Geometry, _entry, _quarter_turn, _serialize, improve, repair,
)
from .provenance import digest, fingerprints, layout_key, unpositioned
from .semantics import check_snapshot


FAMILIES = ('bag', 'path', 'empty', 'translate', 'storage', 'random')
VERSION = 'joint-layout-v1'


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def charge_cells(geo, name, position):
    frame = geo.runtime['items'][name]['rot'][str(position.rotation)].get('charge_frame') or (0, 0)
    for path in CHARGE_PATHS.get(name, ()):
        for distance, (x, y) in enumerate(path, 1):
            dx, dy = _quarter_turn(x, y, position.rotation)
            row = position.row + dy - frame[1]
            col = position.col + dx - frame[0]
            if 0 <= row < 7 and 0 <= col < 9:
                yield row * 9 + col, distance


def neighborhood(entries, active, geo, rng, family):
    bags = [i for i, e in enumerate(entries) if is_bag(geo.db, e['id'])]
    items = [i for i in range(len(entries)) if i not in bags]
    positions = {i: geo.position(entry) for i, entry in active.items()}
    if family == 'path':
        anchors = [i for i in items if entries[i]['id'] in CHARGE_PATHS
                   or 'card' in geo.db[entries[i]['id']].get('types', [])
                   or entries[i]['id'] == 'Deck of Cards'
                   or 'Potion' in geo.db[entries[i]['id']].get('behavior', {}).get('extends_chain', [])]
    elif family == 'empty':
        anchors = [i for i in items if geo.wants_empty(entries[i]['id'])]
    else:
        anchors = items
    core = rng.choice(anchors or items or bags)
    pivot = positions.get(core)
    if family == 'random' or pivot is None:
        rng.shuffle(bags)
        rng.shuffle(items)
    else:
        def proximity(index):
            other = positions.get(index)
            if other is None:
                return 100, rng.random()
            return abs(other.row - pivot.row) + abs(other.col - pivot.col), rng.random()

        bags.sort(key=proximity)
        if family == 'bag':
            bags.sort(key=lambda i: not (positions[i].mask & pivot.mask))
        items.sort(key=proximity)
        items = [core] + [i for i in items if i != core] if core in items else items
        if family == 'path':
            nearby = items[:4]
            items = nearby + [i for i in anchors if i not in nearby] + [
                i for i in items if i not in nearby and i not in anchors]
        elif family == 'storage':
            items = [i for i in items if i not in active] + [i for i in items if i in active]
    released_bags = set(bags[:rng.randint(1, 4)])
    released_items = set(items[:rng.randint(4, 12)])
    freed_support = 0
    for i in released_bags:
        freed_support |= positions[i].mask
    released_items.update(i for i in items if i in positions and positions[i].mask & freed_support)
    return released_bags | released_items, core


def index_candidate(entries, layout):
    indices = layout.get('active_instances')
    if indices is None:
        indices = []
        next_index = 0
        for item in layout['items']:
            original = unpositioned(item)
            while next_index < len(entries) and entries[next_index] != original:
                next_index += 1
            if next_index == len(entries):
                raise ValueError('active layout changed the input instance order')
            indices.append(next_index)
            next_index += 1
    if (len(indices) != len(layout['items']) or indices != sorted(set(indices))
            or any(not 0 <= i < len(entries) or entries[i] != unpositioned(item)
                   for i, item in zip(indices, layout['items']))):
        raise ValueError('invalid instance binding in joint candidate')
    return dict(zip(indices, layout['items']))


def serialize_candidate(state, entries, active, storage, method, family):
    layout = _serialize(state, entries, active, storage, method)
    layout['active_instances'] = sorted(active)
    layout['proposal_family'] = family
    return layout


def joint_repair(state, entries, active, released, geo, rng, deadline, *,
                 family='random', core=None, enumerate_limit=1, deterministic_limit=None):
    """Solve placements in a neighborhood. Unknown and infeasible both keep the incumbent."""
    from ortools.sat.python import cp_model

    if time.monotonic() >= deadline:
        return [], {'status': 'deadline', 'branches': 0, 'deterministic_time': 0.0}
    model = cp_model.CpModel()
    bag = [is_bag(geo.db, entry['id']) for entry in entries]
    fixed = {i: entry for i, entry in active.items() if i not in released}
    fixed_bags = fixed_items = 0
    for i, entry in fixed.items():
        if bag[i]:
            fixed_bags |= geo.position(entry).mask
        else:
            fixed_items |= geo.position(entry).mask

    options = {}
    potential_support = fixed_bags
    for i in sorted(released, key=lambda i: (not bag[i], i)):
        occupied_layer = fixed_bags if bag[i] else fixed_items
        options[i] = [
            pos for pos in geo.positions(entries[i]['id'])
            if not pos.mask & occupied_layer and (bag[i] or pos.mask & ~potential_support == 0)
        ]
        if bag[i]:
            for pos in options[i]:
                potential_support |= pos.mask
        if not options[i] and entries[i]['id'] in geo.required:
            return [], {'status': 'infeasible_domain', 'branches': 0, 'deterministic_time': 0.0}

    variables = {}
    layer = [[[] for _ in range(63)] for _ in range(2)]
    objective = []
    for i, candidates in options.items():
        name = entries[i]['id']
        choices = []
        active_value = 0 if bag[i] else int(12 * geo.importance(entries[i]))
        for j, pos in enumerate(candidates):
            var = model.new_bool_var(f'p_{i}_{j}')
            choices.append(var)
            for cell in bits(pos.mask):
                layer[0 if bag[i] else 1][cell].append(var)
            if family != 'enumerate':
                value = active_value + rng.randrange(9)
                objective.append(value * var)
        variables[i] = choices
        if name in geo.required:
            model.add_exactly_one(choices)
        else:
            model.add_at_most_one(choices)
            if family == 'storage' and i == core and core in active:
                model.add(sum(choices) == 0)
        if time.monotonic() >= deadline:
            return [], {'status': 'build_deadline', 'branches': 0, 'deterministic_time': 0.0}

    support = [int(bool(fixed_bags & (1 << cell))) + sum(layer[0][cell]) for cell in range(63)]
    filled = [int(bool(fixed_items & (1 << cell))) + sum(layer[1][cell]) for cell in range(63)]
    for supported, used in zip(support, filled):
        model.add(supported <= 1)
        model.add(used <= supported)

    if family in ('bag', 'path', 'empty') and core is not None:
        # Limit conjunctions to the core's plausible anchors. The other anchors
        # remain in the feasible domain and may win the full combat comparison.
        core_options = list(zip(options.get(core, []), variables.get(core, [])))
        rng.shuffle(core_options)
        core_options = core_options[:20]
        name = entries[core]['id']
        for pos, placed in core_options:
            if time.monotonic() >= deadline:
                break
            if family == 'empty':
                contacts = {cell: 1 for cell in bits(pos.stars[0])}
            elif family == 'path' and name in CHARGE_PATHS:
                contacts = dict(charge_cells(geo, name, pos))
            elif family == 'path':
                contacts = {cell: 1 for cell in bits(pos.stars[0])}
            else:
                contacts = {}
            if family == 'empty':
                for cell in contacts:
                    bonus = model.new_bool_var('')
                    model.add(bonus <= placed)
                    model.add(bonus <= support[cell] - filled[cell])
                    objective.append(22 * bonus)
                continue
            for i, target_positions in options.items():
                if i == core or (family == 'bag') != bag[i]:
                    continue
                target = entries[i]
                if family == 'bag':
                    allowed = geo.valid_target(target['id'], name, bag=True, target_entry=entries[core])
                elif name in CHARGE_PATHS:
                    allowed = (geo.db[target['id']].get('cd') or target['id'] in CHARGE_PATHS
                               or geo.valid_target(name, target['id'], target_entry=target))
                else:
                    allowed = geo.valid_target(name, target['id'], target_entry=target)
                if not allowed:
                    continue
                overlaps = []
                for target_pos, var in zip(target_positions, variables[i]):
                    if family == 'bag':
                        hit = target_pos.mask & pos.mask
                    else:
                        hit = any(target_pos.mask & (1 << cell) for cell in contacts)
                    if hit:
                        overlaps.append(var)
                if overlaps:
                    bonus = model.new_bool_var('')
                    model.add(bonus <= placed)
                    model.add(bonus <= sum(overlaps))
                    objective.append((42 if family == 'bag' else 35) * bonus)

    if family == 'translate' and active:
        dr, dc = rng.choice(((0, 1), (0, -1), (1, 0), (-1, 0)))
        for i in released & active.keys():
            old = geo.position(active[i])
            for pos, var in zip(options[i], variables[i]):
                translated = (pos.row, pos.col, pos.rotation) == (old.row + dr, old.col + dc, old.rotation)
                rotated = (pos.row, pos.col, pos.rotation) == (old.row, old.col, (old.rotation + 180) % 360)
                if translated or rotated:
                    objective.append(40 * var)

    current = []
    for i, candidates in options.items():
        position = geo.position(active[i]) if i in active else None
        for pos, var in zip(candidates, variables[i]):
            matches = pos == position
            if matches:
                current.append(var)
            if family != 'enumerate':
                model.add_hint(var, int(matches))
        if position is None:
            current.append(1 - sum(variables[i]))
    if active and family != 'enumerate':
        model.add(sum(current) <= len(released) - 1)
    if objective:
        model.maximize(sum(objective))

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return [], {'status': 'build_deadline', 'branches': 0, 'deterministic_time': 0.0}
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = rng.randrange(2**31)
    solver.parameters.max_time_in_seconds = remaining
    if deterministic_limit is not None:
        solver.parameters.max_deterministic_time = deterministic_limit

    def serialize(value):
        answer = dict(fixed)
        for i, candidates in options.items():
            for pos, var in zip(candidates, variables[i]):
                if value(var):
                    answer[i] = _entry(entries[i], pos)
                    break
        storage = {i: entry for i, entry in enumerate(entries) if i not in answer}
        layout = serialize_candidate(state, entries, answer, storage, 'joint_cpsat', family)
        check_snapshot(layout, state, geo.db, geo.required)
        if not validate_layout(layout['items'], geo.db).valid:
            raise AssertionError('CP-SAT returned illegal geometry')
        return layout

    layouts = []
    if family == 'enumerate':
        class Collector(cp_model.CpSolverSolutionCallback):
            def on_solution_callback(self):
                layouts.append(serialize(self.value))
                if len(layouts) >= enumerate_limit:
                    self.stop_search()

        solver.parameters.enumerate_all_solutions = True
        status = solver.solve(model, Collector())
    else:
        status = solver.solve(model)
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            layouts.append(serialize(solver.value))
    return layouts, {
        'status': solver.status_name(status),
        'branches': solver.num_branches,
        'deterministic_time': solver.response_proto.deterministic_time,
    }


def short_list(candidates, incumbent, geo, count, rng, rank=None):
    selected = {}
    if incumbent is not None:
        selected[layout_key(incumbent)] = incumbent
    unique = {layout_key(board): board for board in candidates}
    if not unique:
        return list(selected.values())
    ranked = sorted(unique.values(), key=geo.score, reverse=True)
    baseline = next((board for board in ranked if board.get('method') not in ('joint_cpsat', 'joint_quick')), None)
    if baseline is not None and len(selected) < count:
        selected.setdefault(layout_key(baseline), baseline)
    if rank is not None:
        scores = rank(ranked)
        ranked = [board for _, board in sorted(zip(scores, ranked), key=lambda pair: -pair[0])]
    by_family = {}
    for board in ranked:
        by_family.setdefault(board.get('proposal_family'), board)
    priorities = ranked[:2]
    if len(ranked) > 2 and count >= 5:
        priorities.append(rng.choice(ranked[2:]))
    priorities.extend(by_family.values())
    for board in priorities + ranked:
        if len(selected) >= count:
            break
        selected.setdefault(layout_key(board), board)
    return list(selected.values())


class SearchSession:
    """Keep the incumbent and work accounting across the 1/5/30-minute cuts."""

    def __init__(self, payload, db, chars, runtime, opponents, *, seed, checkpoint=None,
                 mode='joint-deep', initial=None, batch_fn=None, ranker=None, proposal=None):
        self.entries = [unpositioned(e) for e in validate_request(payload, db, runtime)]
        self.state = {key: value for key, value in payload.items() if key not in ('items', 'storage', 'human_reference')}
        self.state['items'] = self.entries
        self.db, self.chars, self.runtime = db, chars, runtime
        self.geo = Geometry(db, runtime)
        self.opponents = opponents
        self.seed, self.rng, self.mode = seed, random.Random(seed), mode
        self.batch_fn, self.rank, self.proposal = batch_fn, ranker, proposal
        self.policy = None
        self.checkpoint = checkpoint
        if checkpoint:
            import torch
            torch.set_num_threads(1)
            from .repair_policy import PolicyAdapter
            self.policy = PolicyAdapter(checkpoint, db, runtime, self.state)
        self.incumbent = initial
        self.candidates = {}
        self.elapsed = 0.0
        self.work = Counter()
        self.races = []
        self.first = None
        if initial is not None:
            self.remember(initial)

    def remember(self, board):
        self.candidates.setdefault(layout_key(board), board)
        if len(self.candidates) > 384:
            first_key = next(iter(self.candidates))
            self.candidates.pop(first_key)

    def construct(self, deadline, operations):
        self.work['construction_calls'] += 1
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return []
        try:
            boards, details = improve(
                self.state, self.db, self.runtime, seed=self.rng.randrange(2**31),
                count=8, seconds=remaining, max_operations=operations, policy=self.policy,
            )
        except ValueError as exc:
            if '搜索预算内未找到' not in str(exc):
                raise
            return []
        self.work['lns_operations'] += details['operations']
        self.work['lns_legal_candidates'] += details['legal_candidates']
        return boards

    def quick_repair(self, active, released, core, family, deadline):
        fixed = {i: item for i, item in active.items() if i not in released}
        stored = set(range(len(self.entries))) - active.keys() - released
        if family == 'storage' and core in active and self.entries[core]['id'] not in self.geo.required:
            stored.add(core)
        reserved = 0
        if family == 'empty' and core in active:
            support = 0
            for item in active.values():
                if is_bag(self.db, item['id']):
                    support |= self.geo.position(item).mask
            fixed[core] = active[core]
            reserved = self.geo.position(active[core]).stars[0] & support
            for i, item in fixed.items():
                if not is_bag(self.db, item['id']):
                    reserved &= ~self.geo.position(item).mask
        result = repair(self.entries, self.geo, self.rng, deadline, fixed=fixed,
                        guided=family != 'random', force_storage=stored, reserved_empty=reserved)
        self.work['lightweight_repairs'] += 1
        if result is None:
            return []
        board = serialize_candidate(self.state, self.entries, *result, 'joint_quick', family)
        check_snapshot(board, self.state, self.db, self.geo.required)
        if not validate_layout(board['items'], self.db).valid:
            raise AssertionError('joint quick repair produced illegal geometry')
        return [board]

    def compete(self, boards, deadline, width, stages):
        finalists = short_list(boards, self.incumbent, self.geo, width, self.rng, self.rank)
        if not finalists:
            return
        if self.incumbent is None:
            self.incumbent = finalists[0]
        if not self.opponents:
            self.incumbent = max(finalists, key=self.geo.score)
            return
        if len(finalists) < 2 or time.monotonic() >= deadline:
            return
        winner, evidence = race(
            finalists, self.opponents, self.db, self.chars, seed=self.rng.randrange(2**31),
            deadline=deadline, stages=stages, batch_fn=self.batch_fn, battle_fn=joint_battle,
        )
        self.work['search_fights'] += evidence['combat_calls']
        self.work['discarded_fights'] += evidence['discarded_partial_round_fights']
        self.races.append({key: evidence[key] for key in (
            'completed_stage', 'combat_calls', 'stop_reason', 'schedule_digest',
        )})
        if evidence['completed_stage']:
            # Incomplete stages may have a paired prefix. Keep the selection
            # supported by the last fully completed stage.
            stage = evidence['completed_stage']
            live = list(evidence['results'])
            for target in stages:
                if target > stage:
                    break
                live.sort(key=lambda row: -sum(row['outcomes'][:target]))
                live = live[:max(1, (len(live) + 1) // 2)] if target != stages[-1] else live[:1]
            self.incumbent = live[0]['layout'] if stage != stages[-1] else winner

    def advance(self, total_seconds, *, max_repairs=None):
        if not math.isfinite(total_seconds) or total_seconds <= self.elapsed:
            raise ValueError('search cut must increase the cumulative time budget')
        start = time.monotonic()
        # The operation-count profile uses a generous watchdog. Its CP-SAT
        # effort and combat rounds are fixed independently of CPU contention.
        deadline = start + (600 if max_repairs is not None else total_seconds - self.elapsed)
        online = self.mode == 'joint-online'
        pending = []
        if self.incumbent is None:
            initial_cut = deadline if max_repairs is not None else min(deadline, start + min(3.0, total_seconds * .45))
            initial = self.construct(initial_cut, 32)
            if not initial and online and deadline > time.monotonic():
                policy, self.policy = self.policy, None
                try:
                    initial = self.construct(min(deadline, time.monotonic() + 3.0), 128)
                finally:
                    self.policy = policy
            if not initial and not online and deadline > time.monotonic():
                initial, info = joint_repair(
                    self.state, self.entries, {}, set(range(len(self.entries))),
                    self.geo, self.rng, min(deadline, time.monotonic() + 2.0),
                )
                self.work['cpsat_branches'] += info['branches']
            for board in initial:
                self.remember(board)
            if not initial:
                raise ValueError('no verified legal starting layout within the budget')
            self.incumbent = max(initial, key=self.geo.score)
            self.first = self.incumbent
            pending.extend(initial)

        attempts = 0
        generation_cut = (min(deadline, start + min(11.0, total_seconds * .45))
                          if online and max_repairs is None else deadline)
        limit = min(max_repairs, 96) if max_repairs is not None and online else max_repairs
        if limit is None and online:
            limit = 96
        while time.monotonic() < generation_cut and (limit is None or attempts < limit):
            parent = layout_key(self.incumbent)
            if self.mode == 'round6-restarts':
                from .inference import solve_lns
                remaining = generation_cut - time.monotonic()
                if remaining < 7.0:
                    break
                seconds = min(25.0, remaining * .83)
                try:
                    result = solve_lns(
                        self.state, self.db, self.chars, policy_checkpoint=self.checkpoint,
                        opponents=self.opponents, seed=self.rng.randrange(2**31), seconds=seconds,
                        fights=64, independent_confirmation=False, battle_fn=joint_battle,
                        ops_budget=64 if max_repairs is not None else None,
                    )
                except ValueError as exc:
                    if 'time budget exhausted loading models' not in str(exc) and '搜索预算内未找到' not in str(exc):
                        raise
                    self.work['restart_budget_exhausted'] += 1
                    break
                board = {**self.state, 'items': result['layout'], 'storage': result['storage'],
                         'method': 'round6_restart', 'proposal_family': 'round6'}
                boards = [board]
                self.work['lns_operations'] += result['search']['operations']
                self.work['construction_calls'] += 1
                selection = result['search']['selection']
                if selection:
                    self.work['search_fights'] += selection['combat_calls']
                    self.work['discarded_fights'] += selection['discarded_partial_round_fights']
                duel_cut = deadline if max_repairs is not None else min(deadline, time.monotonic() + 5)
                self.compete(boards, duel_cut, 2, (6, 16, 64))
            elif not online and attempts % 8 == 7:
                boards = self.construct(generation_cut if max_repairs is not None else min(generation_cut, time.monotonic() + 2.5), 48)
            else:
                family = FAMILIES[attempts % len(FAMILIES)]
                if self.proposal and attempts % 3 != 0:
                    family = self.proposal(self.incumbent)
                active = index_candidate(self.entries, self.incumbent)
                released, core = neighborhood(self.entries, active, self.geo, self.rng, family)
                repair_cut = (generation_cut if max_repairs is not None
                              else min(generation_cut, time.monotonic() + (.16 if online else .75)))
                if online:
                    boards = self.quick_repair(active, released, core, family, repair_cut)
                else:
                    boards, info = joint_repair(
                        self.state, self.entries, active, released, self.geo, self.rng, repair_cut,
                        family=family, core=core,
                        deterministic_limit=.15 if max_repairs is not None else None,
                    )
                    self.work['cpsat_calls'] += 1
                    self.work['cpsat_branches'] += info['branches']
                    self.work['cpsat_deterministic_time'] += info['deterministic_time']
                    self.work[f'cpsat_{info["status"]}'] += 1
                self.work[f'family_{family}'] += len(boards)
            attempts += 1
            for board in boards:
                board.setdefault('search_parent', parent)
                self.remember(board)
            if self.mode != 'round6-restarts':
                pending.extend(boards)
            if not online and len(pending) >= 7:
                duel_cut = deadline if max_repairs is not None else min(deadline, time.monotonic() + 15)
                self.compete(pending, duel_cut, 8, (6, 16, 64))
                pending.clear()
        self.compete(pending, deadline, 8, (6, 16, 64))
        self.elapsed += time.monotonic() - start
        check_snapshot(self.incumbent, self.state, self.db, self.geo.required)
        if not validate_layout(self.incumbent['items'], self.db).valid:
            raise AssertionError('invalid selected board')
        return self.incumbent

    def search_stats(self, budget):
        return {
            'generator': VERSION, 'mode': self.mode, 'cold_start': self.first is not None,
            'time_budget_seconds': budget, 'elapsed_seconds': self.elapsed,
            'stop_reason': 'time_budget' if self.elapsed >= budget else 'generation_budget',
            'work': dict(self.work), 'archived_candidates': len(self.candidates),
            'last_race': self.races[-1] if self.races else None,
            'complete_races': sum(bool(row['completed_stage']) for row in self.races),
        }


def solve(payload, db, chars, *, checkpoint=None, opponents=None, seed=1, seconds=30,
          combat_workers=1, mode='joint-online', ranker=None, proposal=None):
    from simulator.gd_core_engine import runtime_data

    if mode not in ('joint-online', 'joint-deep'):
        raise ValueError('invalid joint solve mode')
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('joint solve requires a positive time budget')
    if combat_workers < 1:
        raise ValueError('combat workers must be positive')
    start = time.monotonic()
    if opponents is not None:
        opponents = [
            row for row in opponents
            if row['round'] == payload['round']
            and row.get('game_version', '1.1.9') == '1.1.9'
            and (not payload.get('run') or row.get('run') != payload['run'])
            and (not payload.get('group') or row.get('group') != payload['group'])
        ]
        if not opponents:
            raise ValueError('no independent round-matched search opponents')
    worker = CombatPool(combat_workers, native_order=True) if opponents and combat_workers > 1 else None
    try:
        session = SearchSession(
            payload, db, chars, runtime_data(), opponents, seed=seed, checkpoint=checkpoint,
            mode=mode, batch_fn=worker.batch if worker else None, ranker=ranker, proposal=proposal,
        )
        # Leave time for auditing, output, and pool teardown.
        budget = seconds - (time.monotonic() - start) - min(1.0, seconds * .05)
        winner = session.advance(budget)
    finally:
        if worker:
            worker.close()
    return {
        'status': 'ok', 'game_version': '1.1.9', 'board': [7, 9],
        'layout': winner['items'], 'storage': winner.get('storage', []), 'evaluation': None,
        'search': {**session.search_stats(budget), 'requested_seconds': seconds,
                   'elapsed_seconds': time.monotonic() - start},
        'fingerprints': {**fingerprints(), 'joint_search': digest(VERSION)},
        'notice': '独立战斗复核由评测器运行',
    }
