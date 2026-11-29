import math
import random
import time
import unittest
from unittest.mock import patch

from backpack_ai.lns import Geometry, repair
from backpack_ai.round10_search import FIGHT_LIMIT, SearchCombat, search_boards
from backpack_ai.round10_training import paired_preference
from engine.data import load_items
from simulator.gd_core_engine import runtime_data


class Round10Tests(unittest.TestCase):
    def test_reserved_supported_cell_survives_refill(self):
        geo = Geometry(load_items(), runtime_data())
        entries = [{'id': 'Leather Bag'}, {'id': 'Carrot'}, {'id': 'Carrot'}]
        fixed = {0: {'id': 'Leather Bag', 'at': [0, 0], 'r': 0}}
        support = geo.position(fixed[0]).mask
        reserve = support & -support
        active, stored = repair(entries, geo, random.Random(4), math.inf,
                                fixed=fixed, reserved_empty=reserve)
        self.assertEqual(len(stored), 1)
        self.assertEqual(len(active), 2)
        for i in active.keys() - {0}:
            self.assertFalse(geo.position(active[i]).mask & reserve)
        self.assertIsNone(repair(entries, geo, random.Random(4), math.inf,
                                 fixed=fixed, reserved_empty=1 << 62))

    def test_tree_uses_second_level_and_stays_within_battle_cap(self):
        class GeometryStub:
            db = {}

        def board(i):
            return {'items': [{'id': 'Carrot', 'at': [i, 0]}], 'storage': []}

        def fight(layout, opponent, db, chars, seed, deadline):
            return int(layout['items'][0]['at'][0] >= 5), {}

        for arm in ('a', 'b', 'c'):
            counter = iter(range(8, 24))
            def expand(*args):
                return board(next(counter)), {'kind': 'move'}, {'move': 1}
            with patch('backpack_ai.round10_search._expand', side_effect=expand):
                _, result = search_boards({'items': []}, GeometryStub(), {},
                                          [{'character': 'Ranger'}], [board(i) for i in range(8)],
                                          arm=arm, seed=17, start=time.monotonic(),
                                          trace=True, battle_fn=fight)
            self.assertEqual(result['combat_calls'], FIGHT_LIMIT)
            self.assertEqual(result['completed_stage'], 30)
            self.assertIn(2, [row['depth'] for row in result['trace']])
            self.assertLessEqual(max(row['depth'] for row in result['trace']), 2)

    def test_new_boards_enter_race_when_probes_all_tie(self):
        class GeometryStub:
            db = {}

        def board(i):
            return {'items': [{'id': 'Carrot', 'at': [i, 0]}]}

        counter = iter(range(8, 24))
        def expand(*args):
            return board(next(counter)), {'kind': 'move'}, {'move': 1}
        with patch('backpack_ai.round10_search._expand', side_effect=expand):
            _, result = search_boards({'items': []}, GeometryStub(), {},
                                      [{'character': 'Ranger'}], [board(i) for i in range(8)],
                                      arm='b', seed=17, start=time.monotonic(),
                                      battle_fn=lambda *args: (0, {}))
        finalists = [r['layout']['items'][0]['at'][0] for r in result['shortlist']]
        self.assertIn(0, finalists)
        self.assertEqual(sum(i >= 8 for i in finalists), 2)

    def test_partial_battle_round_produces_no_comparison_and_reuses_work(self):
        boards = [{'items': [{'id': 'Carrot', 'at': [i, 0]}]} for i in (0, 1)]
        calls = 0
        def fight(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise TimeoutError()
            return 1, {}
        evaluator = SearchCombat({}, {}, battle_fn=fight)
        jobs = [(b, {'character': 'Ranger'}, 1) for b in boards]
        self.assertIsNone(evaluator.play(jobs, 'test', math.inf))
        self.assertEqual(evaluator.partial['test'], 1)
        self.assertEqual(evaluator.play(jobs, 'test', math.inf), [1, 1])
        self.assertEqual(calls, 3)

    def test_action_preferences_require_complete_independent_evidence(self):
        parent = [0] * 64
        self.assertEqual(paired_preference(parent, [1] * 63), 0)
        self.assertEqual(paired_preference(parent, [1] * 5 + [0] * 59), 0)
        self.assertEqual(paired_preference(parent, [1] * 6 + [0] * 58), 1)
        self.assertEqual(paired_preference([1] * 6 + [0] * 58, parent), -1)
