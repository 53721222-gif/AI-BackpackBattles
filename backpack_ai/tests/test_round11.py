import math
import random
import unittest

from backpack_ai.board import validate_layout
from backpack_ai.budget import race
from backpack_ai.lns import Geometry, repair
from backpack_ai.round11 import (Region, _card_chain_length, bag_assignments, card_assignments,
                                charge_mask, margin_rank)
from backpack_ai.provenance import inventory, unpositioned
from engine.data import load_items
from simulator.gd_core_engine import runtime_data


class Round11Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = load_items()
        cls.geo = Geometry(cls.db, runtime_data())

    def region(self, entries):
        self.assertTrue(validate_layout(entries, self.db).valid)
        return Region([unpositioned(e) for e in entries], {'items': entries}, self.geo)

    def test_supported_multi_item_bag_assignment_refills_without_losing_items(self):
        entries = [
            {'id': 'Fanny Pack', 'at': [0,0], 'r': 0},
            {'id': 'Fanny Pack', 'at': [1,0], 'r': 0},
            {'id': 'Leather Bag', 'at': [0,2], 'r': 0},
            {'id': 'Wooden Sword', 'at': [0,2], 'r': 0, 'gems': ['Chipped Ruby', None]},
            {'id': 'Wooden Sword', 'at': [0,3], 'r': 0},
            {'id': 'Carrot', 'at': [0,0], 'r': 0},
        ]
        region = self.region(entries)
        fixed, reserved, released = next(bag_assignments(region, math.inf))
        self.assertTrue({3,4} <= set(released))
        packed, stored = repair(region.entries, self.geo, random.Random(1), math.inf,
                                fixed=fixed, reserved_empty=reserved)
        board = list(packed.values())
        self.assertTrue(validate_layout(board, self.db).valid)
        self.assertEqual(inventory(entries), inventory(board+list(stored.values())))
        target = sum(p.mask for p in region.bags.values() if p.row < 2 and p.col == 0)
        self.assertTrue(all(self.geo.position(packed[i]).mask & target for i in (3,4)))

    def test_deck_repair_locks_an_actual_directed_chain(self):
        bags = [{'id': 'Leather Bag', 'at': [r,c], 'r': 0} for r in (0,2,4) for c in (0,2)]
        entries = bags+[
            {'id': 'Deck of Cards', 'at': [4,0], 'r': 0},
            {'id': 'The Lovers', 'at': [0,2], 'r': 0},
            {'id': 'Ace of Spades', 'at': [2,2], 'r': 0},
            {'id': 'Carrot', 'at': [3,0], 'r': 0},
        ]
        region = self.region(entries)
        self.assertEqual(_card_chain_length(region, 6, region.objects), 0)
        fixed, reserve, _ = next(card_assignments(region, math.inf))
        active, stored = repair(region.entries, self.geo, random.Random(1), math.inf,
                                fixed=fixed, reserved_empty=reserve)
        out = list(active.values())
        self.assertTrue(validate_layout(out, self.db).valid)
        self.assertEqual(inventory(out+list(stored.values())), inventory(entries))
        final = {i: self.geo.position(e) for i,e in active.items() if i not in region.bags}
        self.assertEqual(_card_chain_length(region, 6, final), 2)

    def test_charge_uses_rotated_paths_and_board_support(self):
        bags = [{'id': 'Leather Bag', 'at': [r,c], 'r': 0}
                for r in (0,2,4) for c in (0,2,4,6)]
        region = self.region(bags+[{'id':'Battery','at':[2,2],'r':0}])
        idx = len(bags)
        # The runtime offset gives the 0-degree Battery a northbound path.
        north = charge_mask(region, idx, region.objects[idx])
        p90 = self.geo.position({'id':'Battery','at':[2,2],'r':90})
        east = charge_mask(region, idx, p90)
        self.assertEqual(north, (1<<2)|(1<<11))
        self.assertEqual(east, sum(1<<(18+c) for c in range(3,7)))

    def test_margin_changes_equal_win_ranking_but_partial_round_cannot_change_winner(self):
        layouts = [{'items': [], 'method': 'a'}, {'items': [], 'method': 'b'}]
        pool = [{'character': 'Ranger'}]
        def battle_fn(board, opponent, db, chars, seed, deadline):
            if seed == 2 and board['method'] == 'b':
                raise TimeoutError()
            return 1, {'margin': .9 if seed == 2 else .1 if board['method']=='a' else .4}
        a, _ = race(layouts, pool, {}, {}, stages=(2,), battle_fn=battle_fn)
        b, report = race(layouts, pool, {}, {}, stages=(2,), battle_fn=battle_fn, ranker=margin_rank)
        self.assertEqual(a['method'], 'a')
        self.assertEqual(b['method'], 'b')
        self.assertEqual(report['discarded_partial_round_fights'], 1)
        self.assertEqual([r['fights'] for r in report['results']], [1,1])
