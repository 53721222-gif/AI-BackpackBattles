from __future__ import annotations

import random
import time
import unittest

from backpack_ai.joint_benchmark import compare, evidence
from backpack_ai.joint_data import audit_members, decode_history_round
from backpack_ai.joint_search import joint_repair
from backpack_ai.lns import Geometry
from backpack_ai.provenance import layout_key
from engine.data import load_items
from simulator.gd_core_engine import runtime_data


class JointRebuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = load_items()
        cls.geo = Geometry(cls.db, runtime_data())

    def test_small_neighborhood_matches_exhaustive_geometry(self):
        entries = [{'id': 'Leather Bag'}, {'id': 'Carrot'}]
        state = {'items': entries}
        fixed = {0: {**entries[0], 'at': [0, 0], 'r': 0}}
        bag_mask = self.geo.position(fixed[0]).mask
        wanted = {(pos.row, pos.col, pos.rotation) for pos in self.geo.positions('Carrot')
                  if pos.mask & ~bag_mask == 0}
        wanted.add(None)
        layouts, info = joint_repair(state, entries, fixed, {1}, self.geo, random.Random(3),
                                     time.monotonic() + 5, family='enumerate', enumerate_limit=100)
        actual = {(*board['items'][1]['at'], board['items'][1]['r']) if len(board['items']) > 1 else None
                  for board in layouts}
        self.assertEqual(info['status'], 'OPTIMAL')
        self.assertEqual(actual, wanted)
        self.assertEqual(len(layouts), len(wanted))

    def test_joint_solver_moves_bag_and_keeps_bound_item(self):
        entries = [{'id': 'Leather Bag'}, {'id': 'Wooden Sword', 'gems': ['Chipped Ruby']}]
        fixed = {0: {**entries[0], 'at': [0, 0], 'r': 0},
                 1: {**entries[1], 'at': [0, 0], 'r': 0}}
        layouts, _ = joint_repair({'items': entries}, entries, fixed, {0, 1}, self.geo, random.Random(8),
                                  time.monotonic() + 5)
        self.assertTrue(layouts)
        board = layouts[0]
        self.assertNotEqual(layout_key(board), layout_key({'items': list(fixed.values())}))
        self.assertEqual(board['items'][1]['gems'], ['Chipped Ruby'])

    def test_history_decoder_keeps_empty_socket_and_persistent_data(self):
        index = {'index_to_name': {'0': 'Magic Ring', '1': 'Bag'},
                 'num_sockets': {'Magic Ring': 2}, 'total_items': 2, 'total_num_gems_ceil': 4,
                 'empty_socket_id': 3, 'gem_order': ['Ruby', 'Emerald']}
        parts = ('0000011001', '0000000101', '0', '0010', '0001', '01',
                 '1', '11', '00', '000001101001', '1', '0000', '0000', '00')
        bits = ''.join(parts)
        bits += '0' * (-len(bits) % 6)
        raw = ''.join(chr(62 + int(bits[i:i + 6], 2)) for i in range(0, len(bits), 6))
        rd = decode_history_round(raw, index, {'Magic Ring': 12})
        self.assertEqual((rd['health'], rd['stamina']), (25, 5))
        self.assertEqual(rd['items'], [{'gid': 0, 'x': 2, 'y': 1, 'f': 1, 'g': [3, 0], 'pd': '?g'},
                                      {'gid': 1, 'x': 0, 'y': 0, 'f': 0}])

    def test_opponent_group_leakage_rejected(self):
        one = {'split': 'test', 'group': 'same', 'items': []}
        with self.assertRaisesRegex(ValueError, 'group crosses panels'):
            audit_members({'inventories-test': [one], 'search-test': [{**one, 'round': 1}]})

    def test_retry_replays_identical_pair_and_checks_confirmation_digest(self):
        calls = []
        def battle(_a, opponent, _db, _chars, seed):
            calls.append((opponent['name'], seed))
            if len(calls) == 1:
                raise TimeoutError('transient')
            return 1, {}

        layout = {'items': []}
        result = evidence(layout, [({'name': 'other'}, 17)], {}, {}, battle_fn=battle)
        self.assertTrue(result['complete'])
        self.assertEqual(calls, [('other', 17), ('other', 17)])
        self.assertEqual(result['outcomes'], [1])
        with self.assertRaisesRegex(ValueError, 'unpaired'):
            compare([{'group': 'run', 'methods': {'a': {'confirmation': result},
                     'b': {'confirmation': {**result, 'schedule_digest': 'other'}}}}], 'a', 'b')


if __name__ == '__main__':
    unittest.main()
