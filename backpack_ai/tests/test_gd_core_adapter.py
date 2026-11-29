import unittest
from engine.data import load_characters, load_items
from backpack_ai.board import to_engine_lineup
from backpack_ai.snapshots import decode_entries
from backpack_ai.cli import _maps
from simulator.gd_core_engine import GDCoreEngine


class GDCoreAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items, cls.characters, cls.mapping = load_items(), load_characters(), _maps()

    def test_official_gem_index_and_empty_socket(self):
        entries = decode_entries([{'gid': 1, 'x': 2, 'y': 2, 'f': 3, 'g': [63, 20]}, {'gid': 11, 'x': 2, 'y': 2}],
                                 self.mapping, self.items)
        self.assertEqual(entries[0]['gems'], [None, 'Flawed Topaz'])
        converted = to_engine_lineup({'items': entries}, character='Ranger', round_no=5)
        self.assertEqual(converted['backpack']['items'][0]['gems'], [None, {'id': 'Flawed Topaz'}])

    def test_invalid_gem_is_explicit_error(self):
        with self.assertRaisesRegex(ValueError, 'gem index'):
            decode_entries([{'gid': 1, 'x': 0, 'y': 0, 'g': [62]}], self.mapping, self.items)

    def test_actual_gem_and_snapshot_stats(self):
        player = to_engine_lineup({'health_override': 85, 'snapshot_stamina': 6,
                                  'base_max_stamina': 5, 'items': [
            {'id': 'Stamina Sack', 'at': [0, 0]},
            {'id': 'Wooden Sword', 'at': [0, 0], 'gems': ['Chipped Ruby']}]},
            character='Ranger', round_no=6, class_modifiers={'stamina': 6})
        opponent = to_engine_lineup({'health_override': 85, 'items': [
            {'id': 'Wooden Sword', 'at': [0, 0]}]}, character='Reaper', round_no=6)
        engine = GDCoreEngine(player, opponent, self.items, self.characters, seed=1)
        self.assertEqual(engine._p.maxHealth, 85)
        self.assertEqual(engine._p.maxStamina, 6)
        self.assertEqual(engine._p.baseMaxStamina, 5)
        gem = engine._p_items[1].gems[0]
        self.assertTrue(gem.isGem())
        self.assertIs(gem.getInventory(), engine._p.inventory)
        engine.run()
        self.assertTrue(engine.fight_ended)

    def test_ring_persistent_effects(self):
        gid = next(k for k, v in self.mapping['index_to_name'].items() if v == 'Magic Ring')
        entries = decode_entries([{'gid': gid, 'x': 0, 'y': 0, 'pd': '>O'}, {'gid': 11, 'x': 0, 'y': 0}],
                                 self.mapping, self.items)
        self.assertEqual(entries[0]['effects'], [{'triggerType': 0, 'stackType': 101},
                                               {'triggerType': 1, 'stackType': 102}])
