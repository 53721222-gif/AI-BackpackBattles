import unittest

from backpack_ai.board import occupied, rotated_cells, to_engine_lineup, validate_layout
from backpack_ai.search import _pack_bags
import random


DB = {
    "Bag": {"category": "bag", "grid": {"collision_cells": [[0, 0], [1, 0]]}},
    "Sword": {"category": "weapon", "grid": {"collision_cells": [[0, 0], [1, 0]]}},
    "Gem": {"category": "gem", "grid": {"collision_cells": [[0, 0]]}},
}


class BoardTests(unittest.TestCase):
    def test_rotation_is_directional(self):
        self.assertEqual(rotated_cells(DB, "Sword", 0), ((0, 0), (1, 0)))
        self.assertEqual(rotated_cells(DB, "Sword", 90), ((0, 0), (0, 1)))
        self.assertNotEqual(occupied(DB, "Sword", 0, 0, 0),
                            occupied(DB, "Sword", 0, 0, 90))

    def test_rejects_board_edge_and_same_layer_overlap(self):
        edge = validate_layout([{"id": "Sword", "at": [6, 8]}], DB)
        self.assertFalse(edge.valid)
        overlap = validate_layout([{"id": "Sword", "at": [0, 0]},
                                   {"id": "Sword", "at": [0, 1]}], DB)
        self.assertFalse(overlap.valid)

    def test_bag_can_support_bound_contents(self):
        valid = validate_layout([{"id": "Bag", "at": [0, 0]},
                                 {"id": "Sword", "at": [0, 0], "in": 0}], DB)
        invalid = validate_layout([{"id": "Bag", "at": [0, 0]},
                                   {"id": "Sword", "at": [0, 1], "in": 0}], DB)
        self.assertTrue(valid.valid, valid.errors)
        self.assertFalse(invalid.valid)

    def test_v4_parent_becomes_nested_v3_contents(self):
        result = to_engine_lineup({"items": [{"id": "Bag", "at": [1, 2]},
                                              {"id": "Sword", "at": [1, 2], "in": 0,
                                               "gems": ["Gem"]}]},
                                  character="Ranger", round_no=3)
        bag = result["backpack"]["items"][0]
        self.assertEqual(bag["contents"][0]["id"], "Sword")
        self.assertEqual(bag["contents"][0]["gems"], [{"id": "Gem"}])

    def test_bag_packing_backtracks_and_reports_impossible(self):
        bags = [(i, {'id':'Bag'}) for i in range(2)]
        packed = _pack_bags(DB, bags, 4, 2, random.Random(1))
        self.assertIsNotNone(packed)
        self.assertFalse((occupied(DB,'Bag',*packed[0]['at'],packed[0]['r']) &
                          occupied(DB,'Bag',*packed[1]['at'],packed[1]['r'])))
        square_db={'Big Bag':{'category':'bag','grid':{'collision_cells':
                    [[0,0],[1,0],[0,1],[1,1]]}}}
        square_bags=[(i,{'id':'Big Bag'}) for i in range(2)]
        impossible = _pack_bags(square_db, square_bags, 3, 3, random.Random(1))
        self.assertIsNone(impossible)


if __name__ == "__main__":
    unittest.main()
