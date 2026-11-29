"""Late-game inventory conservation and paired-label regression tests."""
from __future__ import annotations

import random
import unittest

import torch

from backpack_ai.board import validate_layout
from backpack_v2.gems import battle_key, check_gem_inventory, gem_inventory, gem_neighbors, prepare_gem_pool, split_gem_pool
from backpack_v2.late_oracle import directed_cases
from backpack_v2.late_training import _pairs, release_gate
from backpack_v2.semantics import get_catalog
from backpack_v2.surrogate import PlacementValueNet, collate_compiled_boards
from engine.data import load_items


class LatePlacementTests(unittest.TestCase):
    def test_socket_moves_conserve_gems_and_keep_order(self):
        cases = {entry[0]: entry[1] for entry in directed_cases()}
        board = cases["gems-armor-empty-first"]
        source = {**board, "gem_pool": ["Perfect Amethyst"]}
        prepared = prepare_gem_pool(source)
        candidates = list(gem_neighbors(prepared, random.Random(3), get_catalog(), limit=20))
        self.assertTrue({"gem_swap", "gem_attach", "gem_detach", "gem_place"}
                        <= {row["_origin"] for row in candidates})
        for candidate in candidates:
            self.assertNotEqual(battle_key(prepared, get_catalog()), battle_key(candidate, get_catalog()))
            self.assertTrue(validate_layout(candidate["items"], load_items()).valid)
            check_gem_inventory(split_gem_pool(candidate), source)
        armor = next(e for e in board["items"] if e["id"] == "Leather Armor")
        revised = {**board, "items": [{**e, "gems": list(reversed(e["gems"]))} if e is armor else e
                                     for e in board["items"]]}
        self.assertNotEqual(battle_key(board, get_catalog()), battle_key(revised, get_catalog()))
        self.assertEqual(gem_inventory(board), gem_inventory(revised))

    def test_reject_unknown_gems_and_overflow(self):
        with self.assertRaisesRegex(ValueError, "socket array"):
            gem_inventory({"items": [{"id": "Wooden Sword", "gems": [None, "Chipped Topaz"]}]})
        with self.assertRaisesRegex(ValueError, "loose gem"):
            gem_inventory({"items": [], "gem_pool": ["Wooden Sword"]})
        with self.assertRaisesRegex(ValueError, "total gems changed"):
            check_gem_inventory({"items": [], "gem_pool": []}, {"items": [], "gem_pool": ["Chipped Topaz"]})

    def test_host_modes_change_value_features(self):
        cat = get_catalog()
        games = {entry[0]: entry[1] for entry in directed_cases()}
        weapon = cat.compile_board(games["gems-weapon"])
        self.assertGreater(weapon.gem_context[:, 0].sum(), 0)
        self.assertGreater(weapon.gem_context[:, 1].sum(), 0)
        loose = cat.compile_board(games["gems-loose"])
        self.assertGreater(loose.gem_context[:, 2].sum(), 0)
        torch.set_num_threads(1)
        model = PlacementValueNet(cat.n_items, d_model=32, n_layers=1, cnn_ch=16, use_gem_context=True).eval()
        values, *_ = model(collate_compiled_boards([weapon, loose], cat))
        self.assertEqual(values.shape, (2,))
        self.assertTrue(torch.isfinite(values).all().item())

    def test_paired_prefix_and_release_gates(self):
        self.assertEqual(_pairs([1, 0, 1, 1], [1, 0]).tolist(), [0, 0])
        report = {"slices": {"r16_18": {"candidate": {"vs_v3": {"mean": .04, "ci95": [.01, .05]}}},
                             "r13_18": {"candidate": {"vs_v3": {"mean": .03, "ci95": [.01, .04]}}},
                             "r1_12": {"candidate": {"vs_v3": {"mean": .01, "ci95": [-.01, .03]}}}},
                  "r16_18_latency": {"candidate": {"over_30_s": 0}}}
        self.assertTrue(release_gate(report, True, complete=True)["passed"])
        self.assertFalse(release_gate(report, False, complete=True)["passed"])
        self.assertFalse(release_gate(report, True, complete=False)["passed"])
        report["r16_18_latency"]["candidate"]["over_30_s"] = 1
        self.assertFalse(release_gate(report, True, complete=True)["passed"])


if __name__ == "__main__":
    unittest.main()
