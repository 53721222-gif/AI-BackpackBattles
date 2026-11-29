"""Regression checks for passive candidate auditing and exam isolation."""
import random
import unittest
from unittest.mock import patch

from backpack_v2.candidate_audit import CandidateAudit
from backpack_v2.gems import gem_inventory
from backpack_v2.late_oracle import _board
from backpack_v2.lns import solve_board_lns
from backpack_v2.stage0_benchmark import cold_exam, check_rules
from backpack_v2.stage0_diagnose import event_probe


class StageZeroChecks(unittest.TestCase):
    def test_cold_exam_removes_answers_and_preserves_instances(self):
        source = _board([("Wooden Sword", 0, 0, ["Chipped Topaz"]), ("Garlic", 1, 1)])
        source["storage"] = [{"id": "Banana", "gems": [], "effects": []}]
        before = repr(source)
        cold = cold_exam(source)
        self.assertEqual(gem_inventory(source), gem_inventory(cold))
        self.assertFalse(cold["storage"])
        self.assertTrue(all("at" not in e and "r" not in e and not e["gems"] for e in cold["items"]))
        self.assertEqual(cold["gem_pool"], ["Chipped Topaz"])
        self.assertEqual(repr(source), before)
        random.Random(4).shuffle(source["items"])
        self.assertEqual(cold, cold_exam(source))

    def test_chain_cannot_be_faked_by_storing_unconnected_cards(self):
        board = _board([("Deck of Cards", 4, 0), ("The Lovers", 2, 0), ("Ace of Spades", 0, 0)])
        rules = [dict(kind="all_cards", src="Deck of Cards", minimum=1)]
        self.assertTrue(check_rules(board, rules)["passed"])
        board["storage"] = [{"id": "The Fool", "gems": []}]
        self.assertFalse(check_rules(board, rules)["passed"])

    def test_observer_does_not_change_fixed_workload_search(self):
        board = _board([("Wooden Sword", 0, 0), ("Garlic", 1, 1), ("Banana", 2, 2)])
        state = cold_exam(board)
        audit = CandidateAudit()
        # Freeze wall-clock decisions: both arms do exactly the same finite work.
        # Real geometry, constructors, native battles, filtering and racing still run.
        options = dict(time_budget_s=5, n_init_seeds=2, keep_init=3, lns_pool_size=2,
                       lns_eval_top=2, stage_fights=(2, 3, 4), n_threads=2, seed=581)
        with patch("time.monotonic", return_value=0.0):
            disabled = solve_board_lns(state, [board], **options)
            enabled = solve_board_lns(state, [board], candidate_audit=audit, **options)
        self.assertEqual(disabled, enabled)
        exported = audit.export()
        self.assertEqual(exported["candidates"][exported["winner_id"]]["status"], "returned")
        self.assertTrue(any(r["status"] == "static_screen_rejected" for r in audit.rows))
        self.assertTrue(any(r["eval_count"] > 0 for r in audit.rows))
        self.assertTrue(any(r["evaluation_history"] for r in audit.rows))

    def test_lamp_periodic_activation_is_not_a_wish(self):
        board = _board([("Wooden Sword", 0, 0), ("Djinn Lamp", 0, 3)])
        probe = event_probe(board, board, 119, horizon=8)
        self.assertGreater(probe["counts"].get("Djinn Lamp/Activation", 0), 0)
        self.assertEqual(probe["counts"].get("Djinn Lamp/DamageBuff", 0), 0)


if __name__ == "__main__":
    unittest.main()
