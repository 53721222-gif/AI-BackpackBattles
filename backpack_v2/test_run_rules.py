"""Tests of actual run objectives and absorbing life/round boundaries."""
from dataclasses import replace
import math
import unittest

from backpack_v2.run_rules import RunProgress, RunRules, settle_battle, terminal_score


def play(results, rules=RunRules()):
    state = RunProgress()
    rewards, events = [], []
    for won in results:
        state, reward, emitted = settle_battle(state, won, rules=rules)
        rewards.append(reward)
        events.extend(emitted)
    return state, rewards, events


class RunRuleChecks(unittest.TestCase):
    def test_five_losses_end_before_round_six(self):
        state, rewards, events = play([False] * 5)
        self.assertEqual((state.round, state.rounds_played, state.hearts, state.wins), (5, 5, 0, 0))
        self.assertEqual(state.termination_reason, 'zero_hearts')
        self.assertEqual(sum(rewards), 0)
        self.assertNotIn('subclass_round_heart', events)
        with self.assertRaisesRegex(ValueError, 'ended'):
            settle_battle(state, True)

    def test_last_heart_loss_in_round_seven_cannot_be_revived(self):
        state, _, events = play([False] * 4 + [True] * 2 + [False])
        self.assertTrue(state.terminated)
        self.assertEqual((state.round, state.hearts), (7, 0))
        self.assertFalse(state.subclass_heart_granted)
        self.assertNotIn('subclass_round_heart', events)

    def test_alive_on_entering_eight_gets_exactly_one_heart(self):
        state, _, events = play([False] * 4 + [True] * 3)
        self.assertEqual((state.round, state.hearts), (8, 2))
        self.assertEqual(events.count('subclass_round_heart'), 1)
        state, _, emitted = settle_battle(state, True)
        self.assertEqual(state.hearts, 2)
        self.assertNotIn('subclass_round_heart', emitted)

    def test_heals_are_capped_at_original_maximum(self):
        state, _, events = play([True] * 10)
        self.assertEqual(state.hearts, 5)
        self.assertEqual(events.count('subclass_round_heart'), 1)
        self.assertEqual(events.count('survival_entered'), 1)
        self.assertTrue(state.survival)

    def test_tenth_win_heals_once_and_death_still_applies_in_survival(self):
        # Four early losses, R8 heal, fifth loss, tenth win at R15.
        history = [False] * 4 + [True] * 3 + [False] + [True] * 7
        state, _, events = play(history)
        self.assertEqual((state.round, state.wins, state.hearts), (16, 10, 2))
        self.assertEqual(events.count('survival_entered'), 1)
        state, _, _ = settle_battle(state, False)
        state, _, _ = settle_battle(state, False)
        self.assertEqual((state.rounds_played, state.wins, state.hearts), (17, 10, 0))
        self.assertTrue(state.terminated)

    def test_eighteen_wins_stop_without_creating_round_nineteen(self):
        state, rewards, _ = play([True] * 18)
        self.assertEqual((state.round, state.rounds_played, state.wins), (18, 18, 18))
        self.assertEqual(state.termination_reason, 'round_limit')
        self.assertEqual(sum(rewards), 18)
        with self.assertRaises(ValueError):
            settle_battle(state, True)

    def test_no_immortality_profile_or_large_bonus(self):
        for kwargs in ({'initial_hearts': 999}, {'max_rounds': 100}, {'clear_bonus': 1},
                       {'clear_bonus': math.nan}, {'clear_bonus': -.01}):
            with self.assertRaises(ValueError):
                RunRules(**kwargs)

    def test_core_observation_contains_all_economic_tradeoff_fields(self):
        state = RunProgress(round=8, wins=4, losses=3, hearts=3, gold=7)
        self.assertEqual({k: state.observation()[k] for k in ('round', 'wins', 'hearts', 'gold')},
                         {'round': 8, 'wins': 4, 'hearts': 3, 'gold': 7})

    def test_gold_and_remaining_hearts_do_not_replace_actual_wins(self):
        state = RunProgress(wins=4, hearts=1, gold=0)
        self.assertEqual(terminal_score(state), terminal_score(replace(state, hearts=5, gold=999)))
        self.assertGreater(terminal_score(replace(state, wins=5)), terminal_score(state))

    def test_optional_bonus_is_once_only_and_telescopes(self):
        rules = RunRules(clear_bonus=.05)
        state, rewards, _ = play([True] * 18, rules)
        self.assertAlmostEqual(sum(rewards), 18.05)
        self.assertAlmostEqual(sum(rewards), terminal_score(state, rules))
        self.assertAlmostEqual(rewards[9], 1.05)
        self.assertTrue(all(r == 1 for i, r in enumerate(rewards) if i != 9))

    def test_all_reachable_states_have_correct_reward_and_absorbing_limits(self):
        pending = {RunProgress()}
        seen, terminals = set(), set()
        while pending:
            state = pending.pop()
            if state in seen:
                continue
            seen.add(state)
            self.assertTrue(0 < state.hearts <= 5)
            for won in (False, True):
                after, reward, _ = settle_battle(state, won)
                self.assertEqual(reward, int(won))
                self.assertEqual(after.wins, state.wins + int(won))
                self.assertEqual(after.rounds_played, after.wins + after.losses)
                self.assertLessEqual(after.rounds_played, 18)
                if after.terminated:
                    self.assertTrue(after.hearts == 0 or after.rounds_played == 18)
                    with self.assertRaises(ValueError):
                        settle_battle(after, True)
                    terminals.add(after)
                else:
                    self.assertEqual(after.round, after.rounds_played + 1)
                    pending.add(after)
        self.assertGreater(len(seen), 50)
        self.assertGreater(len(terminals), 10)

    def test_incomplete_or_inconsistent_results_are_rejected(self):
        for won in (None, 1, 'win'):
            with self.assertRaises(ValueError):
                settle_battle(RunProgress(), won)
        for state in (RunProgress(hearts=0), RunProgress(round=0), RunProgress(wins=1)):
            with self.assertRaises(ValueError):
                settle_battle(state, True)


if __name__ == '__main__':
    unittest.main()
