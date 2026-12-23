"""Regression tests for the 1.1.10 ranked rules, no GPU required."""

import random
import unittest
from collections import Counter
from types import SimpleNamespace

from backpack_ai.snapshots import CLASS_NAMES
from backpack_v2.run_rules import RunProgress, settle_battle
from backpack_v3.buy.ladder_rules import (
    AuthenticMatchmaker,
    episode_rating_deltas,
    match_score,
    rating_change,
)


class RankedTests(unittest.TestCase):
    def test_rating(self):
        self.assertAlmostEqual(rating_change(350, 9, 5, 0, False, False), -0.57456)
        self.assertAlmostEqual(rating_change(350, 10, 4, 2, False, False), 5.0904)
        self.assertAlmostEqual(rating_change(399, 10, 4, 2, False, False), 11.8556)
        self.assertAlmostEqual(rating_change(400, 10, 4, 2, False, False), 3.8304)
        self.assertAlmostEqual(rating_change(400, 0, 5, 0, False, False), -7.8624)

    def test_trajectory(self):
        rng = random.Random(43)
        for results in [
            [True] * 18,
            [False] * 5,
            [True] * 10 + [False] * 5,
            [True] * 2 + [False] * 5,
            [True] * 3 + [False] * 4 + [True] * 9 + [False] * 3,
            *[[rng.random() < 0.61 for _ in range(18)] for _ in range(300)],
        ]:
            p = RunProgress()
            stop = None
            for won in results:
                p, _, _ = settle_battle(p, won)
                if p.wins == 10 and stop is None:
                    stop = rating_change(
                        350, 10, p.losses, p.hearts, False, p.losses == 0
                    )
                if p.terminated:
                    break
            self.assertTrue(p.terminated)
            expected = rating_change(
                350,
                p.wins,
                p.losses,
                p.hearts,
                p.survival,
                all(results[:10]) and len(results) >= 10,
            )
            scores = episode_rating_deltas(350, results[: p.rounds_played])
            self.assertAlmostEqual(scores["continue_all"], expected)
            self.assertAlmostEqual(
                scores["stop_at_10"], expected if stop is None else stop
            )
            self.assertEqual(scores["survived_18"], p.hearts > 0)

    def test_matching(self):
        a, b = CLASS_NAMES[:2]
        o = dict(rating=350, prior_wins=10, character=a, opponent_name_key="x")
        self.assertEqual(match_score(o, 350, 10), 1000)
        o["prior_wins"] = 9
        for age, penalty in [
            (1, 1111),
            (4, 1108),
            (5, 138),
            (12, 131),
            (13, 0.2),
            (22, 0.2),
            (23, 0.1),
            (32, 0.1),
            (33, 0),
        ]:
            self.assertAlmostEqual(
                match_score(o, 350, 9, encounters={"x": age}), penalty
            )
        c = Counter(dict.fromkeys(CLASS_NAMES, 0))
        c[a] = 2
        self.assertAlmostEqual(match_score(o, 350, 9, c, [a, a]), 22.3)
        self.assertAlmostEqual(
            match_score(dict(o, character=b), 350, 9, c, [a, a]), -0.1
        )
        self.assertAlmostEqual(match_score(o, 199, 8), 22.151)

    def test_cache_restriction(self):
        rows = {
            i: [
                dict(rating=350, prior_wins=0, character=CLASS_NAMES[0], run=x)
                for x in ("a", "b")
            ]
            for i in (1, 2)
        }
        mm = AuthenticMatchmaker(SimpleNamespace(opps={"d": rows}, complete_runs=True))
        result = mm.sample_matched(
            cur_rating=350,
            player_wins=0,
            round_num=2,
            k=3,
            rng=random.Random(7),
            cache_keys=["a"],
        )
        self.assertEqual([x["run"] for x in result], ["a"] * 3)

    def test_same_round_only(self):
        a = dict(rating=350, prior_wins=10, character=CLASS_NAMES[0], run="a")
        b = dict(a, run="b", prior_wins=9)
        mm = AuthenticMatchmaker(SimpleNamespace(opps={"diamond": {13: [a, b]}}))
        kw = dict(cur_rating=350, player_wins=10, k=1, rng=random.Random(7))
        self.assertEqual(mm.sample_matched(round_num=13, **kw), [b])
        with self.assertRaises(ValueError):
            mm.sample_matched(round_num=14, **kw)


if __name__ == "__main__":
    unittest.main()
