"""Run using python -X utf8 -m unittest backpack_v3.buy.test_ranked_integration."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from backpack_v3.buy.buy_model import collate_shop_obs
from backpack_v3.buy.buy_model_v2 import ACT_LIQ_BUY_START
from backpack_v3.buy.eval_ranked import load_policy, BUY_CKPT_DIR, cluster_ci
from backpack_v3.buy.ranked_diagnostics import paired_summary, advance
from backpack_v3.buy.train_ranked import restore_env, env_state, advantage_stats
from backpack_v3.buy.vec_env import LadderOpponentBank, VecReaperShopEnv


class Integration(unittest.TestCase):
    def test_paired_r8(self):
        from backpack_v3.buy.paired_r8 import choice_loss, continuation_rows, legal_choices

        shop = SimpleNamespace(
            offers=[SimpleNamespace(item=k) for k in ("b", "a")],
            catalog=SimpleNamespace(items={k: SimpleNamespace(subclass=k) for k in "ab"}),
        )
        self.assertEqual(legal_choices(shop, np.ones(2), ("a", "b")), [1, 0])
        with self.assertRaises(ValueError):
            legal_choices(shop, np.array([1, 0]), ("a", "b"))
        logits = torch.zeros((2, 3), requires_grad=True)
        slots = torch.tensor([[1, 0], [0, 1]])
        scores = torch.tensor([[2., -1.], [3., 3.]])
        loss = choice_loss(logits, slots, scores)
        loss.backward()
        self.assertLess(logits.grad[0, 1].item(), 0)
        self.assertGreater(logits.grad[0, 0].item(), 0)
        self.assertEqual(logits.grad[0, 2].item(), 0)
        self.assertFalse(logits.grad[1].any())
        self.assertIsNone(choice_loss(logits, slots, scores * 0))
        batch = dict(first_episode=torch.tensor([1, 0, 1, 0]), fw_mask=torch.ones(4),
                     subclass_idx=torch.tensor([0, -1, 1, -1]), global_x=torch.zeros(4, 68))
        self.assertEqual(continuation_rows(batch, 2)["subclass_idx"].tolist(), [0, 1])
        batch["global_x"][0, 38] = 1
        with self.assertRaises(ValueError):
            continuation_rows(batch, 2)
        batch["global_x"][0, 38] = 0
        batch["fw_mask"][0] = 0
        with self.assertRaises(ValueError):
            continuation_rows(batch, 2)

    def test_branch_aggregation(self):
        from backpack_v3.buy.ranked_diagnostics import combine_branches

        def part(seed):
            root = dict(seed=seed, rounds_played=11, results=[True] * 7 + [False] * 4,
                        opponents=list(range(11)), net_rt_cont=-1, survived_18=0, subclass="A")
            return dict(episodes=[root], arms={
                "reference": [root], "free": [root],
                "A": [dict(root, net_rt_cont=-2)], "B": [dict(root, subclass="B")],
                "reference/A": [dict(root, net_rt_cont=-3)],
                "reference/B": [dict(root, subclass="B")],
            })

        pieces = [part(1), part(2)]
        result = combine_branches(pieces, ("A", "B"), 41, True)
        self.assertEqual(result["failed_classes"], ["A"])
        self.assertEqual(result["unchosen"], ["B"])
        self.assertEqual(result["same_class"]["A"]["vs_ref"], 1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            combine_branches([part(1), part(1)], ("A", "B"), 41, True)
        pieces[1]["arms"]["B"][0]["results"] = [False] * 11
        with self.assertRaisesRegex(ValueError, "pre-R8"):
            combine_branches(pieces, ("A", "B"), 41, True)

    @unittest.skipUnless(torch.cuda.is_available(), "GPU placement integration")
    def test_consecutive_bag_overflow(self):
        from backpack_v3.buy.eval_ranked import runtime
        from backpack_v3.legality import verify_board_against_source

        placer = runtime()
        bag = max((s for s in placer.cat.specs if s.is_bag), key=lambda s: s.n_cells)
        count = 63 // bag.n_cells + 3
        source = dict(
            round=13, character="Reaper",
            items=[dict(id=bag.key, instance_id=str(i)) for i in range(count)],
        )
        board = placer.place_batch(
            [source], k_per_state=1, lns_waves=0, do_bag_polish=False
        )[0]["board"]
        self.assertTrue(verify_board_against_source(
            board, source, placer.cat, allow_stored_bags=True
        )[0])
        self.assertCountEqual(
            [x["instance_id"] for x in board["items"] + board["storage"]],
            [x["instance_id"] for x in source["items"]],
        )

    def test_shop_bag_storage(self):
        from backpack_v3.catalog import get_catalog_v3
        from backpack_v3.legality import verify_board_against_source

        cat = get_catalog_v3()
        key = next(k for k in cat.key_to_idx if cat.spec_of(k).is_bag)
        source = {"storage": [{"id": key}]}
        self.assertFalse(verify_board_against_source(source, source, cat)[0])
        self.assertTrue(verify_board_against_source(
            source, source, cat, allow_stored_bags=True
        )[0])
        for invalid in ({}, {"storage": source["storage"] * 2},
                        {"items": [{"id": key, "at": [10, 10]}]}):
            self.assertFalse(verify_board_against_source(
                invalid, source, cat, allow_stored_bags=True
            )[0])

    def test_dev_comparison(self):
        from backpack_v3.buy.compare_ranked import describe
        from backpack_v3.buy.ladder_rules import episode_rating_deltas

        rows = []
        for seed, results in enumerate(
            [[False] * 5, [True] * 10 + [False] * 5, [True] * 18]
        ):
            rows.append(dict(
                seed=seed, results=results, is_immortal=False, was_forced_sub=False,
                subclass="None", craft_req=1, craft_sat=1,
                rounds_played=len(results),
                net_rt_cont=episode_rating_deltas(350, results)["continue_all"],
            ))
        stats = describe(rows)
        self.assertEqual(stats["r9_10"], {"wins": 4, "fights": 4})
        self.assertEqual(stats["craft"], {"requested": 3, "satisfied": 3})
        parts = list(stats["outcomes"].values())
        self.assertEqual([v["n"] for v in parts], [1, 1, 1])
        self.assertAlmostEqual(sum(v["net_contribution"] for v in parts), stats["net"])
        for invalid in (
            [rows[0], rows[0]],
            [dict(rows[0], net_rt_cont=0)],
            [dict(rows[0], was_forced_sub=True)],
            [dict(rows[2], results=[True] * 10, rounds_played=10)],
        ):
            with self.assertRaises(ValueError):
                describe(invalid)

    def test_snapshot(self):
        env = VecReaperShopEnv(1, SimpleNamespace(), None, use_v2_encoder=False)
        env.use_v2_encoder = True
        from backpack_v3.buy.buy_model_v2 import ShopEncoderV2

        env.encoder = ShopEncoderV2("Reaper")
        # At least one script overrides its descriptor. Verify resolution without naming it.
        from backpack_v3.buy.buy_model import get_recipe_index

        defaults = get_recipe_index()[1]
        overrides = [k for k, v in env.encoder.sell_prices.items() if v != defaults[k]]
        self.assertTrue(overrides)
        shop = env.envs[0]
        with shop._rt.active():
            for key in overrides:
                item = shop._rt.item(shop._entry(key))
                self.assertEqual(env.encoder.sell_prices[key], item.getSellPrice())
        a = env.encode_env(0)
        state = env_state(env)
        env.envs[0].reset(seed=23000)
        restore_env(env, state)
        b = env.encode_env(0)
        env.restore_round(0, state["roots"][0], reseed=1234567)
        c = env.encode_env(0)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
            np.testing.assert_array_equal(a[k], c[k])
        self.assertEqual(len(a["action_mask"]), 121)
        net, v2 = load_policy(BUY_CKPT_DIR / "buy_reaper_v2_bc.pt", "cpu")
        self.assertTrue(v2)
        with torch.no_grad():
            logits, _, _, _, z = net(collate_shop_obs([b, c], device="cpu"))
        self.assertEqual(z.shape[0], 2)
        torch.testing.assert_close(logits[0], logits[1])
        slot = next(i for i, o in enumerate(env.envs[0].offers) if o)
        env.cached_liq_plans[0][slot] = ["bad_uid"]
        before = env.envs[0].snapshot()
        with patch.object(env.envs[0], "buy", side_effect=ValueError):
            with self.assertRaises(ValueError):
                env.step_shop_action(0, ACT_LIQ_BUY_START + slot)
        self.assertEqual(env.actions_this_round[0], 0)
        self.assertEqual(env.envs[0].snapshot(), before)

    def test_advantage_groups(self):
        x = torch.zeros(4, 68)
        x[0, 7] = 1
        x[1:, 8] = 1
        batch = dict(
            adv=torch.tensor([10.0, 1.0, -1.0, 2.0]),
            global_x=x,
            subclass_idx=torch.tensor([0, 0, 1, 1]),
            ret=torch.ones(4),
            old_val=torch.zeros(4),
        )
        stats = advantage_stats(batch)
        self.assertEqual(stats["0"]["actions"], 1)
        self.assertEqual(stats["1"]["positive_before"], 0.5)
        self.assertEqual(stats["1"]["positive_after"], 0.0)

    def test_clustered_scores(self):
        self.assertEqual(cluster_ci([0.5, 0.5, 0.5], 4), [0.5, 0.5])
        with self.assertRaises(ValueError):
            cluster_ci([1.0], 3)
        lower, upper = cluster_ci([1.0, -1.0], 3)
        self.assertLess(lower, 0.0)
        self.assertGreater(upper, 0.0)

    def test_dynamic(self):
        self.assertGreater(advance(399, [True] * 18), 400)
        self.assertLess(advance(300, [False] * 5), 300)
        row = dict(seed=1, net_rt_cont=1, survived_18=1)
        scores = paired_summary(
            {
                "reference": [row],
                "free": [row],
                "candidate": [dict(row, net_rt_cont=2)],
            },
            ["candidate"],
            123,
        )
        self.assertEqual(scores["candidate"]["lower"], 1)

    def test_insufficient_bank(self):
        import tempfile
        from pathlib import Path
        import json

        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / "train.json").write_text("{}")
            (directory / "manifest.json").write_text(
                json.dumps(
                    dict(
                        zero_leakage={"dev_test": 0}, splits={"test": {"coverage": {}}}
                    )
                )
            )
            with self.assertRaisesRegex(ValueError, "Insufficient"):
                LadderOpponentBank("test", directory)


if __name__ == "__main__":
    unittest.main()
