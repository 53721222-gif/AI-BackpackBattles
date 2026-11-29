"""Shop-core integration tests, not a full special-item parity certificate."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backpack_v2.board_ops import is_valid_layout_fast
from backpack_v2.gems import gem_inventory
from backpack_v2.late_oracle import _board
from backpack_v2.shop_env import ShopEnv, UnsupportedShopMechanic


def battle(env, won):
    env.end_shop()
    return env.settle(won)


class ShopCoreChecks(unittest.TestCase):
    def test_original_start_and_mandatory_policy_inputs(self):
        env = ShopEnv()
        obs = env.observe()
        self.assertEqual(obs['policy_scalar_schema'], ['round', 'wins', 'hearts', 'gold'])
        self.assertEqual(obs['policy_scalars'], [1, 0, 5, 13])
        self.assertEqual(env.base_health, 25)
        self.assertTrue(is_valid_layout_fast(env.items, []))
        self.assertEqual(obs['objective']['metric'], 'actual_total_wins')
        self.assertEqual(obs['objective']['discount'], 1)

    def test_no_economy_or_actions_after_death(self):
        env = ShopEnv()
        for _ in range(5):
            battle(env, False)
        ended = deepcopy(env.observe())
        ledger = deepcopy(env.ledger)
        self.assertEqual((ended['round'], ended['hearts'], ended['gold']), (5, 0, 62))
        for action in (lambda: env.buy(0), lambda: env.sell('items', 0), env.reroll,
                       env.end_shop, lambda: env.lock(0), lambda: env.settle(True),
                       lambda: env.adopt_layout(ended['inventory']),
                       lambda: env.fight_against(ended['inventory'])):
            with self.assertRaises(ValueError):
                action()
            self.assertEqual(env.observe(), ended)
            self.assertEqual(env.ledger, ledger)

    def test_round_seven_death_precedes_income_and_heal(self):
        env = ShopEnv()
        for won in [False] * 4 + [True] * 2:
            battle(env, won)
        gold_before = env.progress.gold
        battle(env, False)
        self.assertEqual(env.progress.hearts, 0)
        self.assertEqual(env.progress.round, 7)
        self.assertEqual(env.progress.gold, gold_before)
        self.assertFalse(env.progress.subclass_heart_granted)

    def test_eight_heal_cannot_be_farmed_by_refreshing_or_skipping_subclass(self):
        env = ShopEnv()
        for won in [False] * 4 + [True] * 3:
            battle(env, won)
        self.assertEqual((env.progress.round, env.progress.hearts, env.special), (8, 2, 'subclass'))
        env.reroll()
        env.reroll()
        self.assertEqual(env.progress.hearts, 2)
        self.assertIsNone(env.special)

    def test_no_round_nineteen_income_or_shop(self):
        env = ShopEnv()
        for _ in range(17):
            battle(env, True)
        gold_before = env.progress.gold
        rounds_before = env.rolls
        obs, reward, done = battle(env, True)
        self.assertTrue(done)
        self.assertEqual((obs['round'], obs['wins'], obs['hearts']), (18, 18, 5))
        self.assertEqual(env.progress.gold, gold_before)
        self.assertEqual(env.rolls, rounds_before)
        self.assertEqual(sum(env.rewards), env.score())
        self.assertEqual(reward, 1)

    def test_income_is_once_per_entered_round(self):
        env = ShopEnv()
        expected = 13
        for rnd in range(2, 19):
            obs, _, done = battle(env, True)
            expected += env.catalog.income[rnd - 1] + (10 if rnd == 8 else 0) + (5 if rnd in (3, 10) else 0)
            self.assertFalse(done)
            self.assertEqual(obs['gold'], expected)
            # Reading observations must not grant any gold.
            self.assertEqual(env.observe()['gold'], expected)

    def test_reroll_price_and_locked_sale_are_preserved(self):
        env = ShopEnv(seed=1)
        env.progress = replace(env.progress, gold=100)
        index = next(i for i, offer in enumerate(env.offers) if offer.sale)
        env.lock(index)
        locked = deepcopy(env.offers[index])
        before = env.progress.gold
        for _ in range(5):
            env.reroll()
            self.assertEqual(env.offers[index], locked)
        self.assertEqual(before - env.progress.gold, 6)
        battle(env, True)
        self.assertEqual(env.offers[index], locked)

    def test_buy_and_sell_conserve_gold_and_do_not_refill_slot(self):
        env = ShopEnv(seed=2)
        index = min(range(5), key=lambda i: env.offers[i].price)
        offer = deepcopy(env.offers[index])
        before = env.progress.gold
        bought = env.buy(index)
        self.assertEqual(env.progress.gold, before - offer.price)
        self.assertIsNone(env.offers[index])
        self.assertIn(bought, env.storage)
        env.sell('storage', len(env.storage) - 1)
        expected_sell = (env.catalog.items[bought['id']].price + 1) // 2
        self.assertEqual(env.progress.gold, before - offer.price + expected_sell)
        self.assertEqual(sum(e.get('gold_delta', 0) for e in env.ledger), env.progress.gold - 13)

    def test_failed_action_is_atomic_including_rng(self):
        env = ShopEnv()
        before, rng = env.observe(), env.rng.getstate()
        with patch.object(env, '_roll', side_effect=ValueError('controlled roll failure')):
            with self.assertRaisesRegex(ValueError, 'controlled'):
                env.reroll()
        self.assertEqual(env.observe(), before)
        self.assertEqual(env.rng.getstate(), rng)

    def test_only_equipped_income_produces_and_new_purchase_is_not_retroactive(self):
        env = ShopEnv()
        fixture = _board([('Piggybank', 0, 0)])
        env.items = fixture['items']
        env.storage = [dict(id='Piggybank', gems=[])]
        self.assertEqual(env.progress.gold, 13)
        battle(env, True)
        self.assertEqual(env.progress.gold, 27)  # 13 initial + 13 income + 1 equipped producer
        self.assertEqual(sum(e.get('gold_delta', 0) for e in env.ledger if e['event'] == 'item_income'), 1)

    def test_unknown_economic_state_refuses_without_half_advancing_round(self):
        env = ShopEnv()
        env.items = _board([('Gold Armor', 0, 0)])['items']
        env.end_shop()
        before, ledger = env.observe(), deepcopy(env.ledger)
        with self.assertRaises(UnsupportedShopMechanic):
            env.settle(True)
        self.assertEqual(env.observe(), before)
        self.assertEqual(env.ledger, ledger)

    def test_gems_can_move_but_not_be_created(self):
        env = ShopEnv()
        env.items = _board([('Wooden Sword', 0, 0)])['items']
        env.storage = [dict(id='Chipped Topaz', gems=[])]
        before = env.inventory_state()
        after = deepcopy(before)
        after['items'][-1]['gems'] = ['Chipped Topaz']
        after['storage'] = []
        env.adopt_layout(after)
        self.assertEqual(gem_inventory(before), gem_inventory(env.inventory_state()))
        forged = env.inventory_state()
        forged['storage'].append(dict(id='Chipped Topaz', gems=[]))
        with self.assertRaises(ValueError):
            env.adopt_layout(forged)

    def test_equipment_sale_returns_socketed_gems(self):
        env = ShopEnv()
        env.storage.append(dict(id='Wooden Sword', gems=['Chipped Topaz']))
        env.sell('storage', 0)
        self.assertEqual(env.storage, [dict(id='Chipped Topaz', gems=[])])

    def test_adjacent_recipe_waits_until_next_shop_and_preserves_gems(self):
        env = ShopEnv()
        env.items = _board([('Wooden Sword', 0, 0, ['Chipped Topaz']), ('Whetstone', 0, 1)])['items']
        env.end_shop()
        self.assertTrue(any(p['recipe']['fused'] == 'Hero Sword' for p in env.pending_fusions))
        self.assertFalse(any(e['id'] == 'Hero Sword' for e in env.items + env.storage))
        env.settle(True)
        fused = next(e for e in env.storage if e['id'] == 'Hero Sword')
        self.assertEqual(fused['gems'], ['Chipped Topaz'])
        self.assertFalse(any(e['id'] in ('Wooden Sword', 'Whetstone') for e in env.items))

    def test_incomplete_native_fight_is_never_a_loss_or_win(self):
        env = ShopEnv()
        opponent = env.inventory_state()
        env.end_shop()
        before = env.observe()
        incomplete = SimpleNamespace(timed_out=1, formal_ev_capped=0, player_wins=1)
        with patch('native_sim.sim.get_simulator') as get_sim:
            get_sim.return_value.run_one.return_value = incomplete
            with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
                env.fight_against(opponent)
        self.assertEqual(env.observe(), before)
        self.assertIs(get_sim.return_value.run_one.call_args.kwargs['live_deferred'], True)

    def test_life_correctness_does_not_mislabel_full_shop_parity(self):
        env = ShopEnv()
        self.assertFalse(env.observe()['purchase_evaluation_ready'])
        with self.assertRaisesRegex(UnsupportedShopMechanic, 'parity audit incomplete'):
            env.require_purchase_evaluation_ready()


if __name__ == '__main__':
    unittest.main()
