"""Named fixture assertions are acceptance cases, never online item rules."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from backpack_v2.live_shop_v5 import MultiLoadoutShopEnv, source_layout
from backpack_v2.shop_env import UnsupportedShopMechanic
from backpack_v2.shop_solver import physical_legal
from backpack_v2.buy_ppo_v4_features import FeatureBuilderV4, TOKEN_DIM
from backpack_v2.buy_ppo_features import FeatureBuilder
from backpack_v2.buy_ppo_v2_actions import TurnBudget
from backpack_v2.buy_ppo_v5_data import silver_repository, scenarios, balanced_loadouts
from backpack_v2.buy_ppo_v5_train import config_at
from backpack_v2.buy_ppo_v5_env import RandomBuyFour
from backpack_v2.buy_ppo_v4_model import BuyingModelV4
from backpack_v2.ranked_pool import tier_of
ROOT=Path(__file__).resolve().parents[1]


class InitialInventoryTests(unittest.TestCase):
    def test_original_inventory_and_legality(self):
        self.assertEqual(source_layout('Reaper',1)[0]['id'],'Relic Case')
        self.assertEqual(source_layout('Reaper',2)[0]['id'],'Random Loadout Bag')
        for loadout in (0,1):
            for seed in range(4):
                env=MultiLoadoutShopEnv(seed=seed,loadout=loadout)
                self.assertTrue(physical_legal(env.inventory_state()))
                self.assertTrue(env.require_purchase_evaluation_ready())
                self.assertTrue(env.observe()['purchase_evaluation_ready'])
                self.assertEqual([{k:e[k] for k in ('id','at','r','gems')} for e in env.items],source_layout('Reaper',loadout))

    def test_unverified_initialization_is_explicitly_rejected(self):
        for loadout in (-1,2,3):
            with self.assertRaises(UnsupportedShopMechanic):MultiLoadoutShopEnv(loadout=loadout)

    def test_identity_and_script_state_persist(self):
        env=MultiLoadoutShopEnv(seed=72,loadout=1)
        ids=[e['_shop_uid'] for e in env.items]
        for _ in range(10):
            env.adopt_layout(env.inventory_state());env.end_shop();env.settle(True)
            self.assertEqual(ids,[e['_shop_uid'] for e in env.items])
            self.assertTrue(physical_legal(env.inventory_state()))
            self.assertTrue(env.require_purchase_evaluation_ready())

    def test_tokens_actions_and_four_buy_control(self):
        torch.set_num_threads(1)
        for loadout in (0,1):
            env=MultiLoadoutShopEnv(seed=71,loadout=loadout);control=RandomBuyFour()
            with patch.object(FeatureBuilder,'_scores',side_effect=lambda boards:np.zeros(len(boards))):
                builder=FeatureBuilderV4(SimpleNamespace());obs=builder.observe_v2(env,TurnBudget())
                self.assertEqual(obs.tokens.shape,(len(env.items),TOKEN_DIM))
                self.assertTrue(np.isfinite(obs.tokens).all())
                rng=torch.Generator().manual_seed(72)
                for _ in range(5):
                    index,*_=control.choose(obs.global_state,obs.candidates,obs.mask,obs.tokens,obs.token_mask,rng=rng)
                    self.assertTrue(obs.mask[index]);action=obs.actions[index]
                    if action['type']=='end':break
                    self.assertEqual(action['type'],'buy');env.buy(action['slot']);obs=builder.observe_v2(env,TurnBudget())
                self.assertEqual(obs.actions[index]['type'],'end')
                self.assertLessEqual(control.bought,4)


class SilverProtocolTests(unittest.TestCase):
    def test_whole_game_disjoint_and_tier_exact(self):
        groups=[]
        for role in ('training','monitor','confirmation'):
            repo=silver_repository(role);name='confirmation' if role=='confirmation' else 'fitness'
            groups.append(repo.groups[name])
            for r in range(1,19):
                self.assertTrue(repo.human[name][r])
                self.assertTrue(all(tier_of(o.board['rating'])==2 for o in repo.human[name][r]))
        groups.append(silver_repository('confirmation').groups['search'])
        self.assertFalse(any(a&b for i,a in enumerate(groups) for b in groups[i+1:]))

    def test_balanced_scenarios_and_replay(self):
        seeds=list(range(24));loadouts=balanced_loadouts(24,'test')
        self.assertEqual(loadouts.count(0),12);self.assertEqual(loadouts.count(1),12)
        cases=scenarios(seeds,'confirmation',16,loadouts)
        self.assertEqual([s.loadout for s in cases],loadouts)
        self.assertEqual([s.to_record() for s in cases],[s.to_record() for s in scenarios(seeds,'confirmation',16,loadouts)])
        self.assertEqual([s.loadout for s in scenarios(seeds)],[s.loadout for s in scenarios(seeds)])

    def test_full_checkpoint_transfer(self):
        torch.set_num_threads(1)
        state=torch.load(ROOT/'output/backpack_v2/stage3_3a_v4/checkpoints/update-211.pt',map_location='cpu',weights_only=False)['buying_state_dict']
        model=BuyingModelV4();model.load_state_dict(state)
        for name,value in model.state_dict().items():self.assertTrue(torch.equal(value,state[name]))
        self.assertGreater(float(model.actor_residual.weight.detach().abs().sum()),0)
        self.assertGreater(float(model.critic[-1].weight.detach().abs().sum()),0)

    def test_schedule_preserves_rank_and_round_gae(self):
        first,last=config_at(1,384),config_at(384,384)
        self.assertAlmostEqual(first.learning_rate,8e-5);self.assertAlmostEqual(last.learning_rate,2e-5)
        self.assertAlmostEqual(first.entropy_coef,.010);self.assertAlmostEqual(last.entropy_coef,.004)
        self.assertEqual(first.gamma,1.);self.assertEqual(first.lambda_intra,1.);self.assertEqual(first.lambda_round,.95)


if __name__=='__main__':unittest.main()
