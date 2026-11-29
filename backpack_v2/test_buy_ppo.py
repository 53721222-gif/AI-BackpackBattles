"""PPO correctness and original-data action boundaries; names appear only in fixtures."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
import torch
from backpack_v2.buy_ppo_model import CandidateActorCritic
from backpack_v2.buy_ppo_features import FeatureBuilder,GLOBAL_DIM,ACTION_DIM,KINDS
from backpack_v2.buy_ppo_env import SamplingConfig,apply_action,reconcile_intents
from backpack_v2.buy_ppo_train import advantages,PPOConfig,update,collate
from backpack_v2.buy_ppo_data import bronze_repository,Curriculum
from backpack_v2.test_live_shop import fixture
from backpack_v2.fusion_constraints import satisfied
from backpack_v2.gems import check_gem_inventory
from backpack_v2.run_rules import RunProgress,settle_battle


class PPOModelTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(8)
    def test_masked_actions_have_exact_zero_probability(self):
        model=CandidateActorCritic(3,4);g=torch.zeros(3);a=torch.randn(5,4);mask=torch.tensor([False,True,False,False,False])
        logits,value=model(g,a,mask)
        self.assertEqual(logits.softmax(-1).tolist(),[[0.,1.,0.,0.,0.]])
        for _ in range(20):self.assertEqual(model.choose(g,a,mask)[0],1)
    def test_empty_legal_set_is_an_error(self):
        with self.assertRaises(ValueError):CandidateActorCritic(3,4)(torch.zeros(3),torch.zeros(2,4),torch.zeros(2,dtype=torch.bool))
    def test_padding_does_not_change_actor_or_value(self):
        model=CandidateActorCritic(3,4);g=torch.randn(3);a=torch.randn(2,4);mask=torch.ones(2,dtype=torch.bool)
        l,v=model(g,a,mask);lp,vp=model(g,torch.cat([a,torch.ones(3,4)*123]),torch.tensor([True,True,False,False,False]))
        torch.testing.assert_close(l,lp[:,:2]);torch.testing.assert_close(v,vp)
    def test_undiscounted_terminal_returns_and_absorbing_boundary(self):
        ep=[dict(value=0.,reward=r,done=i==3) for i,r in enumerate([0.,1.,0.,1.])]
        a,r=advantages(ep,PPOConfig(gae_lambda=1.));np.testing.assert_equal(r,[2.,2.,1.,1.])
        with self.assertRaises(ValueError):advantages([dict(value=0.,reward=.1,done=True)])
        with self.assertRaises(ValueError):advantages(ep[:-1])
    def test_update_changes_only_supplied_buying_parameters(self):
        model=CandidateActorCritic(3,4);unrelated=torch.nn.Linear(3,2);frozen=deepcopy(unrelated.state_dict());before=deepcopy(model.state_dict());ep=[]
        for i,n in enumerate([2,5,3]):
            g=np.ones(3,dtype=np.float32)*i;a=np.ones((n,4),dtype=np.float32);mask=np.ones(n,bool)
            index,logp,value,_=model.choose(g,a,mask);ep.append(dict(g=g,a=a,mask=mask,index=index,logp=logp,value=value,reward=float(i==2),done=i==2))
        result=update(model,torch.optim.Adam(model.parameters(),lr=.001),[ep],PPOConfig())
        self.assertTrue(any(not torch.equal(before[k],v) for k,v in model.state_dict().items()));self.assertTrue(np.isfinite(result['loss']))
        for k,v in unrelated.state_dict().items():torch.testing.assert_close(v,frozen[k])


class PPOFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scorer=patch.object(FeatureBuilder,'_scores',side_effect=lambda boards:np.zeros(len(boards)));cls.scorer.start()
    @classmethod
    def tearDownClass(cls):cls.scorer.stop()
    def builder(self):return FeatureBuilder(SimpleNamespace())
    def test_observation_is_pure_and_has_no_outer_combat(self):
        env=fixture([],stored=('Wooden Sword','Whetstone'));before=deepcopy(env.observe());rng=env.rng.getstate()
        with patch('native_sim.sim.NativeSimulator.run_batch',side_effect=AssertionError('Outer battle')):
            ob=self.builder().observe(env,0,12)
        self.assertEqual(env.observe(),before);self.assertEqual(env.rng.getstate(),rng)
        self.assertEqual(ob.global_state.shape,(GLOBAL_DIM,));self.assertEqual(ob.candidates.shape[1],ACTION_DIM)
        self.assertTrue(np.isfinite(ob.candidates).all());self.assertTrue(ob.mask[0])
    def test_action_horizon_forces_end_not_fake_extra_battles(self):
        env=fixture([]);ob=self.builder().observe(env,12,12)
        self.assertEqual(ob.mask.sum(),1);self.assertEqual(ob.actions[int(np.flatnonzero(ob.mask)[0])],{'type':'end'})
    def test_unaffordable_buy_is_masked_and_refresh_reads_actual_fee(self):
        from backpack_v2.live_shop import LiveShopEnv
        env=LiveShopEnv(seed=17);env.progress=replace(env.progress,gold=0);ob=self.builder().observe(env,0,12)
        self.assertTrue(all(not ob.mask[i] for i,a in enumerate(ob.actions) if a['type']=='buy'))
        self.assertTrue(all(not ob.mask[i] for i,a in enumerate(ob.actions) if a['type']=='reroll'))
    def test_buy_feature_cache_changes_after_reroll(self):
        from backpack_v2.live_shop import LiveShopEnv
        env=LiveShopEnv(seed=17);b=self.builder();one=b._inventory(env);env.reroll();two=b._inventory(env)
        self.assertIsNot(one,two)
    def test_two_three_and_catalyst_fusion_actions_use_original_recipe(self):
        for stock,product in [(('Wooden Sword','Whetstone'),'Hero Sword'),(('Goobert','Fly Agaric','Fly Agaric'),'Poison Goobert'),(('Piggybank','Hammer'),'Coins')]:
            with self.subTest(product=product):
                env=fixture([],stored=stock);b=self.builder();ob=b.observe(env,0,12)
                action=next(a for i,a in enumerate(ob.actions) if ob.mask[i] and a['type']=='active_fusions' and any(g['center_uid']==r[0]['center_uid'] for g in a['active_fusions'] for r in b._inventory(env)['ready'] if r[1]['fused']==product))
                before=deepcopy(env.inventory_state());apply_action(env,action,set());check_gem_inventory(env.inventory_state(),before)
                self.assertTrue(satisfied(env.inventory_state(),env.active_fusions));self.assertEqual(env.owned()[product],0)
                env.end_shop();env.settle(True);self.assertEqual(env.owned()[product],1)
    def test_locked_adjacent_recipe_is_not_silently_activated(self):
        env=fixture([],stored=('Wooden Sword','Whetstone'));self.builder().observe(env,0,12)
        self.assertEqual(env.active_fusions,[]);env.end_shop();env.settle(True);self.assertEqual(env.owned()['Hero Sword'],0)
    def test_fusion_members_cannot_be_sold_until_explicitly_locked_again(self):
        env=fixture([],stored=('Wooden Sword','Whetstone'));b=self.builder();ob=b.observe(env,0,12)
        action=next(a for i,a in enumerate(ob.actions) if ob.mask[i] and a['type']=='active_fusions')
        apply_action(env,action,set());ob=b.observe(env,1,12)
        members={action['active_fusions'][0]['center_uid'],*action['active_fusions'][0]['ingredient_uids']}
        for i,a in enumerate(ob.actions):
            if a['type']=='sell' and getattr(env,a['location'])[a['index']]['instance_id'] in members:self.assertFalse(ob.mask[i])
        apply_action(env,dict(type='active_fusions',active_fusions=[]),set());ob=b.observe(env,2,12)
        self.assertTrue(all(ob.mask[i] for i,a in enumerate(ob.actions) if a['type']=='sell'))
    def test_joint_repacking_preserves_duplicate_item_instance_ids(self):
        from backpack_v2.buy_ppo_geometry import incremental_seed,joint_seed
        from backpack_v2.purchase_fast_placement import complete_intents
        env=fixture([],stored=('Broom','Pan','Deck of Cards','The Lovers','The Lovers','Wooden Buckler','Dagger'))
        board=incremental_seed(env,fill=False)
        g=next(g for g,r in complete_intents(env) if r['fused']=='Shovel')
        after=joint_seed(board,[g],seconds=.5);self.assertIsNotNone(after);check_gem_inventory(after,board)
        ids=[e['instance_id'] for e in after['items']+after['storage']]
        self.assertEqual(len(ids),len(set(ids)));self.assertTrue(satisfied(after,[g]))
    def test_activation_query_is_original_descriptor_for_every_item(self):
        from backpack_v2.shop_runtime import ShopRuntime,ScriptItem
        env=fixture([]);rt=ShopRuntime(env)
        with rt.active():
            for key,raw in env.catalog.runtime['items'].items():
                obj=ScriptItem(rt,env._entry(key))
                self.assertEqual(obj.canActivate(),raw['descr']['canActivate'])


class PPOProtocolTests(unittest.TestCase):
    def test_split_is_by_whole_game_and_confirmation_never_trains(self):
        train=bronze_repository('training');monitor=bronze_repository('monitor');full=bronze_repository('confirmation')
        groups=[train.groups['fitness'],monitor.groups['fitness'],full.groups['confirmation'],full.groups['search']]
        for i,a in enumerate(groups):
            for b in groups[i+1:]:self.assertFalse(a&b)
        self.assertEqual(groups[0]|groups[1],full.groups['fitness'])
        for repo in (train,monitor):self.assertTrue(all(repo.human['fitness'][r] for r in range(1,19)))
    def test_bronze_never_automatically_opens_silver_or_placement_feedback(self):
        c=Curriculum();metrics=dict(n=24,mean_wins=14,clear10=20,r12=24,paired_vs_random_ci95=[1,3])
        self.assertTrue(c.bronze_eligible(metrics));self.assertFalse(c.automatic_promotion);self.assertFalse(c.placement_feedback_eligible(metrics,user_approved=True))
        self.assertFalse(Curriculum(tier=2).placement_feedback_eligible(metrics));self.assertTrue(Curriculum(tier=2).placement_feedback_eligible(metrics,user_approved=True))
    def test_real_loss_is_zero_reward_and_zero_hearts_absorbs(self):
        p=RunProgress()
        for _ in range(5):p,r,e=settle_battle(p,False);self.assertEqual(r,0)
        self.assertTrue(p.terminated);self.assertEqual(p.rounds_played,5)
        with self.assertRaises(ValueError):settle_battle(p,True)
    def test_training_and_formal_placement_budgets_cannot_mix(self):
        SamplingConfig();SamplingConfig('evaluation',2.)
        with self.assertRaises(ValueError):SamplingConfig('rollout',2.)
        with self.assertRaises(ValueError):SamplingConfig('evaluation',.2)

if __name__=='__main__':unittest.main()
