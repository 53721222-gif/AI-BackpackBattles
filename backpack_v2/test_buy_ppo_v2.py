"""Generic switch/feature/MLP acceptance, with named original-data fixtures only here."""
import unittest
from dataclasses import replace
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from backpack_v2.buy_ppo_features import FeatureBuilder,FeatureBuilderV2,GLOBAL_DIM,GLOBAL_V2_DIM,GLOBAL_V2_EXTRA,reroll_economy
from backpack_v2.buy_ppo_model import CandidateActorCritic,widen_buying_model
from backpack_v2.buy_ppo_v2_actions import TurnBudget,offer_key,stock_key
from backpack_v2.buy_ppo_v2_env import SamplingConfigV2
from backpack_v2.buy_ppo_env import apply_action
from backpack_v2.buy_ppo_v2_train import entropy_at,config_at
from backpack_v2.test_live_shop import fixture
from backpack_v2.live_shop import LiveShopEnv
from backpack_v2.fusion_constraints import satisfied
from backpack_v2.gems import check_gem_inventory
from backpack_v2.shop_runtime import original_constant

class TurnBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scorer=patch.object(FeatureBuilder,'_scores',side_effect=lambda boards:np.zeros(len(boards)));cls.scorer.start();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):cls.scorer.stop()
    def builder(self):return FeatureBuilderV2(SimpleNamespace())
    def execute(self,env,ledger,action):ledger.record(env,action);apply_action(env,action,set())
    def legal(self,ob,kind):return [a for i,a in enumerate(ob.actions) if ob.mask[i] and a['type']==kind]
    def test_same_offer_cannot_be_locked_then_unlocked_in_a_turn(self):
        env=LiveShopEnv(seed=17);b=self.builder();ledger=TurnBudget();ob=b.observe_v2(env,ledger)
        action=self.legal(ob,'lock')[0];self.execute(env,ledger,action);again=b.observe_v2(env,ledger)
        self.assertFalse(any(a['slot']==action['slot'] for a in self.legal(again,'lock')))
        self.assertTrue(any(a['slot']==action['slot'] for a in self.legal(b.observe_v2(env,TurnBudget()),'lock')))
    def test_refresh_only_resets_objects_that_actually_changed(self):
        env=LiveShopEnv(seed=17);env.progress=replace(env.progress,gold=100);b=self.builder();ledger=TurnBudget()
        ob=b.observe_v2(env,ledger);action=self.legal(ob,'lock')[0];old=offer_key(env,action['slot']);self.execute(env,ledger,action)
        self.execute(env,ledger,dict(type='reroll'));self.assertEqual(offer_key(env,action['slot']),old)
        self.assertFalse(any(a['slot']==action['slot'] for a in self.legal(b.observe_v2(env,ledger),'lock')))
        other=next(i for i,o in enumerate(env.offers) if i!=action['slot'] and o)
        env.offers[other].locked=True;old=offer_key(env,other)
        self.execute(env,ledger,dict(type='lock',slot=other,locked=False));self.execute(env,ledger,dict(type='reroll'))
        self.assertNotEqual(offer_key(env,other),old)
        self.assertTrue(any(a['slot']==other for a in self.legal(b.observe_v2(env,ledger),'lock')))
    def test_inventory_change_does_not_reopen_the_same_shop_switch(self):
        env=LiveShopEnv(seed=17);b=self.builder();ledger=TurnBudget();action=self.legal(b.observe_v2(env,ledger),'lock')[0]
        self.execute(env,ledger,action);env.storage.append(env._entry('Stone'))
        self.assertFalse(any(a['slot']==action['slot'] for a in self.legal(b.observe_v2(env,ledger),'lock')))
    def test_fusion_reverse_is_masked_until_inventory_really_changes(self):
        env=fixture([],stored=('Wooden Sword','Whetstone'));b=self.builder();ledger=TurnBudget();ob=b.observe_v2(env,ledger)
        action=self.legal(ob,'active_fusions')[0];key=stock_key(env);self.execute(env,ledger,action)
        self.assertEqual(stock_key(env),key);self.assertEqual(ledger.economic,0);self.assertEqual(ledger.switches,1)
        self.assertFalse(self.legal(b.observe_v2(env,ledger),'active_fusions'))
        with self.assertRaises(ValueError):ledger.record(env,dict(type='active_fusions',active_fusions=[]))
        env.storage.append(env._entry('Stone'));ob=b.observe_v2(env,ledger)
        self.assertEqual(ledger.epoch,1);self.assertTrue(any(not a['active_fusions'] for a in self.legal(ob,'active_fusions')))
    def test_empty_socket_padding_and_positions_are_not_inventory_changes(self):
        env=fixture([],stored=('Hero Sword',));before=stock_key(env)
        env.storage[0]['gems']=[None];env.storage[0]['fusion_locked']=False
        self.assertEqual(stock_key(env),before)
    def test_switches_do_not_consume_economic_budget(self):
        env=LiveShopEnv(seed=17);ledger=TurnBudget();ledger.sync(env)
        for i,o in enumerate(env.offers):
            if o:self.execute(env,ledger,dict(type='lock',slot=i,locked=True))
        self.assertEqual(ledger.economic,0);self.assertEqual(ledger.switches,5)
        self.assertTrue(ledger.budget_legal(dict(type='reroll')))
        ledger.economic=12
        ob=self.builder().observe_v2(env,ledger)
        self.assertTrue(all(not ob.mask[i] for i,a in enumerate(ob.actions) if a['type'] in ('buy','sell','reroll')))
        self.assertTrue(ob.mask[0])
    def test_separate_caps_leave_only_end_and_never_break_mask(self):
        env=LiveShopEnv(seed=17);ledger=TurnBudget(economic=12,switches=16,total=28)
        ob=self.builder().observe_v2(env,ledger)
        self.assertEqual(ob.mask.sum(),1);self.assertTrue(ob.mask[0]);self.assertTrue(self.builder().observe_v2(env,ledger).mask[0])
        SamplingConfigV2()
        with self.assertRaises(ValueError):TurnBudget(total_limit=12)
    def test_two_three_and_catalyst_still_craft_after_one_explicit_toggle(self):
        for stock,product in [(('Wooden Sword','Whetstone'),'Hero Sword'),(('Goobert','Fly Agaric','Fly Agaric'),'Poison Goobert'),(('Piggybank','Hammer'),'Coins')]:
            with self.subTest(product=product):
                env=fixture([],stored=stock);b=self.builder();ledger=TurnBudget();ob=b.observe_v2(env,ledger)
                target=next(g for g,r in b._inventory(env)['ready'] if r['fused']==product)
                action=next(a for a in self.legal(ob,'active_fusions') if target in a['active_fusions'])
                before=deepcopy(env.inventory_state());self.execute(env,ledger,action);check_gem_inventory(env.inventory_state(),before)
                self.assertTrue(satisfied(env.inventory_state(),env.active_fusions));env.end_shop();env.settle(True);self.assertEqual(env.owned()[product],1)
    def test_observation_is_read_only_no_outer_native_fight(self):
        env=LiveShopEnv(seed=17);before=deepcopy(env.observe());rng=env.rng.getstate()
        with patch('native_sim.sim.NativeSimulator.run_one',side_effect=AssertionError('outer fight')),patch('native_sim.sim.NativeSimulator.run_batch',side_effect=AssertionError('outer batch')),patch('native_sim.sim.NativeSimulator.run_diagnostic',side_effect=AssertionError('outer log')):
            ob=self.builder().observe_v2(env,TurnBudget())
        self.assertEqual(env.observe(),before);self.assertEqual(env.rng.getstate(),rng);self.assertEqual(len(ob.global_state),GLOBAL_V2_DIM)
    def test_lock_cache_matches_full_recalculation_for_every_feature_and_mask(self):
        env=LiveShopEnv(seed=17);b=self.builder();ledger=TurnBudget();b.observe_v2(env,ledger)
        self.execute(env,ledger,dict(type='lock',slot=0,locked=True));cached=b.observe_v2(env,ledger)
        self.assertTrue(b.last_cache_hit)
        fresh=self.builder().observe_v2(env,ledger)
        np.testing.assert_equal(cached.global_state,fresh.global_state);np.testing.assert_equal(cached.candidates,fresh.candidates);np.testing.assert_equal(cached.mask,fresh.mask);self.assertEqual(cached.actions,fresh.actions)
        env.progress=replace(env.progress,gold=env.progress.gold+1);b.observe_v2(env,ledger);self.assertFalse(b.last_cache_hit)
    def test_cache_signature_accepts_anonymous_and_named_log_origins(self):
        env=LiveShopEnv(seed=17);b=self.builder();b.contribution={None:{'damage':0},'owned-uid':{'damage':1}}
        ledger=TurnBudget();b.observe_v2(env,ledger)
        self.execute(env,ledger,dict(type='lock',slot=0,locked=True));ob=b.observe_v2(env,ledger)
        self.assertTrue(b.last_cache_hit);self.assertTrue(np.isfinite(ob.global_state).all())
    def test_all_actions_and_critic_see_exact_original_price_boundary(self):
        env=LiveShopEnv(seed=17);env.progress=replace(env.progress,gold=100);b=self.builder();a=original_constant('Core/Shop.gd','REROLL_THRESHOLD1');z=original_constant('Core/Shop.gd','REROLL_THRESHOLD2')
        for count in (0,a-1,a,a+1,z-1,z,z+1):
            env.rerolls=count;e=reroll_economy(env);ob=b.observe_v2(env,TurnBudget())
            self.assertEqual(ob.global_state[GLOBAL_DIM],env.reroll_cost());self.assertEqual(e['cost'],1 if count<a else 2 if count<z else 3)
            self.assertEqual(e['distance'],a-count if count<a else z-count if count<z else None)
            self.assertTrue(np.isfinite(ob.global_state).all())
    def test_recipe_summary_is_automatic_and_new_columns_have_named_schema(self):
        env=fixture([],stored=('Wooden Sword','Whetstone'));ob=self.builder().observe_v2(env,TurnBudget())
        self.assertGreater(ob.global_state[GLOBAL_DIM+GLOBAL_V2_EXTRA.index('complete_recipes')],0)
        self.assertGreater(ob.global_state[GLOBAL_DIM+GLOBAL_V2_EXTRA.index('one_missing_recipes')],0)
        self.assertEqual(GLOBAL_V2_DIM,GLOBAL_DIM+len(GLOBAL_V2_EXTRA))
    def test_original_editor_assertion_is_optional_release_refresh_keeps_locked_objects(self):
        from backpack_v2.shop_runtime import ShopRuntime,ScriptItem
        env=LiveShopEnv(seed=17);env.progress=replace(env.progress,gold=100);rt=ShopRuntime(env)
        rt.util.eassert(False);env.editor_assertions=True
        with self.assertRaises(AssertionError):rt.util.eassert(False)
        env.editor_assertions=False
        for i in range(5):env.step(dict(type='lock',slot=i,locked=True))
        identities=[offer_key(env,i) for i in range(5)];cost=env.reroll_cost();gold=env.progress.gold
        env.reroll();self.assertEqual(env.progress.gold,gold-cost);self.assertEqual(identities,[offer_key(env,i) for i in range(5)])

class WideningAndScheduleTests(unittest.TestCase):
    def test_original_buff_classification_for_every_descriptor_and_bag_removal(self):
        from backpack_v2.shop_runtime import ShopRuntime,ScriptItem
        env=LiveShopEnv(seed=17)
        rt=ShopRuntime(env)
        with rt.active():
            for descriptor in rt.book.descriptorList:
                item=SimpleNamespace(descriptor=descriptor,Stack=ScriptItem.Stack)
                self.assertEqual(ScriptItem.gainsBuffs(item),descriptor.data['gainedStacks'] & item.Stack.Buff)
            # Named original-data fixture exercises the exact failing bag predicate.
            bag=rt.item(env._entry('Puzzlebag S'))
            coal=rt.item(env._entry('Lump of Coal'))
            self.assertEqual(bag.canApplyEffect(coal),coal.gainsBuffs())
    def test_atomic_checkpoint_restores_optimizer_and_all_random_streams(self):
        import tempfile,random
        from pathlib import Path
        from backpack_v2.buy_ppo_v2_checkpoint import save,restore
        torch.set_num_threads(1);torch.manual_seed(83);random.seed(99);rng=np.random.default_rng(17)
        model=CandidateActorCritic(3,4,hidden=(256,128));opt=torch.optim.Adam(model.parameters(),lr=.001)
        g=torch.randn(2,3);a=torch.randn(2,3,4);mask=torch.ones(2,3,dtype=torch.bool)
        def step():
            logits,value=model(g,a,mask);loss=logits.sum()+value.square().sum();opt.zero_grad();loss.backward();opt.step()
        step();target=Path(__file__).resolve().parents[1]/'output/backpack_v2/stage3_3a_v2/test-temp';target.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target) as directory:
            path=Path(directory)/'checkpoint.pt';save(path,model,opt,rng,dict(update=8))
            expected=(rng.permutation(100),torch.rand(10),random.random());step();weights=deepcopy(model.state_dict())
            self.assertEqual(restore(path,model,opt,rng),dict(update=8))
            np.testing.assert_equal(rng.permutation(100),expected[0]);torch.testing.assert_close(torch.rand(10),expected[1]);self.assertEqual(random.random(),expected[2])
            step()
            for key,value in model.state_dict().items():torch.testing.assert_close(value,weights[key],atol=0,rtol=0)
            self.assertFalse(path.with_suffix('.pt.tmp').exists())
    def test_widening_preserves_logits_value_including_new_nonzero_features(self):
        torch.set_num_threads(1);torch.manual_seed(45);old=CandidateActorCritic(5,7);new=widen_buying_model(old,9)
        g=torch.randn(4,5);a=torch.randn(4,6,7);mask=torch.ones(4,6,dtype=torch.bool);mask[:,2]=False
        logits,value=old(g,a,mask);new_logits,new_value=new(torch.cat([g,torch.randn(4,4)],1),a,mask)
        torch.testing.assert_close(logits,new_logits,atol=1e-5,rtol=1e-5);torch.testing.assert_close(value,new_value,atol=1e-5,rtol=1e-5)
        self.assertEqual(new.widths,(256,128));self.assertEqual(old.widths,(64,32))
        new_value.sum().backward();self.assertGreater(float(new.critic[0].weight.grad[:,5:9].abs().sum()),0)
    def test_linear_entropy_endpoints_and_absolute_resume_position(self):
        self.assertAlmostEqual(entropy_at(1,128),.02);self.assertAlmostEqual(entropy_at(128,128),.005)
        values=[entropy_at(i,128) for i in range(1,129)];self.assertTrue(all(a>=b for a,b in zip(values,values[1:])))
        self.assertEqual(config_at(64,128).entropy_coef,values[63]);self.assertEqual(config_at(64,128).gamma,1.)
        with self.assertRaises(ValueError):entropy_at(0,128)

if __name__=='__main__':unittest.main()
