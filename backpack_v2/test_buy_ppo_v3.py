"""V3 generic physical/age inputs and function-preserving buying continuation."""
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from backpack_v2.buy_ppo_features import FeatureBuilder,FeatureBuilderV2,GLOBAL_V2_DIM,ACTION_DIM
from backpack_v2.buy_ppo_fast import FastFeatureBuilder,fast_feature_scope,probe_clone,PriceRuntime
from backpack_v2.buy_ppo_v3_features import FeatureBuilderV3,GLOBAL_EXTRA,ACTION_EXTRA,GLOBAL_V3_DIM,ACTION_V3_DIM,summary
from backpack_v2.buy_ppo_v3_model import hot_start
from backpack_v2.buy_ppo_v3_train import config_at,warm_optimizer
from backpack_v2.buy_ppo_model import CandidateActorCritic
from backpack_v2.buy_ppo_v2_actions import TurnBudget
from backpack_v2.live_shop import LiveShopEnv
from backpack_v2.test_live_shop import fixture
from backpack_v2.shop_runtime import ShopRuntime,ScriptItem
ROOT=Path(__file__).resolve().parents[1]

class FeatureTests(unittest.TestCase):
 def setUp(self):
  self.scoring=patch.object(FeatureBuilder,'_scores',side_effect=lambda b:np.zeros(len(b)));self.scoring.start();torch.set_num_threads(1)
 def tearDown(self):self.scoring.stop()
 def test_old_feature_prefix_and_masks_equal(self):
  env=fixture([],stored=('Wooden Sword','Whetstone'));ctx=SimpleNamespace();old=FeatureBuilderV2(ctx).observe_v2(env,TurnBudget());new=FeatureBuilderV3(ctx).observe_v2(env,TurnBudget())
  self.assertEqual(old.actions,new.actions);np.testing.assert_array_equal(old.mask,new.mask);np.testing.assert_array_equal(old.global_state,new.global_state[:GLOBAL_V2_DIM]);np.testing.assert_array_equal(old.candidates,new.candidates[:,:ACTION_DIM])
 def test_source_book_instances_and_recipes_do_not_share_mutable_state(self):
  env=LiveShopEnv(seed=17)
  with fast_feature_scope():
   a=ShopRuntime(env);b=ShopRuntime(env)
   for x,y in zip(a.book.descriptorList,b.book.descriptorList):self.assertIsNot(x,y);self.assertIs(x.rt,a);self.assertIs(y.rt,b)
   first=a.book.descriptorList[0];other=b.book.items[first.key];first.price+=7;self.assertNotEqual(first.price,other.price)
   self.assertEqual(len(a.book.descriptorList),519)
 def test_generic_price_dispatch_matches_original_for_released_descriptors(self):
  env=LiveShopEnv(seed=17);rt=ShopRuntime(env);price=PriceRuntime(env)
  with rt.active():
   for d in rt.book.descriptorList:
    if d.isReleased():
     entry=env._entry(d.key);self.assertEqual(rt.item(deepcopy(entry)).getSellPrice(),price.item(entry).getSellPrice())
 def test_probe_sale_and_failure_cannot_mutate_parent(self):
  env=LiveShopEnv(seed=17);before=deepcopy(env.__dict__);probe=probe_clone(env);probe.sell('items',len(probe.items)-1)
  self.assertEqual(env.items,before['items']);self.assertEqual(env.storage,before['storage']);self.assertEqual(env.rng.getstate(),before['rng'].getstate());self.assertEqual(env.progress,before['progress'])
  with self.assertRaises(ValueError):probe_clone(env).sell('storage',9999)
  self.assertEqual(env.items,before['items'])
 def test_age_tracks_first_ownership_not_offer_creation(self):
  env=LiveShopEnv(seed=17);b=FeatureBuilderV3(SimpleNamespace());b.observe_v2(env,TurnBudget());entry=env.items[-1];env.progress=replace(env.progress,round=7)
  o=b.observe_v2(env,TurnBudget());index=next(i for i,a in enumerate(o.actions) if a==dict(type='sell',location='items',index=len(env.items)-1));self.assertAlmostEqual(o.candidates[index,ACTION_DIM+ACTION_EXTRA.index('sell_age')],6/18)
  env.storage.append(env._entry('Stone'));o=b.observe_v2(env,TurnBudget());index=next(i for i,a in enumerate(o.actions) if a==dict(type='sell',location='storage',index=0));self.assertEqual(o.candidates[index,ACTION_DIM+ACTION_EXTRA.index('sell_age')],0)
 def test_parked_bag_is_a_feature_never_a_mask(self):
  env=LiveShopEnv(seed=17);env.storage.append(env._entry(next(k for k,i in env.catalog.items.items() if 'bag' in i.types)))
  b=FeatureBuilderV3(SimpleNamespace());o=b.observe_v2(env,TurnBudget());self.assertEqual(o.global_state[GLOBAL_V2_DIM+GLOBAL_EXTRA.index('has_parked_bags')],1)
  old=FastFeatureBuilder(SimpleNamespace()).observe_v2(env,TurnBudget());np.testing.assert_array_equal(o.mask,old.mask)
 def test_inventory_projection_and_anonymous_ledger_key_match_original(self):
  from backpack_v2.buy_ppo_fast import inventory_snapshot,direct_stock_key
  from backpack_v2.buy_ppo_v2_actions import stock_key
  env=LiveShopEnv(seed=17);env.storage.append(dict(id='Lump of Coal',gems=[],_shop_uid='anonymous-runtime-id'))
  self.assertEqual(env.inventory_state(),inventory_snapshot(env));self.assertEqual(stock_key(env),direct_stock_key(env))
 def test_layout_keeps_distinct_explicit_and_anonymous_gem_identities(self):
  from backpack_v2.buy_ppo_fast import prepare_layout_identity
  from backpack_v2.fusion_protocol import objects
  prepare_layout_identity()
  for anonymous_first in (False,True):
   env=fixture([],stored=('Lump of Coal','Lump of Coal'))
   explicit,anonymous=env.storage;explicit_uid=explicit['_shop_uid'];anonymous_uid=anonymous['_shop_uid']
   anonymous.pop('instance_id',None);explicit['fusion_locked']=False;anonymous['fusion_locked']=True
   board=env.inventory_state()
   if anonymous_first:board['storage'].reverse()
   env.adopt_layout(board)
   uids=[e['_shop_uid'] for e in env.items+env.storage]
   self.assertEqual(len(uids),len(set(uids)))
   rows=objects(ShopRuntime(env));self.assertIn(explicit_uid,rows);self.assertIn(anonymous_uid,rows)
   self.assertFalse(rows[explicit_uid].entry['fusion_locked']);self.assertTrue(rows[anonymous_uid].entry['fusion_locked'])
 def test_stale_free_gem_layout_id_cannot_leak_into_recipe_actions(self):
  from backpack_v2.buy_ppo_fast import prepare_layout_identity
  from backpack_v2.fusion_protocol import objects
  prepare_layout_identity();env=fixture([],stored=('Wooden Sword','Lump of Coal'))
  gem=env.storage[1];owned=gem['_shop_uid'];board=env.inventory_state();board['storage'][1]['instance_id']='stale-placement-id'
  env.adopt_layout(board)
  self.assertEqual(env.storage[1]['instance_id'],owned);self.assertEqual(env.storage[1]['_shop_uid'],owned)
  env.set_active_fusions([dict(center_uid=env.storage[0]['instance_id'],ingredient_uids=[env.storage[1]['instance_id']])])
  self.assertEqual(len(objects(ShopRuntime(env))),len(env.items+env.storage))
 def test_indexed_cells_preserve_order_and_invalidate_on_removal(self):
  from backpack_v2.buy_ppo_fast import indexed_items_in_cells,_OriginalCells
  env=LiveShopEnv(seed=17);rt=ShopRuntime(env)
  with rt.active():
   cells=[c for item in rt.inventory.getItems() for c in item.occupiedCells]
   self.assertEqual(_OriginalCells(rt.inventory,cells),indexed_items_in_cells(rt.inventory,cells))
   env.items.pop()
   self.assertEqual(_OriginalCells(rt.inventory,cells),indexed_items_in_cells(rt.inventory,cells))
 def test_indexed_recipe_matcher_is_identical_with_duplicate_and_type_parts(self):
  from backpack_v2.buy_ppo_fast_recipes import match_recipe as fast,appended
  from backpack_v2.purchase_potential import match_recipe as original
  rng=np.random.default_rng(117)
  for _ in range(200):
   stock=[dict(key=str(int(rng.integers(4))),types=set(int(v) for v in rng.integers(4,size=2))) for i in range(int(rng.integers(10)))]
   recipe=dict(parts=[dict(key=str(int(rng.integers(4))) if rng.random()<.5 else None,type=int(rng.integers(4))) for i in range(int(rng.integers(1,5)))])
   self.assertEqual(list(original(recipe,stock).items()),list(fast(recipe,stock).items()))
   token=dict(key='1',types={1,2});self.assertEqual(list(original(recipe,stock+[token]).items()),list(appended(recipe,stock,token).items()))
 def test_source_derived_bag_predicates_cover_all_519_descriptors(self):
  from backpack_v2.buy_ppo_fast import prepare_original_predicates
  prepare_original_predicates();env=LiveShopEnv(seed=17);rt=ShopRuntime(env)
  with rt.active():
   for d in rt.book.descriptorList:
    item=SimpleNamespace(descriptor=d,Stack=ScriptItem.Stack,isWeapon=d.isWeapon,canDamage=d.isWeapon)
    bases={n.split('_',1)[0] for n in d.data['namedParams']}
    self.assertEqual(bool(ScriptItem.canHealOrLifesteal(item)),('heal' in bases or 'lifesteal' in bases))
    self.assertEqual(bool(ScriptItem.hasInventoryDuration(item)),'dur' in bases)
    self.assertEqual(bool(ScriptItem.usesBuffs(item)),bool(d.data['usedStacks'] & item.Stack.Buff))
    self.assertEqual(bool(ScriptItem.inflictsDebuffs(item)),bool(d.data['gainedStacks'] & item.Stack.Debuff))
    self.assertEqual(bool(ScriptItem.isNeutral(item)),d.isNeutral())
    self.assertEqual(bool(ScriptItem.canBeEmpowered(item)),d.isWeapon())
   bag=rt.item(env._entry('Puzzlebag L'));coal=rt.item(env._entry('Lump of Coal'))
   self.assertFalse(bag.canApplyEffect(coal))
 def test_stock_quality_is_original_catalog_data(self):
  env=fixture([],stored=('Wooden Sword','Whetstone'));b=FeatureBuilderV3(SimpleNamespace());s=summary(env.inventory_state(),b.cat,env.catalog);expected=sum(env.catalog.items[e['id']].price for e in env.storage)/2
  self.assertEqual(s['owned_quality'][0],expected)

class ModelTests(unittest.TestCase):
 def test_hot_start_zero_columns_preserve_logits_and_value_exactly(self):
  torch.set_num_threads(1);torch.manual_seed(331)
  bundle=torch.load(ROOT/'output/backpack_v2/stage3_3a_v2/checkpoints/update-128.pt',weights_only=False,map_location='cpu');old=CandidateActorCritic(GLOBAL_V2_DIM,ACTION_DIM,hidden=(256,128));old.load_state_dict(bundle['buying_state_dict']);new=hot_start(bundle['buying_state_dict'])
  g=torch.randn(4,GLOBAL_V2_DIM);a=torch.randn(4,40,ACTION_DIM);mask=torch.rand(4,40)>.3;mask[:,0]=True
  l,v=old(g,a,mask);nl,nv=new(torch.cat([g,torch.randn(4,GLOBAL_V3_DIM-GLOBAL_V2_DIM)],1),torch.cat([a,torch.randn(4,40,ACTION_V3_DIM-ACTION_DIM)],2),mask)
  torch.testing.assert_close(l,nl,atol=0,rtol=0);torch.testing.assert_close(v,nv,atol=0,rtol=0)
  for head in (new.actor,new.critic):self.assertEqual(int(torch.count_nonzero(head[0].weight[:,head[0].new_columns])),0)
  opt=warm_optimizer(new,bundle);(nl[mask].sum()+nv.sum()).backward();opt.step()
  self.assertGreater(float(new.actor[0].weight[:,new.actor[0].new_columns].detach().abs().sum()),0)
 def test_mild_absolute_learning_rate_and_entropy_schedules(self):
  a=config_at(1,384);b=config_at(384,384);self.assertEqual(a.learning_rate,.00015);self.assertAlmostEqual(b.learning_rate,.00003);self.assertEqual(a.entropy_coef,.01);self.assertAlmostEqual(b.entropy_coef,.003);self.assertEqual(a.gamma,1.)

if __name__=='__main__':unittest.main()
