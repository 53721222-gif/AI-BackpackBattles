import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import torch,numpy as np
from backpack_v2.buy_ppo_v3_features import GLOBAL_V3_DIM,ACTION_V3_DIM
from backpack_v2.buy_ppo_v3_model import BuyingModelV3
from backpack_v2.buy_ppo_v4_features import TOKEN_DIM,FeatureBuilderV4
from backpack_v2.buy_ppo_v4_model import hot_start_v4,BuyingModelV4,warm_optimizer
from backpack_v2.buy_ppo_v4_train import terminal_reward,advantages,Config,update
from backpack_v2.buy_ppo_v4_env import SamplingConfigV4
from backpack_v2.buy_ppo_features import FeatureBuilder
from backpack_v2.buy_ppo_v2_actions import TurnBudget
from backpack_v2.test_live_shop import fixture
ROOT=Path(__file__).resolve().parents[1]
def sample():
    g=torch.randn(2,GLOBAL_V3_DIM);a=torch.randn(2,6,ACTION_V3_DIM);mask=torch.ones(2,6,dtype=torch.bool);tokens=torch.randn(2,8,TOKEN_DIM);tm=torch.ones(2,8,dtype=torch.bool);return g,a,mask,tokens,tm
class ModelTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(3401)
 def test_actor_hot_start_exact(self):
  p=torch.load(ROOT/'output/backpack_v2/stage3_3a_v3/checkpoints/update-128.pt',map_location='cpu',weights_only=False);old=BuyingModelV3();old.load_state_dict(p['buying_state_dict']);new=hot_start_v4(p['buying_state_dict']);g,a,m,t,tm=sample()
  self.assertLess(float((old(g,a,m)[0]-new(g,a,m,t,tm)[0]).detach().abs().max()),1e-6);self.assertEqual(int(torch.count_nonzero(new.critic[4].weight)),0)
  opt=warm_optimizer(new,p)
  for name,param in new.named_parameters():
   if name.startswith('critic'):self.assertFalse(opt.state.get(param))
  self.assertTrue(opt.state[new.actor[0].weight])
 def test_zero_residual_then_upstream_gradients(self):
  model=BuyingModelV4();inputs=sample();opt=torch.optim.Adam(model.parameters(),lr=.001)
  model(*inputs)[0][:,0].sum().backward();self.assertGreater(float(model.actor_residual.weight.grad.abs().sum()),0)
  self.assertEqual(float(model.actor_cross.items.weight.grad.abs().sum()),0);opt.step();opt.zero_grad()
  model(*inputs)[0][:,0].sum().backward()
  for p in [model.actor_cross.items.weight,model.actor_cross.query.weight,model.actor_cross.attention.in_proj_weight]:self.assertGreater(float(p.grad.abs().sum()),0)
  for part in model.actor_cross.attention.in_proj_weight.grad.chunk(3,dim=0):self.assertGreater(float(part.abs().sum()),0)
 def test_padding_and_permutation(self):
  model=BuyingModelV4();torch.nn.init.normal_(model.actor_residual.weight,std=.1);g,a,m,t,tm=sample();expected=model(g,a,m,t,tm)[0]
  perm=torch.randperm(t.shape[1]);torch.testing.assert_close(expected,model(g,a,m,t[:,perm],tm[:,perm])[0],atol=1e-6,rtol=1e-6)
  padded=torch.cat([t,torch.randn(2,4,TOKEN_DIM)],1);mask=torch.cat([tm,torch.zeros(2,4,dtype=torch.bool)],1);torch.testing.assert_close(expected,model(g,a,m,padded,mask)[0],atol=1e-6,rtol=1e-6)
 def test_critic_warmup_never_updates_actor(self):
  model=BuyingModelV4();opt=torch.optim.Adam(model.parameters(),lr=.001);inputs=sample();before={n:p.detach().clone() for n,p in model.named_parameters() if n.startswith('actor')};model.critic_only(True)
  for _ in range(2):opt.zero_grad();((model(*inputs)[1]-2)**2).mean().backward();opt.step()
  for n,p in model.named_parameters():
   if n in before:torch.testing.assert_close(p,before[n],atol=0,rtol=0)
  self.assertGreater(float(model.critic_cross.items.weight.grad.abs().sum()),0)
class CreditTests(unittest.TestCase):
 def test_rank_formula(self):
  for hearts in range(1,6):self.assertEqual(terminal_reward(18,12,hearts),6+hearts)
  for wins in range(19):self.assertEqual(terminal_reward(max(1,min(18,wins+5)),wins,0),-4 if wins<10 else 0)
  with self.assertRaises(ValueError):terminal_reward(12,7,1)
 def test_twelve_rounds_signal_and_intra_round_targets(self):
  rows=[dict(round=r,value=0.,reward=0.,done=False) for r in range(1,14) for _ in range(3)];rows[-1].update(reward=1.,done=True);a,ret=advantages(rows)
  self.assertAlmostEqual(float(a[0]),.95**12,places=6)
  for i in range(0,len(rows),3):np.testing.assert_array_equal(a[i:i+3],np.repeat(a[i],3))
  for i,t in enumerate(rows):t['value']=i/10
  a,ret=advantages(rows)
  for i in range(0,len(rows),3):np.testing.assert_allclose(ret[i:i+3],np.repeat(ret[i],3),atol=1e-6)
 def test_round_budgets(self):
  c=SamplingConfigV4();self.assertEqual(c.budget(10),.2);self.assertEqual(c.budget(11),.5)
  for r in range(1,19):self.assertEqual(SamplingConfigV4('evaluation',2.).budget(r),2.)
class FeatureTests(unittest.TestCase):
 def test_tokens_keep_all_entities_and_do_not_change_actions(self):
  from backpack_v2.buy_ppo_v3_features import FeatureBuilderV3
  env=fixture([],stored=('Wooden Sword','Whetstone'))
  with patch.object(FeatureBuilder,'_scores',side_effect=lambda b:np.zeros(len(b))):
   old=FeatureBuilderV3(SimpleNamespace()).observe_v2(env,TurnBudget());new=FeatureBuilderV4(SimpleNamespace()).observe_v2(env,TurnBudget())
  self.assertEqual(old.actions,new.actions);np.testing.assert_array_equal(old.mask,new.mask);np.testing.assert_array_equal(old.global_state,new.global_state);np.testing.assert_array_equal(old.candidates,new.candidates)
  self.assertEqual(new.tokens.shape,(len(env.items+env.storage),TOKEN_DIM));self.assertTrue(new.token_mask.all())
if __name__=='__main__':unittest.main()
