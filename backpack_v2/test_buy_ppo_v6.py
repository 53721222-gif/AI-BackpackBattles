import unittest
from dataclasses import replace
import numpy as np
import torch
from torch.distributions import Categorical
from backpack_v2.buy_ppo_v4_model import BuyingModelV4
from backpack_v2.buy_ppo_v4_features import TOKEN_DIM
from backpack_v2.buy_ppo_v3_features import GLOBAL_V3_DIM,ACTION_V3_DIM
from backpack_v2.buy_ppo_v6_env import SamplingConfigV6
from backpack_v2.buy_ppo_v6_train import Config,config_at,terminal_reward,advantages,ratio_diagnostics,update

def episodes(model):
    result=[]
    for e in range(2):
        rows=[]
        for i in range(8):
            g=np.random.default_rng(100+e*8+i).normal(size=GLOBAL_V3_DIM).astype(np.float32)
            a=np.random.default_rng(200+i).normal(size=(4,ACTION_V3_DIM)).astype(np.float32)
            mask=np.ones(4,bool);tokens=np.random.default_rng(300+e*8+i).normal(size=(3,TOKEN_DIM)).astype(np.float32);tm=np.ones(3,bool)
            with torch.no_grad():logits,value=model(*[torch.from_numpy(x) for x in (g,a,mask,tokens,tm)])
            rows.append(dict(g=g,a=a,mask=mask,tokens=tokens,token_mask=tm,index=0,
                             logp=float(Categorical(logits=logits).log_prob(torch.tensor([0]))),
                             value=float(value[0]),round=i//4+1,reward=float((1 if e else -1) if i==7 else 0),done=i==7))
        result.append(rows)
    return result

class OutcomeTests(unittest.TestCase):
    def test_ladder_boundaries_and_absorbing_requirement(self):
        for hearts in range(1,6):self.assertEqual(terminal_reward(18,13,hearts),6+hearts)
        for wins in range(19):
            expected=2. if wins>=10 else 0. if wins>=7 else -3.
            self.assertEqual(terminal_reward(max(1,wins),wins,0),expected)
        for args in ((17,10,1),(18,19,0),(18,12,6),(19,12,1)):
            with self.assertRaises(ValueError):terminal_reward(*args)
    def test_same_long_horizon_credit(self):
        rows=[dict(round=r,value=0.,reward=0.,done=False) for r in range(1,14) for _ in range(3)]
        rows[-1].update(reward=7.,done=True);adv,_=advantages(rows)
        self.assertAlmostEqual(float(adv[0]),7*.95**12,places=5)
        for i in range(0,len(rows),3):np.testing.assert_array_equal(adv[i:i+3],np.repeat(adv[i],3))
    def test_learning_schedule_and_budget_pairs(self):
        self.assertAlmostEqual(config_at(1,384).learning_rate,4e-5)
        self.assertAlmostEqual(config_at(384,384).learning_rate,1e-5)
        self.assertAlmostEqual(config_at(1,384).entropy_coef,.005)
        self.assertAlmostEqual(config_at(384,384).entropy_coef,.002)
        c=SamplingConfigV6();self.assertEqual(c.budget(10),.35);self.assertEqual(c.budget(11),.6)
        old=SamplingConfigV6(placement_s=.2,late_placement_s=.5);self.assertEqual(old.budget(10),.2)
        for r in range(1,19):self.assertEqual(SamplingConfigV6('evaluation',2.).budget(r),2.)
        with self.assertRaises(ValueError):SamplingConfigV6(placement_s=.35,late_placement_s=.5)
        with self.assertRaises(ValueError):SamplingConfigV6('evaluation',.35)

class OptimizerTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(3606)
    def test_critic_warmup_preserves_all_actor_parameters_and_moments(self):
        model=BuyingModelV4();opt=torch.optim.Adam(model.parameters(),lr=.001)
        before={n:p.detach().clone() for n,p in model.named_parameters() if n.startswith('actor')}
        result=update(model,opt,episodes(model),Config(epochs=2,minibatch=16),np.random.default_rng(1),critic_only=True)
        for n,p in model.named_parameters():
            if n in before:self.assertTrue(torch.equal(p,before[n]));self.assertFalse(opt.state.get(p))
        self.assertTrue(result['critic_only']);self.assertGreater(result['critic_token_grad'],0)
        self.assertLess(result['approx_kl'],1e-6);self.assertEqual(result['clipfrac'],0)
    def test_ratio_diagnostics(self):
        d=ratio_diagnostics(torch.tensor([0.,np.log(1.5),np.log(.5)],dtype=torch.float64))
        self.assertAlmostEqual(d['clipfrac'],2/3,places=6);self.assertGreater(d['approx_kl'],0)
        self.assertEqual(ratio_diagnostics(torch.zeros(4))['approx_kl'],0)
    def test_updated_epoch_kl_stops_remaining_epochs(self):
        model=BuyingModelV4();opt=torch.optim.Adam(model.parameters(),lr=.1)
        result=update(model,opt,episodes(model),Config(epochs=4,minibatch=16,value_coef=0.,entropy_coef=0.,target_kl=1e-8),np.random.default_rng(2))
        self.assertTrue(result['kl_early_stopped']);self.assertEqual(result['epochs_completed'],1)
        self.assertGreater(result['epochs'][0]['approx_kl'],1e-8)
    def test_normal_epoch_ledger_is_complete(self):
        model=BuyingModelV4();opt=torch.optim.Adam(model.parameters(),lr=1e-6)
        result=update(model,opt,episodes(model),Config(epochs=2,minibatch=16),np.random.default_rng(3))
        self.assertEqual(result['epochs_completed'],2);self.assertFalse(result['kl_early_stopped'])
        self.assertEqual([e['epoch'] for e in result['epochs']],[1,2])
        self.assertEqual(result['approx_kl'],result['epochs'][-1]['approx_kl'])

if __name__=='__main__':unittest.main()
