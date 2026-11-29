"""Buying boundaries and named original-recipe acceptance fixtures."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
from backpack_v2.purchase_fast import FastLookaheadBuyer,FastBuyingConfig,select_actions
from backpack_v2.purchase_fast_placement import complete_intents,cheap_place,greedy_fusion,coarse_product
from backpack_v2.test_live_shop import fixture
from backpack_v2.gems import check_gem_inventory
from backpack_v2.fusion_constraints import satisfied
from backpack_v2.shop_solver import physical_legal


class FastGeometryChecks(unittest.TestCase):
    def test_all_complete_original_three_body_formulas_retain_distinct_uids(self):
        env=fixture([],stored=('Goobert','Fly Agaric','Fly Agaric'))
        options=complete_intents(env)
        group=next(g for g,r in options if r['fused']=='Poison Goobert')
        self.assertEqual(len(group['ingredient_uids']),2);self.assertEqual(len({group['center_uid'],*group['ingredient_uids']}),3)
        board=greedy_fusion(env.inventory_state(),[group],seconds=.5)
        self.assertTrue(satisfied(board,[group]));check_gem_inventory(board,env.inventory_state());self.assertTrue(physical_legal(board))
    def test_two_body_and_catalyst_are_read_from_the_same_original_catalog(self):
        env=fixture([],stored=('Wooden Sword','Whetstone','Piggybank','Hammer'))
        names={r['fused'] for g,r in complete_intents(env)}
        self.assertIn('Hero Sword',names);self.assertIn('Coins',names)
        group,recipe=next((g,r) for g,r in complete_intents(env) if r['fused']=='Coins')
        self.assertTrue(recipe['parts'][1]['catalyst']);board=greedy_fusion(env.inventory_state(),[group],seconds=.5)
        self.assertTrue(satisfied(board,[group]))
    def test_cheap_geometry_makes_no_combat_call_and_does_not_mutate_env(self):
        env=fixture([],stored=('Wooden Sword','Whetstone'));before=deepcopy(env.observe());rng=env.rng.getstate()
        with patch('native_sim.sim.NativeSimulator.run_batch',side_effect=AssertionError('coarse pass ran battles')):
            board=cheap_place(env,1)
        check_gem_inventory(board,env.inventory_state());self.assertEqual(before,env.observe());self.assertEqual(rng,env.rng.getstate())
    def test_static_product_projection_matches_physical_recipe_counts_and_is_not_committable(self):
        from collections import Counter
        from backpack_v2.purchase_recipe_preview import fused_preview
        from backpack_v2.gems import gem_id
        def counts(board):
            c=Counter(e['id'] for e in board['items']+board.get('storage',[]))
            for e in board['items']+board.get('storage',[]):c.update(gem_id(g) for g in e.get('gems',[]) if gem_id(g))
            return c
        for stock,product in [(('Wooden Sword','Whetstone'),'Hero Sword'),(('Goobert','Fly Agaric','Fly Agaric'),'Poison Goobert'),(('Piggybank','Hammer'),'Coins')]:
            with self.subTest(product=product):
                env=fixture([],stored=stock);g,r=next((g,r) for g,r in complete_intents(env) if r['fused']==product)
                before=greedy_fusion(env.inventory_state(),[g],seconds=.5);env.adopt_layout(before);env.set_active_fusions([g])
                projected=coarse_product(before,[g],[r],1);exact,_=fused_preview(env,seed=1)
                self.assertEqual(counts(projected),counts(exact.inventory_state()))
                with self.assertRaises(ValueError):env.adopt_layout(projected)
    def test_coarse_transactions_skip_scripts_but_fine_preview_executes_original_buy(self):
        from backpack_v2.live_shop import LiveShopEnv
        env=LiveShopEnv(seed=17);actor=FastLookaheadBuyer();slot=next(i for i,o in enumerate(env.offers) if o and o.price<=env.progress.gold)
        with patch.object(LiveShopEnv,'buy',side_effect=AssertionError('Original buy callback reached')):
            row=actor._arrangements(env,[dict(type='buy',slot=slot)],1,'buy')[0]
            with self.assertRaisesRegex(AssertionError,'Original buy callback'):
                actor._prepare_fine(row,1)

    def test_impossible_joint_geometry_is_rejected_without_creating_inventory(self):
        from backpack_v2.live_shop import LiveShopEnv
        env=LiveShopEnv();env.storage=[env._entry('Goobert'),env._entry('Fly Agaric'),env._entry('Fly Agaric')]
        group=next(g for g,r in complete_intents(env) if r['fused']=='Poison Goobert')
        old=deepcopy(env.inventory_state());board=greedy_fusion(old,[group],seconds=.01)
        if board is not None:check_gem_inventory(board,old)
        self.assertEqual(env.inventory_state(),old)


class FastValueChecks(unittest.TestCase):
    def test_fixed_small_budget_and_no_network_training_configuration(self):
        self.assertEqual(FastBuyingConfig().top_k,3);self.assertEqual(FastBuyingConfig().fights,8)
        for kwargs in (dict(top_k=4),dict(fights=7),dict(final_budget_s=1)):
            with self.assertRaises(ValueError):FastBuyingConfig(**kwargs)
    def fake_fine(self,hearts,current,after):
        actor=FastLookaheadBuyer();row=dict(env=SimpleNamespace(progress=SimpleNamespace(hearts=hearts)),groups=[dict(center_uid='a',ingredient_uids=['b'])])
        def prep(row,seed):row.update(fine_board={'phase':'before'},future={'phase':'after'})
        class Race:
            round=5
            def evaluate(self,boards):return [dict(wr=current,margin=0),dict(wr=after,margin=0)]
        with patch.object(actor,'_prepare_fine',side_effect=prep):result=actor._fine([row],Race(),1)
        return result[0]
    def test_variants_and_idle_sales_cannot_consume_every_buy_shortlist_slot(self):
        base=dict(actions=[],coarse=0.)
        rows=[base]+[dict(actions=[dict(type='buy',slot=0)],coarse=10-i*.01) for i in range(8)]
        rows += [dict(actions=[dict(type='sell',location='storage',index=0)],coarse=20.),dict(actions=[dict(type='buy',slot=1)],coarse=-1.)]
        selected=select_actions(rows,base,3)
        self.assertEqual(len(selected),3)
        self.assertEqual({r['actions'][0]['slot'] for r in selected if r['actions'][0]['type']=='buy'},{0,1})
    def test_round_finish_reuses_an_unchanged_ended_shopping_state(self):
        from backpack_v2.purchase_policy import fingerprint
        env=fixture([]);actor=FastLookaheadBuyer();actor.finished_state=fingerprint(dict(board=env.inventory_state(),gold=env.progress.gold,groups=env.active_fusions))
        with patch.object(actor,'decide',side_effect=AssertionError('Repeated full shopping decision')),patch('backpack_v2.purchase_fast.place_inventory',return_value={'ok':True}):
            actor.finish_round(env,[],ctx=None,run_seed=1)

    def test_last_heart_discounts_future_gain_by_current_survival_probability(self):
        self.assertAlmostEqual(self.fake_fine(1,.5,1)['conditional_gain'],.65*.5*.5)
        self.assertAlmostEqual(self.fake_fine(2,.5,1)['conditional_gain'],.65*.5)
    def test_fusion_downside_is_not_clipped_to_zero(self):
        self.assertLess(self.fake_fine(3,.75,.25)['conditional_gain'],0)
    def test_original_three_body_intent_is_selected_and_actual_product_waits_for_next_shop(self):
        env=fixture([],stored=('Goobert','Fly Agaric','Fly Agaric'));actor=FastLookaheadBuyer()
        class Race:
            def __init__(self,panel,ctx,seed,rnd,fights):self.round=rnd;self.calls=0
            def evaluate(self,boards):
                self.calls+=8*len(boards)
                return [dict(wr=1. if any(e['id']=='Poison Goobert' for e in b['items']) else .25,margin=0.) for b in boards]
        with patch('backpack_v2.purchase_fast.NativePanel',Race),patch('backpack_v2.lns.score_boards_batch',side_effect=lambda state,boards,*a,**k:(np.zeros(len(boards)),None)):
            actor.decide(env,[],ctx=SimpleNamespace(surrogate=None,surr_device=None),run_seed=3,step=0,fusion_only=True)
        self.assertEqual(len(env.active_fusions),1);self.assertEqual(len(env.active_fusions[0]['ingredient_uids']),2)
        self.assertEqual(env.owned()['Poison Goobert'],0);env.end_shop();env.settle(True);self.assertEqual(env.owned()['Poison Goobert'],1)
    def test_buy_counterfactual_cannot_change_actual_gold_inventory_or_random_stream(self):
        from backpack_v2.live_shop import LiveShopEnv
        env=LiveShopEnv(seed=17);before=deepcopy(env.observe());rng=env.rng.getstate();actor=FastLookaheadBuyer()
        slot=next(i for i,o in enumerate(env.offers) if o and o.price<=env.progress.gold)
        actor._arrangements(env,[dict(type='buy',slot=slot)],1,'buy')
        self.assertEqual(env.observe(),before);self.assertEqual(env.rng.getstate(),rng)
    def test_refresh_forecast_can_never_execute_a_hidden_sample_purchase(self):
        from dataclasses import replace
        env=fixture([]);env.offers=[None]*5;env.progress=replace(env.progress,gold=100)
        before=deepcopy(env.owned());actor=FastLookaheadBuyer()
        class Race:
            def __init__(self,panel,ctx,seed,rnd,fights):self.round=rnd;self.calls=0
            def evaluate(self,boards):
                self.calls+=8*len(boards)
                return [dict(wr=0. if i==0 else 1.,margin=0.) for i,b in enumerate(boards)]
        with patch('backpack_v2.purchase_fast.NativePanel',Race),patch('backpack_v2.lns.score_boards_batch',side_effect=lambda state,boards,*a,**k:(np.zeros(len(boards)),None)):
            actions=actor.decide(env,[],ctx=SimpleNamespace(surrogate=None,surr_device=None),run_seed=14,step=0)
        self.assertEqual(actions,[dict(type='reroll')]);self.assertEqual(before,env.owned())
        self.assertLessEqual(actor.decisions[-1]['shortlisted'],3);self.assertEqual(actor.decisions[-1]['native_fights'],24)

    def test_round_finish_performs_fusion_only_selection_then_forwards_exact_groups(self):
        env=fixture([('Wooden Sword',0,0),('Whetstone',0,1)]);group=next(g for g,r in complete_intents(env) if r['fused']=='Hero Sword');env.set_active_fusions([group])
        actor=FastLookaheadBuyer()
        with patch.object(actor,'decide',return_value=[dict(type='end')]) as choose,patch('backpack_v2.purchase_fast.place_inventory',return_value={'ok':True}) as place:
            actor.finish_round(env,[],ctx=None,run_seed=1)
        self.assertTrue(choose.call_args.kwargs['fusion_only']);self.assertEqual(place.call_args.kwargs['active_fusions'],[group]);self.assertEqual(place.call_args.kwargs['budget_s'],2.)
