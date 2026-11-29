"""Lookahead information boundary, native common races, original recipe timing."""
from copy import deepcopy
import json
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backpack_v2.purchase_lookahead import MacroWeights,FEATURES,LookaheadConfig,NativePanel
from backpack_v2.purchase_recipe_preview import clone_env,fused_preview,recipe_geometry
from backpack_v2.purchase_potential import tables,tokens,match_recipe,recipe_metrics,economy,resource_pressure,complement


class MacroChecks(unittest.TestCase):
    def test_small_schema_and_reproducible_mutation(self):
        a=MacroWeights.initial();self.assertEqual(len(FEATURES),14)
        self.assertEqual(MacroWeights.from_record(a.to_record()),a)
        self.assertEqual(a.child(a,random.Random(1)),a.child(a,random.Random(1)))
        self.assertEqual(a.child(a,random.Random(1)).values[0],1)
    def test_invalid_weights_and_budget_rejected(self):
        for values in ((),(float('nan'),)*14):
            with self.assertRaises(ValueError):MacroWeights(values)
        with self.assertRaises(ValueError):LookaheadConfig(fights=1)
        with self.assertRaises(ValueError):LookaheadConfig(quick_budget_s=.01)
    def test_pure_has_no_long_term_or_economic_weights(self):
        self.assertTrue(all(v==0 for i,v in enumerate(MacroWeights.pure().values) if i not in (0,2)))


class RecipeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):tables()
    def test_original_recipe_count_and_static_economy_extraction(self):
        self.assertEqual(len(tables()['recipes']),233)
        self.assertGreater(tables()['income']['Piggybank'],0)
        self.assertGreater(tables()['income']['Gold Armor'],0)
    def test_duplicate_ingredients_do_not_reuse_one_physical_object(self):
        recipe=dict(parts=[dict(key='x'),dict(key='x')])
        self.assertEqual(len(match_recipe(recipe,[dict(key='x',types=set())])),1)
        self.assertEqual(len(match_recipe(recipe,[dict(key='x',types=set()),dict(key='x',types=set())])),2)
    def test_type_and_exact_requirements_can_share_a_catalog_but_not_a_token(self):
        recipe=dict(parts=[dict(key=None,type=3),dict(key='x')])
        stock=[dict(key='x',types={3}),dict(key='y',types={3})]
        self.assertEqual(len(match_recipe(recipe,stock)),2)
    def test_clone_does_not_consume_actual_randomness_or_money(self):
        from backpack_v2.live_shop import LiveShopEnv
        env=LiveShopEnv(seed=17);state=deepcopy(env.observe());rng=env.rng.getstate()
        child=clone_env(env,12345);child.buy(0)
        self.assertEqual(env.observe(),state);self.assertEqual(env.rng.getstate(),rng)
        self.assertNotEqual(child.rng.getstate(),rng)
    def test_counterfactual_fusion_is_separate_from_real_inventory_and_lives(self):
        from backpack_v2.test_live_shop import fixture,unlock_for_crafting
        env=fixture([('Wooden Sword',0,0,['Chipped Ruby']),('Whetstone',0,1)])
        unlock_for_crafting(env)
        before=deepcopy(env.observe());child,names=fused_preview(env,seed=2)
        self.assertIn('Hero Sword',names);self.assertEqual(child.owned()['Hero Sword'],1)
        self.assertEqual(child.owned()['Chipped Ruby'],1)
        self.assertEqual(env.observe(),before);self.assertEqual(child.progress,env.progress)
        self.assertEqual(env.owned()['Wooden Sword'],1)
    def test_no_future_fusion_at_round_eighteen(self):
        from dataclasses import replace
        from backpack_v2.live_shop import LiveShopEnv
        env=LiveShopEnv();env.progress=replace(env.progress,round=18,wins=17)
        self.assertEqual(fused_preview(env,seed=1),(None,[]))
    def test_recipe_joint_geometry_is_inventory_conserving_and_actually_craftable(self):
        from backpack_v2.test_live_shop import fixture,unlock_for_crafting
        from backpack_v2.shop_runtime import ShopRuntime
        from backpack_v2.gems import check_gem_inventory
        env=fixture([('Wooden Sword',0,0),('Whetstone',4,6)])
        _,_,ready=recipe_metrics(env.inventory_state())
        recipe,matched=next((r,m) for r,m in ready if r['fused']=='Hero Sword')
        board=recipe_geometry(env.inventory_state(),matched,seed=1,seconds=.2)
        self.assertIsNotNone(board);check_gem_inventory(board,env.inventory_state())
        env.adopt_layout(board);unlock_for_crafting(env);rt=ShopRuntime(env)
        with rt.active():
            rt.crafting.resolve()
            self.assertTrue(any(p['recipe'] and p['recipe'].fusedItem.key=='Hero Sword' for p in rt.crafting.plans()))
    def test_pressure_requires_repeated_measured_shortage(self):
        logs=[dict(observed_s=10,cost_groups=[dict(target='self',shortage_seconds=dict(mana=v))]) for v in (8,9,0)]
        self.assertEqual(resource_pressure(logs),dict(mana=.8))

    def test_gem_potential_conserves_physical_gems_and_keeps_installed_benefits(self):
        profiles=dict(items={'host':dict(is_gem=False,effects=[]),'gem':dict(is_gem=True,effects=[])})
        rows=dict(effects=[dict(effect=dict(operation='Produce',target='self',resource='mana'))])
        board=dict(items=[dict(id='host'),dict(id='host')],storage=[],gem_pool=['gem'])
        with patch('backpack_v2.purchase_potential.tables',return_value=dict(resources=profiles)), \
             patch('backpack_v2.purchase_potential.socket_catalog',return_value=({},dict(host=1))), \
             patch('backpack_v2.purchase_potential.socket_profile',return_value=rows):
            self.assertEqual(complement(board,dict(mana=1)),(0,1))
            board['gem_pool']=[];board['items'][0]['gems']=['gem']
            self.assertEqual(complement(board,dict(mana=1)),(1,1))

    def test_batch_placement_notifies_pieces_before_their_visual_mark_exists(self):
        from backpack_v2.test_live_shop import fixture,unlock_for_crafting
        from backpack_v2.gems import check_gem_inventory
        env=fixture([('Chess Board',0,0),('White Pawn',4,4),('Black Pawn',4,5)])
        before=env.inventory_state();env.adopt_layout(before)
        check_gem_inventory(env.inventory_state(),before)
        from backpack_v2.shop_runtime import ShopRuntime
        rt=ShopRuntime(env)
        with rt.active():
            items=rt.inventory.getItems();board=next(i for i in items if i.entry['id']=='Chess Board')
            self.assertTrue(all(i.board is board for i in items if i.entry['id'] in ('White Pawn','Black Pawn')))


class NativeRaceChecks(unittest.TestCase):
    def test_all_candidates_use_identical_fights_and_seed_plan(self):
        from backpack_v2.late_oracle import _board
        from native_sim.sim import get_simulator
        board=_board([('Wooden Sword',0,0)])
        race=NativePanel([board,board],SimpleNamespace(n_threads=2),42,16,16)
        scores=race.evaluate([board,deepcopy(board)])
        self.assertEqual(scores[0],scores[1]);self.assertEqual(race.calls,32)
    def test_exact_prior_confirmation_seeds_and_opponents_are_reused(self):
        from backpack_v2.purchase_lookahead_run import repository,saved_confirmation,ROOT
        saved=json.loads((ROOT/'output/backpack_v2/stage3_2/prototype-v3/confirmation-opponents.json').read_text())
        scenarios=saved_confirmation(repository())
        self.assertEqual([s.to_record() for s in scenarios],saved)

    def test_extended_searches_are_distinct_and_cannot_see_actual_opponents(self):
        from backpack_v2.purchase_lookahead_run import repository,saved_confirmation,expand_panels
        repo=repository();saved=saved_confirmation(repo);expanded=expand_panels(repo,saved)
        for old,new in zip(saved,expanded):
            self.assertEqual(old.seed,new.seed);self.assertEqual(old.actual,new.actual)
            for original,panel,actual in zip(old.search,new.search,new.actual):
                self.assertEqual(panel[:len(original)],original)
                self.assertEqual(len({o.identifier for o in panel}),16)
                self.assertTrue(all(o.group!=actual.group for o in panel))


if __name__=='__main__':unittest.main()
