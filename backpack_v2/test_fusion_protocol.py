"""Named original-item fixtures are acceptance cases, never online build rules."""
from copy import deepcopy
import unittest
from unittest.mock import patch
from backpack_v2.test_live_shop import fixture,advance
from backpack_v2.fusion_constraints import arrange,satisfied
from backpack_v2.shop_runtime import ShopRuntime
from backpack_v2.shop_solver import place_inventory,prepare_shop_solver
from backpack_v2.gems import check_gem_inventory
from backpack_v2.live_shop import LiveShopEnv
from backpack_v2.ranked_pool import boundaries,tier_of,role_of,distribution,repository


def intent(env,base,*parts):
    stock=list(env.items+env.storage);center=next(e for e in stock if e['id']==base);stock.remove(center);ingredients=[]
    for name in parts:
        e=next(e for e in stock if e['id']==name);stock.remove(e);ingredients.append(e['_shop_uid'])
    return [dict(center_uid=center['_shop_uid'],ingredient_uids=ingredients)]


class FusionProtocolChecks(unittest.TestCase):
    def test_adjacent_default_locked_does_not_fuse(self):
        env=fixture([('Wooden Sword',0,0),('Whetstone',0,1)])
        self.assertTrue(all(e['fusion_locked'] for e in env.items+env.storage));advance(env)
        self.assertEqual(env.owned()['Hero Sword'],0);self.assertEqual(env.owned()['Wooden Sword'],1)
    def test_exact_intent_ignores_adjacent_duplicate(self):
        env=fixture([('Wooden Sword',0,0),('Whetstone',0,1),('Whetstone',1,1)])
        g=intent(env,'Wooden Sword','Whetstone');chosen=g[0]['ingredient_uids'][0];other=next(e['_shop_uid'] for e in env.items if e['id']=='Whetstone' and e['_shop_uid']!=chosen)
        env.set_active_fusions(g);env.end_shop()
        self.assertEqual(env.pending_fusions[0]['ingredients'],[chosen]);env.settle(True)
        self.assertTrue(any(e['_shop_uid']==other for e in env.items));self.assertEqual(env.active_fusions,[])
        self.assertTrue(all(e['fusion_locked'] for e in env.items+env.storage))
    def test_relocking_one_part_cancels_even_explicit_intent(self):
        env=fixture([('Wooden Sword',0,0),('Whetstone',0,1)]);g=intent(env,'Wooden Sword','Whetstone')
        env.set_active_fusions(g);env.set_fusion_locked(g[0]['ingredient_uids'][0],True);advance(env)
        self.assertEqual(env.owned()['Hero Sword'],0)
    def test_unlocked_but_nonadjacent_does_not_fuse(self):
        env=fixture([('Wooden Sword',0,0),('Whetstone',4,6)]);env.set_active_fusions(intent(env,'Wooden Sword','Whetstone'));advance(env)
        self.assertEqual(env.owned()['Hero Sword'],0)
    def test_bad_intent_is_atomic_and_does_not_unlock(self):
        env=fixture([('Wooden Sword',0,0),('Whetstone',0,1)]);before=deepcopy(env.observe());g=intent(env,'Wooden Sword','Whetstone')
        for bad in ([dict(center_uid='not-owned',ingredient_uids=g[0]['ingredient_uids'])],g+g,[dict(center_uid=g[0]['center_uid'],ingredient_uids=[g[0]['center_uid']])]):
            with self.assertRaises(ValueError):env.set_active_fusions(bad)
            self.assertEqual(env.observe(),before)
    def test_socket_gem_instance_can_be_unlocked_and_keeps_other_gems_locked(self):
        env=fixture([('Pan',0,0,['Corrupted Crystal'])]);rt=ShopRuntime(env)
        with rt.active():
            host=next(i for i in rt.inventory.getItems() if i.entry['id']=='Pan');gem=host.getGemsNoNull()[0]
            group=[dict(center_uid=host.entry['_shop_uid'],ingredient_uids=[gem.entry['_shop_uid']])]
        env.set_active_fusions(group);advance(env)
        self.assertEqual(env.owned()['Pandamonium'],1);self.assertEqual(env.owned()['Corrupted Crystal'],0)
    def test_zero_hearts_prevents_pending_fusion_from_materializing(self):
        from dataclasses import replace
        env=fixture([('Wooden Sword',0,0),('Whetstone',0,1)]);env.progress=replace(env.progress,round=5,losses=4,hearts=1)
        env.set_active_fusions(intent(env,'Wooden Sword','Whetstone'));env.end_shop();env.settle(False)
        self.assertTrue(env.progress.terminated);self.assertEqual(env.owned()['Hero Sword'],0)


class JointPlacementChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from backpack_v2.solver import load_solver_context
        from backpack_v2.shop_catalog import ROOT
        torch.set_num_threads(1)
        cls.ctx=load_solver_context(surrogate_ckpt=ROOT/'output/backpack_v2/checkpoints/surrogate_v4_best.pt',policy_ckpt=ROOT/'output/backpack_v2/checkpoints/policy_v4.pt',device='cpu',n_threads=2,allow_missing=False)
        prepare_shop_solver()
    def solve_and_craft(self,entries,base,parts,fused):
        from backpack_v2.late_oracle import _board
        env=fixture(entries);group=intent(env,base,*parts);source=env.inventory_state()
        result=place_inventory(env,[_board([('Wooden Sword',0,0)])],ctx=self.ctx,seed=17,speed='round',budget_s=1.5,active_fusions=group)
        self.assertTrue(result['fusion_constraints']['satisfied'],result.get('fusion_constraints'));check_gem_inventory(result['board'],source)
        self.assertTrue(satisfied(env.inventory_state(),group));self.assertGreater(result['total_sims'],0)
        env.end_shop();self.assertEqual(len(env.pending_fusions),1);env.settle(True)
        self.assertEqual(env.owned()[fused],1);return env
    def test_two_body_fusion_from_separated_inventory(self):
        self.solve_and_craft([('Wooden Sword',0,0),('Whetstone',4,6)],'Wooden Sword',['Whetstone'],'Hero Sword')
    def test_three_body_fusion_duplicate_parts_are_distinct(self):
        self.solve_and_craft([('Goobert',0,0),('Fly Agaric',4,6),('Fly Agaric',4,7)],'Goobert',['Fly Agaric','Fly Agaric'],'Poison Goobert')
    def test_catalyst_joint_placement_keeps_catalyst_uid(self):
        env=fixture([('Piggybank',0,0)],stored=('Hammer',));g=intent(env,'Piggybank','Hammer');hammer=g[0]['ingredient_uids'][0]
        env.set_active_fusions(g);board,info=arrange(env.inventory_state(),env.inventory_state(),g,seconds=.8)
        self.assertTrue(info['satisfied']);env.adopt_layout(board);advance(env)
        self.assertEqual(env.owned()['Coins'],1);self.assertTrue(any(e['_shop_uid']==hammer for e in env.items+env.storage))
    def test_three_ingredients_all_neighbor_the_same_center(self):
        env=fixture([],stored=('Poison Goobert','Light Goobert','Steel Goobert','Blood Goobert'))
        g=intent(env,'Poison Goobert','Light Goobert','Steel Goobert','Blood Goobert');env.set_active_fusions(g)
        board,info=arrange(env.inventory_state(),env.inventory_state(),g,seconds=1.)
        self.assertTrue(info['satisfied']);env.adopt_layout(board);advance(env)
        self.assertEqual(env.owned()['Rainbow Goobert'],1)

    def test_multiple_groups_are_placed_jointly(self):
        env=fixture([('Wooden Sword',0,0),('Whetstone',4,6),('Piggybank',0,3)],stored=('Hammer',))
        g=intent(env,'Wooden Sword','Whetstone')+intent(env,'Piggybank','Hammer');env.set_active_fusions(g)
        board,info=arrange(env.inventory_state(),env.inventory_state(),g,seconds=1.)
        self.assertTrue(info['satisfied']);check_gem_inventory(board,env.inventory_state());env.adopt_layout(board);advance(env)
        self.assertEqual(env.owned()['Coins'],1);self.assertEqual(env.owned()['Hero Sword'],1)
    def test_impossible_geometry_does_not_change_inventory(self):
        env=LiveShopEnv();env.items=[e for e in env.items if e['id']=='Leather Bag'][:1]
        env.storage=[env._entry('Goobert'),env._entry('Fly Agaric'),env._entry('Fly Agaric')]
        g=intent(env,'Goobert','Fly Agaric','Fly Agaric');before=deepcopy(env.inventory_state());board,info=arrange(before,before,g,seconds=.5)
        self.assertIsNone(board);self.assertEqual(info['status'],'infeasible_current_bags');self.assertEqual(before,env.inventory_state())
    def test_time_limit_is_not_reported_as_geometric_impossibility(self):
        env=fixture([('Wooden Sword',0,0),('Whetstone',4,6)]);g=intent(env,'Wooden Sword','Whetstone')
        _,info=arrange(env.inventory_state(),env.inventory_state(),g,seconds=0)
        self.assertEqual(info['status'],'time_limit')


class DynamicTypeChecks(unittest.TestCase):
    def test_original_source_multiplicity_and_persistence(self):
        env=fixture([('Wooden Sword',0,0),('Whetstone',0,1),('Whetstone',1,1)]);rt=ShopRuntime(env)
        with rt.active():
            item=next(i for i in rt.inventory.getItems() if i.entry['id']=='Wooden Sword');sources=[i for i in rt.inventory.getItems() if i.entry['id']=='Whetstone'];t=next(i for i in range(32) if not item.hasType(i))
            item.addDynamicType(t,sources[0]);item.addDynamicType(t,sources[1]);item.removeDynamicType(t,sources[0]);self.assertTrue(item.hasType(t));rt.flush();uid=item.entry['_shop_uid']
        rt=ShopRuntime(env)
        with rt.active():
            item=rt.item(next(e for e in env.items if e['_shop_uid']==uid));other=rt.item(sources[1].entry)
            self.assertTrue(item.hasType(t));item.removeDynamicType(t,other);self.assertFalse(item.hasType(t))
    def test_original_cross_item_callback_that_previously_rejected_previews(self):
        env=fixture([],stored=('Sun Armor','Oil Lamp'));rt=ShopRuntime(env)
        with rt.active():
            source=rt.item(env.storage[0]);target=rt.item(env.storage[1])
            self.assertTrue(target.hasType(source.Type.Fire));source.onAffectedItemAdded(target,0)
            self.assertTrue(target.hasDynamicType(source.Type.Holy,source))
            source.onAffectedItemRemoved(target,0);self.assertFalse(target.hasDynamicType(source.Type.Holy,source))

    def test_static_type_not_converted_into_dynamic_type(self):
        env=fixture([('Wooden Sword',0,0)]);rt=ShopRuntime(env)
        with rt.active():
            item=next(i for i in rt.inventory.getItems() if i.entry['id']=='Wooden Sword');t=item.descriptor.types[0]
            item.addDynamicType(t,item);self.assertNotIn(t,item.dynamicTypes);item.removeDynamicType(t,item);self.assertTrue(item.hasType(t))


class RankedPoolChecks(unittest.TestCase):
    def test_original_boundaries_and_no_fake_bronze(self):
        self.assertEqual(boundaries(),(0,50,120,200,300));self.assertEqual([tier_of(x) for x in (0,49.9,50,120,200,300,850)],[1,1,2,3,4,5,5])
        for x in (-1,float('nan')):
            with self.assertRaises(ValueError):tier_of(x)
    def test_role_assignment_does_not_depend_on_rating_or_round(self):
        from backpack_v2.purchase_pool import seed_for
        for group in ('player:a','player:b','run:c'):
            n=seed_for('stage3.2-whole-game-v1',group)%10;self.assertEqual(role_of(group),'search' if n<5 else 'fitness' if n<8 else 'confirmation')
    def test_missing_tier_never_borrows_other_tiers(self):
        with self.assertRaises(ValueError):repository([],1)
