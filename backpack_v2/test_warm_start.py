from copy import deepcopy
import inspect
import random
import time
import unittest
import json
from pathlib import Path
from unittest.mock import patch

from backpack_v2.board_ops import is_valid_layout_fast,strip_for_entry
from backpack_v2.gems import check_gem_inventory
from backpack_v2.late_oracle import _board
from backpack_v2.solver import solve_state,SolverContext
from backpack_v2.warm_start import reconcile_inventory,inherited_seeds,fill_empty_sockets


class WarmStartChecks(unittest.TestCase):
    def test_survivors_keep_geometry_but_current_context_wins(self):
        prev=_board([('Wooden Sword',0,0),('Garlic',1,1)])
        state={**deepcopy(prev),'round':13,'health_override':300,'snapshot_stamina':8,
               'items':[strip_for_entry(e,keep_placement=False) for e in prev['items']]}
        state['items'].append(dict(id='Blueberries',gems=[]))
        base,inserted,stats=inherited_seeds(state,prev,random.Random(1),time.monotonic()+2)
        self.assertEqual(base['health_override'],300);self.assertEqual(base['snapshot_stamina'],8)
        for e in prev['items']:
            self.assertTrue(any(n['id']==e['id'] and n.get('at')==e['at'] and n.get('r',0)==e.get('r',0) for n in base['items']))
        self.assertTrue(is_valid_layout_fast(inserted['items'],inserted['storage']))
        check_gem_inventory(base,state);check_gem_inventory(inserted,state)
        self.assertEqual(stats['new'],1)

    def test_sold_or_consumed_item_and_unowned_gem_are_not_resurrected(self):
        prev=_board([('Wooden Sword',0,0,['Chipped Topaz']),('Garlic',1,1)])
        state={**prev,'items':[strip_for_entry(e,keep_placement=False) for e in prev['items'] if e['id']!='Wooden Sword']}
        entries,loose,stats=reconcile_inventory(state,prev)
        self.assertFalse(any(e['id']=='Wooden Sword' for e in entries));self.assertEqual(loose,[])
        self.assertEqual(stats['removed'],1)

    def test_same_item_duplicates_use_instance_ids_and_current_growth(self):
        prev=_board([('Wooden Sword',0,0),('Wooden Sword',0,2)])
        prev['items'][-2]['instance_id']='a';prev['items'][-1]['instance_id']='b'
        state={**prev,'items':[strip_for_entry(e,keep_placement=False) for e in prev['items'] if e.get('instance_id')!='a']}
        state['items'][-1]['crafted']=True
        entries,_,stats=reconcile_inventory(state,prev)
        survivor=next(e for e in entries if e.get('instance_id')=='b')
        self.assertEqual(survivor['at'],[0,2]);self.assertTrue(survivor['crafted'])
        self.assertEqual(stats['removed'],1)

    def test_future_positions_are_not_used_and_previous_is_not_mutated(self):
        prev=_board([('Wooden Sword',0,0)])
        original=deepcopy(prev);state=deepcopy(prev);state['items'][-1]['at']=[5,8]
        entries,_,_=reconcile_inventory(state,prev)
        self.assertEqual(entries[-1]['at'],[0,0]);self.assertEqual(prev,original)

    def test_previous_gems_preserved_when_owned_new_gems_can_fill(self):
        prev=_board([('War Scythe',0,0,['Chipped Topaz'])])
        state={**prev,'items':[strip_for_entry(e,keep_placement=False) for e in prev['items']],
               'gem_pool':['Chipped Topaz','Flawless Sapphire']}
        base,inserted,_=inherited_seeds(state,prev,random.Random(1),time.monotonic()+2)
        filled=fill_empty_sockets(inserted)
        check_gem_inventory(filled,state)
        weapon=next(e for e in filled['items'] if e['id']=='War Scythe')
        self.assertEqual(weapon['gems'].count('Chipped Topaz'),2)
        self.assertIn('Flawless Sapphire',weapon['gems'])

    def test_cross_run_start_is_rejected(self):
        p=_board([('Wooden Sword',0,0)]);p['run']='one';s={**p,'run':'two'}
        with self.assertRaisesRegex(ValueError,'another run'):reconcile_inventory(s,p)

    def test_standalone_owned_gem_keeps_its_old_location(self):
        prev=_board([('Wooden Sword',0,0),('Chipped Amethyst',1,1)])
        state={**deepcopy(prev),'items':[strip_for_entry(e,keep_placement=False) for e in prev['items']]}
        base,_,stats=inherited_seeds(state,prev,random.Random(3),time.monotonic()+2)
        gem=next(e for e in base['items'] if e['id']=='Chipped Amethyst')
        self.assertEqual(gem['at'],[1,1]);self.assertEqual(stats['kept_loose_gem_positions'],1)
        check_gem_inventory(base,state)

    def test_survivor_order_including_loose_gems_is_preserved(self):
        prev=_board([('Garlic',1,1),('Chipped Amethyst',1,2),('Wooden Sword',0,0)])
        state={**deepcopy(prev),'items':[strip_for_entry(e,keep_placement=False) for e in reversed(prev['items'])]}
        base,_,_=inherited_seeds(state,prev,random.Random(8),time.monotonic()+2)
        self.assertEqual([(e['id'],e['at']) for e in base['items']],[(e['id'],e['at']) for e in prev['items']])
        check_gem_inventory(base,state)

    def test_new_bag_and_large_equipment_conserve_inventory(self):
        prev=_board([('Wooden Sword',0,0),('Garlic',1,1)])
        state={**deepcopy(prev),'items':[strip_for_entry(e,keep_placement=False) for e in prev['items']]}
        state['items'] += [dict(id='Fanny Pack',gems=[]),dict(id='War Scythe',gems=[])]
        base,inserted,stats=inherited_seeds(state,prev,random.Random(4),time.monotonic()+2)
        check_gem_inventory(base,state);check_gem_inventory(inserted,state)
        self.assertTrue(is_valid_layout_fast(inserted['items'],inserted['storage']))
        self.assertEqual(stats['new'],2)

    def test_unassessed_incumbent_is_not_reported_as_a_fake_win(self):
        b=_board([('Wooden Sword',0,0)]);b['rating']=None
        def no_race(candidates,*args,**kwargs):
            for c in candidates:self.assertIn(c.origin,('warm_base','warm_insert','empty_socket_fill','cold_restart','local_insert'))
            return 0
        with patch('backpack_v2.lns._advance_evaluations',side_effect=no_race) as race:
            r=solve_state(b,[b],ctx=SolverContext(n_threads=1),speed='quick',starting_board=b,budget_s=.5)
        self.assertTrue(race.called);self.assertIsNone(r['win_rate'])
        self.assertEqual(r['estimate_kind'],'surrogate_only');self.assertTrue(r['warm_start']['unassessed'])
        self.assertEqual(r['origin'],'warm_base')

    def test_dense_changed_bag_inventory_has_a_legal_geometry_fallback(self):
        from backpack_v2.warm_start import prepare_incremental
        fixture=json.loads(Path('output/backpack_v2/stage2_warm_start/bag-transition-regression.json').read_text())
        prepare_incremental();base,inserted,_=inherited_seeds(fixture['current'],fixture['previous'],
            random.Random(17),time.monotonic()+1.1)
        self.assertTrue(is_valid_layout_fast(base['items'],base['storage']))
        self.assertTrue(is_valid_layout_fast(inserted['items'],inserted['storage']))
        check_gem_inventory(base,fixture['current']);check_gem_inventory(inserted,fixture['current'])

    def test_default_cold_route_and_new_speed_dispatch(self):
        b=_board([('Wooden Sword',0,0)]);ctx=SolverContext()
        fake=lambda *a,**kw:dict(board=b,eval_count=1)
        with patch('backpack_v2.solver.solve_board_lns',side_effect=fake) as old:
            result=solve_state(b,[b],ctx=ctx)
        self.assertTrue(old.called);self.assertEqual(result['simulation_mode'],'live-1.1.9b')
        with patch('backpack_v2.warm_start.solve_incremental',side_effect=fake) as warm:
            solve_state(b,[b],ctx=ctx,speed='quick',starting_board=b)
        self.assertEqual(warm.call_args.kwargs['budget_s'],1.2)
        self.assertIs(warm.call_args.kwargs['previous'],b)
        self.assertIs(inspect.signature(solve_state).parameters['resource_repair'].default,False)


if __name__=='__main__':unittest.main()
