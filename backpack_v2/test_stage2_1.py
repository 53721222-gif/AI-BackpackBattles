import ast
from collections import Counter
from copy import deepcopy
import multiprocessing as mp
from pathlib import Path
import random
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from backpack_v2.board_ops import is_valid_layout_fast,item_occ_mask
from backpack_v2.gems import check_gem_inventory
from backpack_v2.late_oracle import _board
from backpack_v2.resource_repair21 import (consensus,gem_bundle,retile_speed_bags,
                                          ResourceRepair21,RepairWorker,profiles)
from backpack_v2.semantics import get_catalog


def empty_log(board,damage_index=None):
    items=[dict(activations=0,mini_activations=0,damage=100 if i==damage_index else 0,
                healing=0,produced={},spend_events={},stamina_failure_seconds=0.) for i,e in enumerate(board['items'])]
    return dict(observed_s=15,items=items,cost_groups=[])


def sleepy_worker(pipe):
    pipe.send(dict(type='ready'));pipe.recv();time.sleep(10)


class Stage21Checks(unittest.TestCase):
    def test_duplicate_gems_share_host_and_no_good_ignores_slot_permutations(self):
        b=_board([('War Scythe',0,0),('Chipped Topaz',0,4),('Chipped Topaz',0,5),('Chipped Topaz',0,6)])
        i=12;logs=[empty_log(b,i) for _ in range(4)]
        a,info=gem_bundle(b,logs,profiles(),{},{i:1.},'tempo',random.Random(8),time.monotonic()+2)
        self.assertIsNotNone(a);check_gem_inventory(a,b)
        self.assertEqual(Counter(a['items'][i]['gems'])['Chipped Topaz'],3)
        self.assertEqual(info['moves'],3)
        c,second=gem_bundle(b,logs,profiles(),{},{i:1.},'tempo',random.Random(8),time.monotonic()+2,[info['assignment']])
        self.assertIsNotNone(c);check_gem_inventory(c,b)
        self.assertLess(Counter(c['items'][i]['gems'])['Chipped Topaz'],3)

    def test_duplicate_resource_gems_choose_generic_host_power(self):
        b=_board([('War Scythe',0,0),('King Goobert',0,4),('Corrupted Crystal',4,2),('Corrupted Crystal',4,3)])
        logs=[empty_log(b,12) for _ in range(4)]
        a,info=gem_bundle(b,logs,profiles(),{'armor':1.},{12:1.},'supply',random.Random(2),time.monotonic()+2)
        self.assertIsNotNone(a);check_gem_inventory(a,b)
        host=next(e for e in a['items'] if e['id']=='King Goobert')
        self.assertEqual(host['gems'].count('Corrupted Crystal'),2)
        self.assertLessEqual(info['moves'],3)

    def test_single_fight_noise_does_not_trigger_consensus(self):
        b=_board([('Wooden Sword',0,0)])
        logs=[empty_log(b) for _ in range(4)]
        event=dict(kind='stamina',index=12,resources={'stamina':1.},target='self',priority=3.)
        with patch('backpack_v2.resource_repair21.gaps',side_effect=[[event],[],[],[]]):
            requests,_,_=consensus(b,logs,profiles())
        self.assertFalse(requests)
        with patch('backpack_v2.resource_repair21.gaps',side_effect=[[event],[event],[event],[]]):
            requests,_,_=consensus(b,logs,profiles())
        self.assertEqual(len(requests),1);self.assertEqual(requests[0]['agreeing_fights'],3)

    def test_optional_secondary_resource_sink_is_not_zero_trigger_core(self):
        b=_board([('Mana Orb',0,0)]);logs=[empty_log(b) for _ in range(4)]
        event=dict(kind='conditional_cost',index=12,group_id='x',resources={'mana':1.},target='self',priority=2.)
        for log in logs:
            log['items'][12]['produced']={'mana':4}
            log['cost_groups']=[dict(id='x',item_index=12,requirements={'mana':35},target='self',shortage_seconds={'mana':15})]
        with patch('backpack_v2.resource_repair21.gaps',return_value=[event]):
            requests,_,_=consensus(b,logs,profiles())
        self.assertFalse(requests)

    def test_local_bag_retile_preserves_body_and_exact_coverage(self):
        import json
        b=json.loads(Path('output/backpack_v2/stage2_1/boards.json').read_text())['boards']['returned']
        cat=get_catalog();i=next(i for i,e in enumerate(b['items']) if e['id']=='War Scythe')
        a,info=retile_speed_bags(b,[i],random.Random(7),time.monotonic()+2)
        self.assertIsNotNone(a,info);check_gem_inventory(a,b)
        self.assertTrue(is_valid_layout_fast(a['items'],a['storage']))
        def coverage(board):
            mask=0
            for e in board['items']:
                sp=cat.spec_of(e['id'])
                if sp.is_bag:mask |= item_occ_mask(sp,*e['at'],e.get('r',0))
            return mask
        self.assertEqual(coverage(a),coverage(b))
        self.assertEqual([e for e in a['items'] if not cat.spec_of(e['id']).is_bag],
                         [e for e in b['items'] if not cat.spec_of(e['id']).is_bag])

    def test_real_worker_can_be_cancelled_before_slow_task_finishes(self):
        import backpack_v2.resource_repair21 as module
        parent,child=mp.get_context('spawn').Pipe();p=mp.get_context('spawn').Process(target=sleepy_worker,args=(child,),daemon=True)
        p.start();child.close();self.assertTrue(parent.poll(15));self.assertEqual(parent.recv()['type'],'ready')
        worker=RepairWorker();worker.process=p;worker.connection=parent
        try:
            with patch.object(module,'_WORKER',worker):
                start=time.monotonic();engine=ResourceRepair21(seed=1)
                result=engine.propose_early(_board([('Wooden Sword',0,0)]),[],deadline=start+.15)
                self.assertLess(time.monotonic()-start,.7)
                self.assertEqual(result,[]);self.assertTrue(engine.records[0]['cancelled'])
                self.assertIsNone(worker.process)
        finally:worker.stop()

    def test_no_item_names_in_online_module(self):
        import backpack_v2.resource_repair21 as module
        tree=ast.parse(Path(module.__file__).read_text())
        literals={n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str)}
        self.assertFalse(literals & set(get_catalog().key_to_idx))

    def test_repair_runs_before_first_lns_round_and_never_in_early_game(self):
        from backpack_v2.lns import solve_board_lns
        from backpack_v2.stage0_benchmark import cold_exam
        order=[]
        class Probe:
            early=True
            def propose_early(self,*args,**kwargs):order.append('repair');return []
        def neighbors(*args,**kwargs):order.append('lns');return []
        for rnd in (6,16):
            b=_board([('Wooden Sword',0,0),('Garlic',1,1)]);b['round']=rnd
            order.clear()
            with patch('time.monotonic',return_value=0.),patch('backpack_v2.lns.generate_lns_neighbors',side_effect=neighbors):
                solve_board_lns(cold_exam(b),[b],time_budget_s=10,n_init_seeds=2,keep_init=3,
                    stage_fights=(2,3,4),n_threads=2,seed=8,guarded=True,resource_repair=Probe())
            self.assertIn('lns',order)
            if rnd==6:self.assertNotIn('repair',order)
            else:self.assertLess(order.index('repair'),order.index('lns'))

    def test_worker_exits_after_first_duplicate_layout(self):
        import backpack_v2.resource_repair21 as module
        b=_board([('Wooden Sword',0,0)]);messages=[]
        pipe=SimpleNamespace(send=lambda x:messages.append(x))
        sim=SimpleNamespace(run_diagnostic=lambda *a,**k:(SimpleNamespace(timed_out=False,formal_ev_capped=False),empty_log(b)))
        request=dict(kind='tempo',index=12,resources={},target='self',priority=5.)
        with patch.object(module,'get_simulator',return_value=sim),patch.object(module,'consensus',return_value=([request],{},{12:1.})),\
             patch.object(module,'gem_bundle',return_value=(deepcopy(b),dict(moves=0,assignment={}))) as gem,\
             patch.object(module,'retile_speed_bags',side_effect=lambda board,*a,**k:(board,dict(status='unchanged'))):
            info=module._work(dict(board=b,seed=17,opponents=[(b,i) for i in range(4)],deadline=time.monotonic()+2),pipe)
        self.assertEqual(gem.call_count,1)
        self.assertEqual(info['duplicates'],1)
        self.assertEqual(info['attempted_bundles'],1)
        self.assertEqual(info['proposals'],[])

    def test_empty_socket_padding_is_not_new_physical_layout(self):
        from backpack_v2.resource_repair21 import proposal_key
        from native_sim.sim import get_simulator
        a=_board([('Wooden Sword',0,0)]);b=deepcopy(a)
        b['items'][12]['gems']=[None]
        self.assertEqual(proposal_key(a),proposal_key(b))
        sim=get_simulator()
        self.assertEqual(bytes(sim.run_one(a,a,seed=78)),bytes(sim.run_one(b,a,seed=78)))


if __name__=='__main__':unittest.main()
