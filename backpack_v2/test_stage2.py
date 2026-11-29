"""Generic repairs: inventory, passive diagnostics, joint geometry and race safety."""
from copy import deepcopy
import random
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch,Mock

from backpack_v2.board_ops import assemble_for_sim,is_valid_layout_fast
from backpack_v2.gems import check_gem_inventory
from backpack_v2.late_oracle import _board
from backpack_v2.lns import resource_race_guard,solve_board_lns,_advance_evaluations,_TrackedCand
from backpack_v2.resource_repair import ResourceRepair,move_gem,joint_repack,profiles,prepare_groups
from backpack_v2.semantics import get_catalog
from backpack_v2.stage0_benchmark import cold_exam
from native_sim.sim import get_simulator


class StageTwoChecks(unittest.TestCase):
    def test_gem_transfer_preserves_displaced_and_loose_instances(self):
        for loose in (False,True):
            board=_board([('Wooden Sword',0,0,['Chipped Sapphire']),('Leather Armor',1,1,['Chipped Ruby'])])
            gem='Chipped Sapphire'
            if loose:
                board['items'][12]['gems']=[]
                board['items'].append(dict(id=gem,gems=[],at=[3,3],r=0))
            host=next(i for i,e in enumerate(board['items']) if e['id']=='Leather Armor')
            before=deepcopy(board)
            changed,removed=move_gem(board,gem,host)
            check_gem_inventory(changed,board)
            self.assertEqual(board,before)
            self.assertIn(gem,next(e for e in changed['items'] if e['id']=='Leather Armor')['gems'])
            self.assertEqual(removed is not None,loose)

    def test_joint_geometry_is_legal_and_inventory_conserved(self):
        board=_board([('Wooden Sword',0,0),('Garlic',1,1),('Banana',2,2)])
        board['storage']=[dict(id='Holy Spear',gems=[])]
        indices={i:4. for i,e in enumerate(board['items']) if e['id'] in ('Wooden Sword','Garlic')}
        for seed in (117,929):
            candidate,info=joint_repack(board,indices,random.Random(seed),deadline=time.monotonic()+2)
            self.assertIsNotNone(candidate,info)
            self.assertTrue(is_valid_layout_fast(candidate['items'],candidate['storage']))
            check_gem_inventory(candidate,board)

    def test_native_group_indices_follow_exact_godot_bag_sort(self):
        board=_board([('Djinn Lamp',0,3),('Garlic',1,1),('Wooden Sword',0,0)])
        random.Random(343).shuffle(board['items'])
        sim=get_simulator();real=sim.run_diagnostic;seen=[]
        def checked(player,opponent,**kwargs):
            for g in kwargs['groups']:
                profile=profiles()['items'][player['items'][g['item_index']]['id']]
                self.assertTrue(any(x['id']==g['id'] for x in profile['consume_groups']))
            seen.append(True)
            return real(player,opponent,**kwargs)
        engine=ResourceRepair(seed=8)
        packed=sim.pack_side(assemble_for_sim(board))
        with patch.object(sim,'run_diagnostic',side_effect=checked):
            engine.propose(board,packed,881,simulator=sim,deadline=time.monotonic()+2)
        self.assertEqual(seen,[True])

    def test_repair_cannot_win_by_surrogate_tie_or_unequal_fights(self):
        def c(outcomes,margin=0,repair=False):
            return SimpleNamespace(board={'_resource_repaired':repair},eval_count=len(outcomes),outcomes=outcomes,margins=[margin]*len(outcomes))
        original=c([1,0,1,0])
        tied=c([1,0,1,0],repair=True)
        winner=c([1,1,1,0],repair=True)
        short=c([1],repair=True)
        self.assertIs(resource_race_guard(tied,[original,tied],4),original)
        self.assertIs(resource_race_guard(winner,[original,winner],4),winner)
        self.assertIs(resource_race_guard(short,[original,short],4),original)

    def test_early_search_is_identical_with_repairs_enabled_fixed_work(self):
        board=_board([('Wooden Sword',0,0),('Garlic',1,1),('Banana',2,2)])
        board['round']=6
        source=cold_exam(board)
        options=dict(time_budget_s=5,n_init_seeds=2,keep_init=3,lns_pool_size=2,
                     lns_eval_top=2,stage_fights=(2,3,4),n_threads=2,seed=581,guarded=True)
        repair=ResourceRepair(seed=581)
        with patch('time.monotonic',return_value=0.):
            old=solve_board_lns(source,[board],**options)
            new=solve_board_lns(source,[board],resource_repair=repair,**options)
        self.assertEqual(old,new)
        self.assertEqual(repair.diagnostic_fights,0)

    def test_no_named_build_logic_in_production_module(self):
        import ast
        from pathlib import Path
        import backpack_v2.resource_repair as module
        tree=ast.parse(Path(module.__file__).read_text())
        literals={n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str)}
        self.assertFalse(literals & set(get_catalog().key_to_idx))

    def test_deadline_is_rechecked_after_candidate_packing(self):
        board=_board([('Wooden Sword',0,0)])
        clock=[0.]
        def pack(_):
            clock[0]=1.1
            return object()
        sim=SimpleNamespace(pack_side=pack,make_options=lambda **kw:object(),run_batch=Mock())
        candidate=_TrackedCand(board,(), 'control',0.)
        with patch('time.monotonic',side_effect=lambda:clock[0]):
            fights=_advance_evaluations([candidate],1,[(object(),11)],rnd=18,
                     below_master=False,n_threads=1,sim=sim,cat=get_catalog(),deadline=2.)
        self.assertEqual(fights,0)
        self.assertEqual(candidate.eval_count,0)
        sim.run_batch.assert_not_called()


if __name__=='__main__':unittest.main()
