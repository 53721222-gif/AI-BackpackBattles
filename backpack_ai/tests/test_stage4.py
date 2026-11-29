import copy
import json
import random
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from backpack_ai.board import validate_layout,to_engine_lineup
from backpack_ai.budget import race,confirm,battle
from backpack_ai.experiment import group_key,audit_manifest
from backpack_ai.lns import Geometry,improve,repair
from backpack_ai.provenance import inventory,unpositioned,digest
from backpack_ai.repair_policy import recovery_example,RepairPolicy,collate,encode
from backpack_ai.semantics import check_snapshot
from backpack_ai.static_rules import predicate
from backpack_ai.value import LayoutValue,value_features,collate as value_collate
from engine.data import load_items,load_characters
from simulator.gd_core_engine import runtime_data,kernel,GDCoreEngine


class Stage4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.db=load_items();cls.chars=load_characters();cls.runtime=runtime_data()
        cls.index={n:i+1 for i,n in enumerate(sorted(cls.db))}
        cls.geo=Geometry(cls.db,cls.runtime)

    def state(self):
        return {'character':'Ranger','round':5,'health_override':70,'snapshot_stamina':5,
                'base_max_stamina':5,'class_modifiers':{'stamina':5},'items':[
            {'id':'Leather Bag','at':[1,1],'r':0},
            {'id':'Wooden Sword','at':[1,1],'r':0,'gems':['Chipped Ruby',None]},
            {'id':'Carrot','at':[1,2],'r':0},
            {'id':'Carrot','at':[2,2],'r':0},
            {'id':'Leather Bag','at':[1,3],'r':0}]}

    def test_cold_search_position_independence_and_bindings(self):
        state=self.state();other=copy.deepcopy(state)
        for e in other['items']:e['at']=[999,-999];e['r']=270
        a,ma=improve(state,self.db,self.runtime,seed=17,seconds=10,max_operations=40,count=8)
        b,mb=improve(other,self.db,self.runtime,seed=17,seconds=10,max_operations=40,count=8)
        self.assertEqual(a,b)
        self.assertEqual(ma['operations'],40)
        for layout in a:
            self.assertTrue(validate_layout(layout['items'],self.db).valid)
            self.assertEqual(inventory(state['items']),inventory(layout['items']+layout['storage']))
            self.assertFalse(any(e['id']=='Leather Bag' for e in layout['storage']))

    def test_all_search_operators_preserve_legal_inventory(self):
        state=self.state()
        _,meta=improve(state,self.db,self.runtime,seed=12,seconds=10,max_operations=100)
        self.assertTrue({'construct','move','swap','cluster','bag','storage'}<=set(meta['operations_by_type']))
        for trace in meta['traces']:
            check_snapshot(trace['layout'],state,self.db,self.geo.required)

    def test_bad_anchor_swap_is_rejected_without_crash(self):
        es=[unpositioned(e) for e in self.state()['items']]
        fixed={0:self.state()['items'][0],1:{**es[1],'at':[6,8],'r':0}}
        self.assertIsNone(repair(es,self.geo,random.Random(1),time.monotonic()+1,fixed=fixed))

    def test_storage_can_deliberately_bench_an_item_that_fits(self):
        s=self.state();es=[unpositioned(e) for e in s['items']]
        packed=repair(es,self.geo,random.Random(1),time.monotonic()+5,force_storage=[1])
        self.assertIsNotNone(packed)
        self.assertEqual(packed[1][1]['id'],'Wooden Sword')
        self.assertEqual(packed[1][1]['gems'],['Chipped Ruby',None])
        self.assertIsNone(repair(es,self.geo,random.Random(1),time.monotonic()+5,force_storage=[0]))

    def test_static_predicate_types_and_unknown(self):
        self.assertIs(predicate(self.db,'Pan','Carrot'),True)
        self.assertIs(predicate(self.db,'Pan','Wooden Sword'),False)
        self.assertIs(predicate(self.db,'Fanny Pack','Wooden Sword',bag=True),True)
        self.assertIs(predicate(self.db,'Fanny Pack','Leather Bag',bag=True),False)
        self.assertIsNone(predicate(self.db,'Wooden Sword','Carrot'))
        fake={'a':{'behavior':{'methods':{'canAffect':'def canAffect(_item, item):\n    return item.dynamic_side_effect()'}}},'b':{}}
        self.assertIsNone(predicate(fake,'a','b'))

    def test_snapshot_stats_not_changed_by_storage(self):
        state=self.state();layout=copy.deepcopy(state)
        layout['storage']=[layout['items'].pop(-2)]
        check_snapshot(layout,state,self.db,self.geo.required)
        layout['health_override']=100
        with self.assertRaisesRegex(ValueError,'snapshot context'):check_snapshot(layout,state,self.db)

    def test_race_shared_schedule_and_independent_confirmation(self):
        layouts=[{'items':[],'method':str(i)} for i in range(4)]
        pool=[{'round':1,'character':'Ranger','name':str(i)} for i in range(5)]
        calls=[]
        def fake(layout,opp,db,chars,seed,deadline):
            calls.append((layout['method'],opp['name'],seed))
            return int(layout['method'])>=2,{}
        _,report=race(layouts,pool,{}, {},stages=(2,4),seed=23,battle_fn=fake)
        self.assertEqual(report['results'][0]['fights'],2)
        self.assertEqual(report['results'][2]['fights'],4)
        for offset in range(0,8,4):self.assertEqual(len({c[1:] for c in calls[offset:offset+4]}),1)
        selection_seeds={s for _,_,s in calls}
        calls.clear();r=confirm(layouts[2],pool,{}, {},seed=1000026,fights=3,battle_fn=fake)
        self.assertFalse(selection_seeds & {s for _,_,s in calls})
        self.assertEqual(r['fights'],3)

    def test_partial_round_is_not_a_label_or_selection_advantage(self):
        calls=0
        def fake(*args):
            nonlocal calls
            calls+=1
            if calls==2:raise TimeoutError()
            return 1,{}
        layouts=[{'items':[],'method':str(i)} for i in range(3)]
        winner,report=race(layouts,[{'character':'Ranger'}],{}, {},battle_fn=fake)
        self.assertEqual(winner,layouts[0])
        self.assertEqual(report['discarded_partial_round_fights'],1)
        self.assertTrue(all(r['fights']==0 and r['win_rate'] is None for r in report['results']))

    def test_confirmation_timeout_is_not_a_loss(self):
        def fake(*args):raise TimeoutError()
        r=confirm({},[{'character':'Ranger'}],{}, {},battle_fn=fake)
        self.assertEqual(r['fights'],0);self.assertIsNone(r['win_rate'])

    def test_engine_cooperative_deadline_does_not_make_winner(self):
        s=self.state();lu=to_engine_lineup(s,character=s['character'],round_no=s['round'])
        engine=GDCoreEngine(lu,lu,self.db,self.chars,seed=1)
        with self.assertRaises(TimeoutError):engine.run(wall_deadline=time.monotonic()-1)
        self.assertFalse(engine.combat.fight_ended)

    def test_original_rage_restart_is_absolute(self):
        k=kernel();ctx=k['CoreContext'](1,None);c=k['CoreCharacter'](ctx,k['CoreCharacter'].ID.PLAYER)
        c.startBattleRage(None,1.)
        for _ in range(25):c.tickPhysicsTimers(1/60)
        c.startBattleRage(None,2.)
        self.assertEqual(c._rage_eng,2.)
        c.tickPhysicsTimers(1/60);self.assertEqual(c._rage_left,2.)

    def test_global_rng_and_instance_table_are_reset_per_battle(self):
        from gd_core_py._rt import _math_rng,_gid,_GID_CUR
        s=self.state();lu=to_engine_lineup(s,character=s['character'],round_no=s['round'])
        GDCoreEngine(lu,lu,self.db,self.chars,seed=123)
        first=_math_rng().randi()
        for _ in range(50):_gid(object());_math_rng().randi()
        inflated=len(_GID_CUR[0][2])
        GDCoreEngine(lu,lu,self.db,self.chars,seed=123)
        self.assertEqual(first,_math_rng().randi())
        self.assertLess(len(_GID_CUR[0][2]),inflated)

    def test_policy_reads_board_and_restores_equivalent_instances(self):
        s=self.state();es=[unpositioned(e) for e in s['items']]
        record={'items':[self.index[e['id']] for e in es], 'entries':es,'class':1,'round':5,
                'targets':[[*e['at'],e['r']//90] for e in s['items']]}
        row,mask,truth=recovery_example(record,self.geo,self.index,random.Random(2))
        self.assertTrue(np.all(~truth|mask))
        self.assertEqual(mask.shape[-1],253)
        model=RepairPolicy(len(self.index)).eval()
        with torch.no_grad():
            pred=model(*collate([row],'cpu'))
            changed=list(row);changed[3]=row[3].copy();changed[3][1,6,8]=1
            other=model(*collate([changed],'cpu'))
        self.assertEqual(tuple(pred.shape),(1,len(es),253))
        self.assertGreater(float((pred-other).abs().max()),0)

    def test_v3_value_exposes_types_and_predicate_validity(self):
        s=self.state();model=LayoutValue(len(self.index),version=3).eval()
        f=value_features(s,self.db,self.runtime,self.index,model)
        with torch.no_grad():out=model(*value_collate([f],'cpu'))
        self.assertEqual(tuple(out.shape),(1,))
        self.assertEqual(f[2].shape[-1],model.node.in_features)
        self.assertGreater(f[2].shape[-1],35)

    def test_small_extreme_samples_do_not_create_confident_preferences(self):
        from backpack_ai.value import confident_preferences
        targets=torch.tensor([0.,1.])
        self.assertFalse(bool(confident_preferences(targets,torch.tensor([1.,1.])).any()))
        self.assertTrue(bool(confident_preferences(targets,torch.tensor([64.,64.]))[0,1]))

    def test_grouping_prefers_player_and_falls_back_to_run(self):
        self.assertEqual(group_key({'player_id':'x'}),'player:x')
        self.assertEqual(group_key({'corpus_key':'z'}),'run:z')

    def test_split_audit_uses_reference_index_without_opening_test_boards(self):
        from backpack_ai.provenance import atomic_json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);s={'run':'r','group':'g','name':'r:1','split':'train','items':[{'id':'Leather Bag'}]}
            m={'seed':1,'run_groups':{'r':'g'},'run_roles':{'r':'train'},'states':[s],
               'counts':{'train':1,'development':0,'validation':0,'test':0}}
            m['split_digest']=digest({k:m[k] for k in ('seed','run_groups','run_roles','states')})
            atomic_json(root/'manifest.json',m)
            atomic_json(root/'opponents.json',{'split_digest':m['split_digest'],'snapshots':[]})
            atomic_json(root/'references-index.json',{'split_digest':m['split_digest'],'roles':{'r:1':'train'}})
            (root/'references-train.json').write_text('unopened')
            (root/'references-test.json').write_text('sealed')
            read_text=Path.read_text
            def guarded(path,*a,**kw):
                if path.name in ('references-test.json','references.json'):raise AssertionError('test board opened')
                return read_text(path,*a,**kw)
            with patch.object(Path,'read_text',guarded):self.assertTrue(audit_manifest(root)['passed'])

    def test_formal_test_cannot_be_partial_or_use_legacy_model(self):
        from backpack_ai.stage4 import evaluate_search
        with patch('backpack_ai.stage4.sources',return_value=({'states':[]},[])):
            with self.assertRaisesRegex(ValueError,'formal test'):
                evaluate_search('unused','unused',role='test',limit=1)

    def test_teacher_rejects_stale_or_incomplete_gate(self):
        from backpack_ai.stage4 import require_gate
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'gate.json';p.write_text(json.dumps({'passed':True,'fingerprints':{'rules':'old'}}))
            with self.assertRaises(ValueError):require_gate(p)

    def test_expansion_requires_a_measured_development_milestone(self):
        from backpack_ai.stage4 import generate_teacher
        with patch('backpack_ai.stage4.require_gate',return_value={}),patch('backpack_ai.stage4.sources',return_value=({},[])):
            with self.assertRaisesRegex(ValueError,'milestone-report'):
                generate_teacher('unused','unused','unused',train_limit=512)

    def test_legacy_weights_work_online_but_not_in_isolated_experiment(self):
        from backpack_ai.model import LayoutPolicy
        from backpack_ai.repair_policy import PolicyAdapter
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'legacy.pt'
            torch.save({'item_to_idx':self.index,'model':LayoutPolicy(len(self.index)).state_dict()},p)
            with self.assertRaisesRegex(ValueError,'provenance'):
                PolicyAdapter(p,self.db,self.runtime,self.state(),split_digest='locked')
            adapter=PolicyAdapter(p,self.db,self.runtime,self.state())
            self.assertEqual(adapter.kind,'legacy-layout-policy')

    def test_nonfinite_budget_and_impossible_bag_area_are_explicit(self):
        for budget in (float('nan'),float('inf'),0):
            with self.assertRaises(ValueError):improve(self.state(),self.db,self.runtime,seconds=budget)
        s=self.state();s['items']=[{'id':'Leather Bag'} for _ in range(16)]
        with self.assertRaisesRegex(ValueError,'63'):improve(s,self.db,self.runtime)

    def test_repair_resume_matches_uninterrupted_training(self):
        from backpack_ai.repair_policy import train_repair
        from backpack_ai.provenance import atomic_json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);states=[];roles={};groups={};record_rows=[]
            state=self.state()
            for run,role in [('a','train'),('b','validation')]:
                roles[run]=role;groups[run]=run
                states.append({'run':run,'name':run+':5','group':run,'split':role,
                               'items':[unpositioned(e) for e in state['items']]})
                record_rows.append({'run':run,'split':role,'class':1,'round':5,
                    'items':[self.index[e['id']] for e in state['items']],
                    'entries':[unpositioned(e) for e in state['items']],
                    'targets':[[*e['at'],e['r']//90] for e in state['items']]})
            m={'seed':1,'run_roles':roles,'run_groups':groups,'states':states,
               'counts':{'train':1,'validation':1,'development':0,'test':0}}
            m['split_digest']=digest({k:m[k] for k in ('seed','run_groups','run_roles','states')})
            atomic_json(root/'manifest.json',m)
            atomic_json(root/'opponents.json',{'split_digest':m['split_digest'],'snapshots':[]})
            atomic_json(root/'references-index.json',{'split_digest':m['split_digest'],'roles':{s['name']:s['split'] for s in states}})
            for role in ('train','validation'):(root/f'references-{role}.json').write_text('not read')
            cache=root/'cache.jsonl'
            cache.write_text(''.join(json.dumps({**r,'split_digest':m['split_digest']})+'\n' for r in record_rows))
            atomic_json(str(cache)+'.meta.json',{'kind':'repair-corpus-v1','split_digest':m['split_digest'],
                'experiment':str(root),'item_to_idx':self.index})
            full=root/'full.pt';resumed=root/'resumed.pt'
            train_repair(cache,full,epochs=2,batch_size=1,device='cpu',seed=5)
            train_repair(cache,resumed,epochs=1,batch_size=1,device='cpu',seed=5)
            train_repair(cache,resumed,epochs=1,batch_size=1,device='cpu',seed=5,resume=True)
            a=torch.load(full,weights_only=False);b=torch.load(resumed,weights_only=False)
            self.assertEqual(a['history'],b['history'])
            for key in a['last_model']:torch.testing.assert_close(a['last_model'][key],b['last_model'][key],rtol=0,atol=0)
            with self.assertRaisesRegex(ValueError,'seed mismatch'):
                train_repair(cache,resumed,epochs=1,device='cpu',seed=6,resume=True)


if __name__=='__main__':unittest.main()
