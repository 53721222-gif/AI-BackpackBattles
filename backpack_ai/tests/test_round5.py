import copy
import json
import random
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from backpack_ai.board import is_bag,validate_layout
from backpack_ai.budget import CombatPool,battle,race
from backpack_ai.joint_policy import recovery_example,RunSampler,train_joint,KIND
from backpack_ai.lns import Geometry,improve,shortlist,repair
from backpack_ai.provenance import atomic_json,digest,unpositioned,inventory,fingerprints
from backpack_ai.round5 import paired_evidence,warm_teacher_job
from backpack_ai.round5_data import extended_roles,rank_band,audit_extension,extend_experiment
from backpack_ai.static_rules import predicate
from engine.data import load_items,load_characters
from simulator.gd_core_engine import runtime_data


class Round5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.db=load_items();cls.chars=load_characters();cls.rt=runtime_data()
        cls.geo=Geometry(cls.db,cls.rt);cls.index={n:i+1 for i,n in enumerate(sorted(cls.db))}

    def state(self):
        return {'character':'Ranger','round':5,'health_override':70,'snapshot_stamina':5,
            'base_max_stamina':5,'class_modifiers':{'stamina':5},'items':[
            {'id':'Leather Bag','at':[1,1],'r':0},
            {'id':'Wooden Sword','at':[1,1],'r':0,'gems':['Chipped Ruby',None]},
            {'id':'Carrot','at':[1,2],'r':0},
            {'id':'Carrot','at':[2,2],'r':0},
            {'id':'Leather Bag','at':[1,3],'r':0}]}

    def record(self):
        s=self.state()
        return {'run':'a','class':1,'round':5,'entries':[unpositioned(e) for e in s['items']],
            'items':[self.index[e['id']] for e in s['items']],
            'targets':[[*e['at'],e['r']//90] for e in s['items']]}

    def test_rank_thresholds_and_duplicate_role_inheritance(self):
        self.assertEqual(rank_band(549.99),'grandmaster');self.assertEqual(rank_band(550),'grandma')
        parent={'seed':1,'run_groups':{'old':'run:old'},'run_roles':{'old':'test'}}
        row={'corpus_key':'old','rating':560,'entry_version':'1.1.9','class':0,'rounds':[{'a':1}]}
        new={**row,'corpus_key':'new'}
        groups,roles,aliases,_,dups=extended_roles(parent,[new,row])
        self.assertEqual(roles['new'],'test');self.assertEqual(groups['new'],'run:old')
        self.assertEqual(aliases['new'],'old');self.assertEqual(len(dups),1)

    def test_cross_role_duplicate_content_is_rejected(self):
        parent={'seed':1,'run_groups':{'a':'a','b':'b'},'run_roles':{'a':'train','b':'test'}}
        row={'rating':550,'entry_version':'1.1.9','class':0,'rounds':[]}
        with self.assertRaisesRegex(ValueError,'cross-role'):
            extended_roles(parent,[{**row,'corpus_key':k} for k in ('a','b')])

    def test_extension_audit_detects_changed_frozen_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp)/'parent';child=Path(tmp)/'child';parent.mkdir();child.mkdir()
            s={'run':'x','name':'x:5','group':'g','split':'development','items':[{'id':'Leather Bag'}]}
            m={'seed':1,'run_roles':{'x':'development'},'run_groups':{'x':'g'},'states':[s],
               'counts':{'train':0,'validation':0,'test':0,'development':1}}
            m['split_digest']=digest({k:m[k] for k in ('seed','run_groups','run_roles','states')})
            for root in (parent,child):
                atomic_json(root/'manifest.json',m)
                atomic_json(root/'opponents.json',{'split_digest':m['split_digest'],'snapshots':[]})
                atomic_json(root/'references-index.json',{'split_digest':m['split_digest'],'roles':{'x:5':'development'}})
                for role in ('development','validation','test'):atomic_json(root/f'references-{role}.json',{'split_digest':m['split_digest'],'references':{}})
            c={**m,'parent_experiment':str(parent),'canonical_runs':{'x':'x'},'extension':{'new_runs':0,'rank_counts':{}}}
            atomic_json(child/'manifest.json',c)
            self.assertTrue(audit_extension(child)['passed'])
            c=copy.deepcopy(c);c['states'][0]['items'].append({'id':'Carrot'})
            c['split_digest']=digest({k:c[k] for k in ('seed','run_groups','run_roles','states')})
            atomic_json(child/'manifest.json',c)
            self.assertIn('changed frozen evaluation inventories',audit_extension(child)['errors'])

    def test_empty_and_bag_recovery_supervise_bags_first(self):
        for mode in ('empty','bags'):
            _,mask,truth=recovery_example(self.record(),self.geo,self.index,random.Random(2),mode)
            self.assertTrue(truth.any());self.assertFalse(mask[:,252].any())
            for i,e in enumerate(self.state()['items']):
                if not is_bag(self.db,e['id']):self.assertFalse(mask[i].any())
        _,mask,truth=recovery_example(self.record(),self.geo,self.index,random.Random(2),'local')
        self.assertFalse(mask[0].any());self.assertTrue(truth.any())

    def test_joint_bag_inference_is_used_and_inventory_survives(self):
        class Spy:
            joint_bags=True
            def __init__(self):self.bags=0
            def choose_next(spy,entries,active,stored,remaining,options,rng):
                i=next((i for i in remaining if options[i]),remaining[0])
                if is_bag(self.db,entries[i]['id']):spy.bags+=1
                return i,next(iter(options[i]),None)
        p=Spy();es=[unpositioned(e) for e in self.state()['items']]
        packed=repair(es,self.geo,random.Random(2),time.monotonic()+5,policy=p)
        self.assertIsNotNone(packed);self.assertEqual(p.bags,2)
        self.assertTrue(validate_layout(list(packed[0].values()),self.db).valid)
        self.assertEqual(inventory(es),inventory(list(packed[0].values())+list(packed[1].values())))

    def test_search_keeps_true_random_channel_with_policy_enabled(self):
        class Spy:
            def choose_next(spy,entries,active,stored,remaining,options,rng):
                i=remaining[0];return i,next(iter(options[i]),None)
        layouts,meta=improve(self.state(),self.db,self.rt,seed=7,count=16,seconds=10,max_operations=48,policy=Spy())
        self.assertTrue({'policy','heuristic','random'} <= {t['family'] for t in meta['traces']})
        self.assertTrue(all(validate_layout(x['items'],self.db).valid for x in layouts))

    def test_shortlist_does_not_drop_low_scored_storage_counterfactual(self):
        layouts=[]
        for i in range(12):
            s=copy.deepcopy(self.state());s['tag']=i
            if i==11:s['storage']=[s['items'].pop(2)]
            layouts.append(s)
        chosen=shortlist(layouts,self.geo,8,1,list(range(12,0,-1)))
        self.assertIn(11,chosen);self.assertEqual(len(set(chosen)),8)

    def test_run_sampling_balances_round_count_and_weights_high_rank(self):
        rows=[{'run':'a','class':1,'rating':550,'source':'human'}]
        rows += [{'run':'b','class':1,'rating':300,'source':'human'} for _ in range(18)]
        plain=RunSampler(rows,False);ranked=RunSampler(rows,True)
        a=sum(rows[i]['run']=='a' for i in plain.draw(random.Random(1),10000))
        b=sum(rows[i]['run']=='a' for i in ranked.draw(random.Random(1),10000))
        self.assertTrue(4500<a<5500);self.assertTrue(b>8500)
        rows += [{'run':'t','class':1,'rating':550,'source':'teacher'}]
        mixed=RunSampler(rows,True,.25)
        n=sum(rows[i]['source']=='teacher' for i in mixed.draw(random.Random(1),10000))
        self.assertTrue(2200<n<2800)

    def test_paired_evidence_handles_small_samples_and_ties(self):
        self.assertFalse(paired_evidence([1],[0])['supported'])
        self.assertFalse(paired_evidence([1]*64,[1]*64)['supported'])
        e=paired_evidence([1]*64,[0]*64)
        self.assertTrue(e['supported']);self.assertEqual(e['difference'],1)
        with self.assertRaises(ValueError):paired_evidence([1],[])

    def test_warm_start_rejects_validation_inventory(self):
        with self.assertRaisesRegex(ValueError,'restricted'):
            warm_teacher_job(({'split':'validation'},[],{'training_reference':{}}))

    def test_training_pool_override_preserves_frozen_opponents(self):
        from backpack_ai.stage4 import sources
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);m={'states':[],'split_digest':'s','run_roles':{'t':'train'},'run_groups':{'t':'gt'}}
            old=[{'split':'train','name':'old'},{'split':'development','name':'frozen'}]
            fresh=[{'split':'train','run':'t','group':'gt','name':'new'}]
            atomic_json(p/'manifest.json',m);atomic_json(p/'opponents.json',{'snapshots':old})
            atomic_json(p/'training-opponents.json',{'split_digest':'s','signature':digest(fresh),'snapshots':fresh})
            with patch('backpack_ai.stage4.audit_manifest',return_value={'passed':True}):
                mm,pool=sources(p)
                self.assertEqual(pool,[old[1]]+fresh);self.assertEqual(mm['training_pool_signature'],digest(fresh))
                fresh[0]['split']='validation'
                atomic_json(p/'training-opponents.json',{'split_digest':'s','signature':digest(fresh),'snapshots':fresh})
                with self.assertRaisesRegex(ValueError,'contamination'):sources(p)

    def test_cached_baseline_requires_identical_schedule(self):
        from backpack_ai.stage4 import evaluate_search
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            atomic_json(p/'references-development.json',{'split_digest':'s','references':{}})
            atomic_json(p/'baseline.json',{'role':'development','config':{'seed':0,'fights':128,'split_digest':'s'}})
            with patch('backpack_ai.stage4.sources',return_value=({'states':[],'split_digest':'s'},[])):
                with self.assertRaisesRegex(ValueError,'schedule'):
                    evaluate_search(p,p/'out.json',baseline_report=p/'baseline.json',seed=647)

    def test_online_rejects_policy_value_from_different_splits(self):
        from backpack_ai.inference import solve_lns
        from backpack_ai.repair_policy import RepairPolicy
        from backpack_ai.value import LayoutValue,VALUE_KIND_V4
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);actor=p/'actor.pt';value=p/'value.pt'
            torch.save({'kind':KIND,'split_digest':'a','item_to_idx':self.index,
                        'model':RepairPolicy(len(self.index)).state_dict()},actor)
            torch.save({'kind':VALUE_KIND_V4,'split_digest':'b','item_to_idx':self.index,
                        'metadata':{'legacy_forward':'r5'},
                        'model':LayoutValue(len(self.index),version=3).state_dict()},value)
            with self.assertRaisesRegex(ValueError,'policy/value split mismatch'):
                solve_lns(self.state(),self.db,self.chars,policy_checkpoint=actor,value_checkpoint=value,seconds=10)

    def test_teacher_audit_rejects_selection_on_confirmation_labels(self):
        from backpack_ai.stage4 import audit_teacher
        from backpack_ai.budget import schedule
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);experiment=p/'experiment';experiment.mkdir()
            state={**self.state(),'name':'a:5','run':'a','group':'g','split':'train'}
            human=copy.deepcopy(state);alternative=copy.deepcopy(state)
            alternative['storage']=[alternative['items'].pop(2)]
            m={'split_digest':'s','run_roles':{'a':'train'}}
            config={'teacher_init':'human_train','seed':709,'fingerprints':fingerprints()}
            atomic_json(p/'manifest.json',{'states':[state],'split_digest':'s','config':config})
            atomic_json(experiment/'references-train.json',{'references':{'a:5':{'items':human['items']}}})
            results=[{'layout':human,'fights':64,'wins':0,'outcomes':[0]*64},
                     {'layout':alternative,'fights':64,'wins':64,'outcomes':[1]*64}]
            opponents=[{'name':'q','character':'Ranger','split':'train','round':5}]
            seed=709+int(digest('a:5')[:7],16)+2000003
            row={'run':'a','split':'train','split_digest':'s','results':results,'teacher_index':1,
                'teacher_floor':{'proposed_index':1,'evidence':paired_evidence([1]*64,[0]*64)},
                'label_schedule':digest([(o['name'],s) for o,s in schedule(opponents,64,seed)]),
                'search':{'selection':{'selected_index':0,'results':results}}}
            atomic_json(p/'state-00000.json',row)
            with patch('backpack_ai.stage4.sources',return_value=(m,opponents)):
                report=audit_teacher(p,experiment)
                self.assertTrue(any('preselected' in s for s in report['errors']))
                row['search']['selection']['selected_index']=1;atomic_json(p/'state-00000.json',row)
                self.assertTrue(audit_teacher(p,experiment)['passed'])

    def test_parallel_combat_matches_serial_and_shared_schedule(self):
        s=self.state();jobs=[(s,s,seed,None) for seed in (1,2,3,4)]
        serial=[battle(s,s,self.db,self.chars,seed)[0] for seed in (1,2,3,4)]
        with CombatPool(2) as pool:
            parallel=[r[0] for r in pool.batch(jobs)]
            self.assertEqual(serial,parallel)
            _,report=race([s,s],[s],self.db,self.chars,stages=(2,),batch_fn=pool.batch)
            self.assertEqual(report['results'][0]['outcomes'],report['results'][1]['outcomes'])

    def test_parallel_partial_round_is_discarded(self):
        def partial(jobs):return [(1,{})]+[None]*(len(jobs)-1)
        _,r=race([{},{}],[{'character':'Ranger'}],{}, {},batch_fn=partial)
        self.assertEqual(r['discarded_partial_round_fights'],1)
        self.assertTrue(all(x['fights']==0 for x in r['results']))

    def test_pure_bag_predicates_use_descriptor_metadata(self):
        self.assertIs(predicate(self.db,'Ranger Bag','Wooden Sword',bag=True),True)
        self.assertIs(predicate(self.db,'Ranger Bag','Carrot',bag=True),False)
        self.assertIs(predicate(self.db,'Toolbox','Wooden Sword',bag=True),True)
        self.assertIs(predicate(self.db,'Scholar Bag','Scholar Bag',bag=True),True)
        self.assertIs(predicate(self.db,'Bag of Giving','Carrot',bag=True),True)
        self.assertIs(predicate(self.db,'Holdall','Wooden Sword',bag=True),True)
        self.assertIsNone(predicate(self.db,'Sewing Case','Wooden Sword',bag=True))
        self.assertIsNone(predicate(self.db,'Fanny Pack','Magic Ring',bag=True))
        self.assertIs(predicate(self.db,'Fanny Pack','Elephant Rune',bag=True),False)
        self.assertIsNone(predicate(self.db,'Scholar Bag','Spin to Win',bag=True))
        self.assertIs(predicate(self.db,'Puzzlebag L','Chipped Ruby',bag=True),True)
        self.assertIs(predicate(self.db,'Ranger Bag','Demonic Flask',bag=True),True)
        self.assertIs(predicate(self.db,'Holdall','Time Pendant',bag=True),False)

    def test_shared_value_predicate_cache_preserves_exact_features(self):
        import numpy as np
        from backpack_ai.value import value_features
        a=self.state();b=copy.deepcopy(a)
        b['storage']=[b['items'].pop(2)]
        for e in b['items']:e['at'][0]+=1
        cache={}
        for layout in (a,b,a):
            original=value_features(layout,self.db,self.rt,self.index,version=3)
            cached=value_features(layout,self.db,self.rt,self.index,version=3,predicate_cache=cache)
            for x,y in zip(original,cached):np.testing.assert_array_equal(x,y)
        self.assertTrue(cache)

    def test_joint_resume_preserves_training_and_checks_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);m={'seed':1,'run_roles':{'a':'train','b':'validation'},'run_groups':{'a':'a','b':'b'},
                'canonical_runs':{'a':'a','b':'b'},'states':[],'counts':{'train':0,'validation':0,'development':0,'test':0}}
            m['split_digest']=digest({k:m[k] for k in ('seed','run_groups','run_roles','states')})
            atomic_json(root/'manifest.json',m);atomic_json(root/'references-index.json',{'split_digest':m['split_digest'],'roles':{}})
            atomic_json(root/'opponents.json',{'split_digest':m['split_digest'],'snapshots':[]})
            cache=root/'cache.jsonl';rows=[]
            for run,split in m['run_roles'].items():rows.append({**self.record(),'run':run,'split':split,'split_digest':m['split_digest']})
            cache.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            atomic_json(str(cache)+'.meta.json',{'kind':'repair-corpus-v2','experiment':str(root),'item_to_idx':self.index,'split_digest':m['split_digest']})
            a=root/'full.pt';b=root/'resumed.pt'
            kw={'batch_size':1,'device':'cpu','examples_per_epoch':4,'seed':9}
            train_joint(cache,a,epochs=2,**kw);train_joint(cache,b,epochs=1,**kw);train_joint(cache,b,epochs=1,resume=True,**kw)
            full=torch.load(a,weights_only=False);resumed=torch.load(b,weights_only=False)
            for k,v in full['last_model'].items():torch.testing.assert_close(v,resumed['last_model'][k],rtol=0,atol=0)
            self.assertEqual(resumed['kind'],KIND)
            with self.assertRaisesRegex(ValueError,'configuration'):
                train_joint(cache,b,epochs=1,resume=True,ranked=False,**kw)


if __name__=='__main__':unittest.main()
