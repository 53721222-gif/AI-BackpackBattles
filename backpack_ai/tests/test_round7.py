import copy
import json
import random
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from engine.data import load_items
from simulator.gd_core_engine import runtime_data
from backpack_ai.lns import Geometry,shortlist
from backpack_ai.joint_policy import recovery_example
from backpack_ai.prefix_teacher import Capture,select_states,validate_completion
from backpack_ai.provenance import unpositioned
from backpack_ai.value import LayoutValue,V3_EDGE_DIM,V3_NODE_DIM


class Round7Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db=load_items();cls.geo=Geometry(cls.db,runtime_data())
        cls.index={n:i+1 for i,n in enumerate(sorted(cls.db))}

    def test_policy_quota_with_both_score_paths(self):
        layouts=[{'items':[{'id':'Leather Bag','at':[0,0],'r':0}],
                  'proposal_family':'policy' if i>=10 else 'heuristic','mark':i} for i in range(12)]
        scores=list(range(12,0,-1))
        for supplied in (None,scores):
            with patch.object(self.geo,'score',side_effect=lambda x:scores[x['mark']]):
                chosen=shortlist(layouts,self.geo,8,1,supplied)
            self.assertEqual(sum(layouts[i]['proposal_family']=='policy' for i in chosen),2)

    def test_predicate_flags_do_not_open_message_edges(self):
        torch.manual_seed(2);model=LayoutValue(5,version=4).eval()
        ids=torch.tensor([[1,2]]);gems=torch.zeros((1,2,8),dtype=torch.long)
        nodes=torch.zeros((1,2,V3_NODE_DIM));nodes[:,:,34]=1
        edges=torch.zeros((1,2,2,V3_EDGE_DIM));ctx=torch.zeros((1,10))
        first=model(ids,gems,nodes,edges,ctx)
        edges[:,:,:,14:]=.15
        torch.testing.assert_close(first,model(ids,gems,nodes,edges,ctx),rtol=0,atol=0)
        edges[:,0,1,12]=1
        self.assertGreater(float((first-model(ids,gems,nodes,edges,ctx)).abs().detach()),1e-8)

    def test_actual_prefix_target_is_locked_and_preserves_socket_order(self):
        entries=[{'id':'Leather Bag'},{'id':'Wooden Sword','gems':['Chipped Ruby',None]},
                 {'id':'Carrot'},{'id':'Carrot'}]
        record={'entries':entries,'targets':[[1,1,0],[1,1,0],[1,2,0],[2,2,0]],
                'class':1,'round':5,'prefix_active':{'0':{**entries[0],'at':[1,1],'r':0}},'prefix_stored':[]}
        _,mask,truth=recovery_example(record,self.geo,self.index,random.Random(1))
        self.assertFalse(mask[0].any());self.assertTrue(truth[1:].any())
        bad=copy.deepcopy(record);bad['prefix_active']['0']['at']=[2,1]
        with self.assertRaisesRegex(ValueError,'locked'):recovery_example(bad,self.geo,self.index,random.Random(1))

    def test_prefix_capture_keeps_learned_bag_behavior(self):
        class Policy:joint_bags=True
        capture=Capture(Policy(),self.geo)
        self.assertTrue(capture.joint_bags)

    def test_rank_only_skips_groups_without_reliable_preferences(self):
        from backpack_ai.combat_training import train_value
        from backpack_ai.value import VALUE_KIND_V5
        layout={'character':'Ranger','round':5,'items':[{'id':'Leather Bag','at':[0,0],'r':0}]}
        with tempfile.TemporaryDirectory() as tmp:
            from backpack_ai.provenance import fingerprints
            from backpack_ai.protocol import PROTOCOL
            root=Path(tmp);(root/'manifest.json').write_text(json.dumps({'states':[{},{}],
                'config':{'fingerprints':fingerprints(),'protocol':PROTOCOL}}))
            for i,split in enumerate(('train','validation')):
                (root/f'state-{i:05d}.json').write_text(json.dumps({'run':str(i),'split':split,
                    'results':[{'layout':layout,'wins':8,'fights':8,'outcomes':[1]*8}]}))
            train_value(root,root/'value.pt',epochs=1,device='cpu',feature_version=4,paired_ranking=True)
            state=torch.load(root/'value.pt',weights_only=False)
            self.assertEqual(state['kind'],VALUE_KIND_V5)
            self.assertFalse(state['optimizer']['state'])
            self.assertEqual(state['history'][0]['loss'],0)
            manifest=json.loads((root/'manifest.json').read_text());manifest['config']['protocol']['event_limit']=25000
            (root/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'protocol'):
                train_value(root,root/'value.pt',epochs=1,device='cpu',feature_version=4,paired_ranking=True,resume=True)

    def test_training_inventory_quotas_and_formal_exclusion(self):
        m=json.loads(Path('output/backpack_ai/round5/experiment/manifest.json').read_text())
        selected=select_states(m)
        self.assertEqual(len({s['run'] for s in selected}),128)
        self.assertTrue(all(s['split']=='train' for s in selected))
        self.assertEqual(sum(13<=s['round']<=18 for s in selected),64)
        self.assertEqual(sum(s['character']=='Engineer' for s in selected),32)

    def test_ambiguous_legacy_value_requires_forward_declaration(self):
        from backpack_ai.value import VALUE_KIND_V4,load_value,collate
        from backpack_ai.legacy_value_r5 import value_features
        model=LayoutValue(len(self.index),version=3).eval()
        layout={'character':'Ranger','round':5,'items':[{'id':'Leather Bag','at':[0,0],'r':0}]}
        row=value_features(layout,self.db,self.geo.runtime,self.index,version=3)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'legacy.pt';state={'kind':VALUE_KIND_V4,'model':model.state_dict(),'item_to_idx':self.index}
            torch.save(state,path)
            with self.assertRaisesRegex(ValueError,'ambiguous'):load_value(path)
            state['metadata']={'legacy_forward':'r5'};torch.save(state,path);loaded,_=load_value(path)
            with torch.no_grad():a=model(*collate([row],'cpu'));b=loaded(*collate([row],'cpu'))
            torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_optional_storage_action_is_available_even_when_item_fits(self):
        from backpack_ai.repair_policy import PolicyAdapter,RepairPolicy
        from backpack_ai.joint_policy import KIND
        class StorageScores(torch.nn.Module):
            def forward(self,ids,*args):
                scores=torch.full((*ids.shape,253),-100.)
                scores[:,:,252]=100.
                return scores
        entries=[{'id':'Leather Bag'},{'id':'Carrot'}]
        active={0:{'id':'Leather Bag','at':[0,0],'r':0}}
        support=self.geo.position(active[0]).mask
        options={1:[p for p in self.geo.positions('Carrot') if not p.mask&~support]}
        self.assertTrue(options[1])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'policy.pt'
            torch.save({'kind':KIND,'item_to_idx':self.index,'model':RepairPolicy(len(self.index)).state_dict()},path)
            policy=PolicyAdapter(path,self.db,self.geo.runtime,{'character':'Ranger','round':5})
            policy.model=StorageScores()
            _,p=policy.choose_next(entries,active,{},[1],options,random.Random(1))
            self.assertIsNotNone(p)  # Original checkpoints retain their decoder.
            policy.allow_voluntary_storage=True
            _,p=policy.choose_next(entries,active,{},[1],options,random.Random(1))
            self.assertIsNone(p)
            _,p=policy.choose_next(entries,{}, {},[0],{0:self.geo.positions('Leather Bag')},random.Random(1))
            self.assertIsNotNone(p)  # Mandatory bags cannot be stored.

    def test_source_guard_covers_oracle_utilities_and_runtime_dependencies(self):
        from tools.round7_source_guard import snapshot,verify_current_sources
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);utility=root/'oracle/Utility/Util.gd';grid=root/'simulator/grid.py'
            utility.parent.mkdir(parents=True);grid.parent.mkdir(parents=True)
            utility.write_text('original utility');grid.write_text('original geometry')
            manifest=root/'manifest.json';manifest.write_text(json.dumps(snapshot(root)))
            self.assertTrue(verify_current_sources(root,manifest))
            utility.write_text('changed utility')
            with self.assertRaisesRegex(ValueError,'source/dependency'):verify_current_sources(root,manifest)
            utility.write_text('original utility');grid.write_text('changed geometry')
            with self.assertRaisesRegex(ValueError,'source/dependency'):verify_current_sources(root,manifest)


if __name__=='__main__':unittest.main()
