import unittest
import numpy as np
import torch
import tempfile
import random
import time
import json
from pathlib import Path
from engine.data import load_items
from simulator.gd_core_engine import runtime_data
from backpack_ai.lns import Geometry
from backpack_ai.action_policy import ActionPolicy,encode,collate,tables,KIND,FEATURE_VERSION
from backpack_ai.repair_policy import RepairPolicy,collate as anchor_collate


class ActionPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.db=load_items();cls.geo=Geometry(cls.db,runtime_data())
        cls.index={n:i+1 for i,n in enumerate(sorted(cls.db))}

    def example(self):
        entries=[{'id':'Leather Bag'},{'id':'Carrot'},{'id':'Pan'}]
        active={0:{**entries[0],'at':[0,0],'r':0},1:{**entries[1],'at':[1,1],'r':0}}
        return entries,active,encode(entries,active,{},self.geo,self.index,'Ranger',5)

    def test_zero_residual_matches_anchor_initialization(self):
        _,_,row=self.example();anchor=RepairPolicy(len(self.index)).eval();action=ActionPolicy(len(self.index)).eval()
        action.load_state_dict(anchor.state_dict(),strict=False)
        with torch.no_grad():a=anchor(*anchor_collate([row],'cpu'));b=action(*collate([row],'cpu'))
        torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_features_aggregate_each_rotated_footprint_and_star(self):
        entries,active,row=self.example();features=row[5]
        self.assertFalse(features[:2].any());self.assertFalse(features[:,252].any())
        foot,stars=tables(self.geo,'Pan')
        for p in self.geo.positions('Pan'):
            a=(p.row*9+p.col)*4+p.rotation//90
            expected=(foot[a]@row[3].reshape(16,63).T)/max(1,foot[a].sum())
            np.testing.assert_allclose(features[2,a,:16],expected,atol=1e-7)
            hit=bool(p.stars[0]&self.geo.position(active[1]).mask)
            self.assertEqual(features[2,a,84],float(hit)/8)

    def test_action_residual_receives_training_gradient(self):
        _,_,row=self.example();model=ActionPolicy(len(self.index)).train()
        output=model(*collate([row],'cpu'));output[0,2,0].backward()
        self.assertGreater(float(model.action_residual[-1].weight.grad.abs().sum()),0)

    def test_versioned_action_checkpoint_runs_legal_cold_rollout(self):
        from backpack_ai.repair_policy import PolicyAdapter
        from backpack_ai.lns import repair
        from backpack_ai.board import validate_layout
        entries,_,_=self.example();state={'character':'Ranger','round':5,'items':entries}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'action.pt';model=ActionPolicy(len(self.index))
            saved={'kind':KIND,'feature_version':FEATURE_VERSION,'model':model.state_dict(),
                'item_to_idx':self.index,'split_digest':'unit','manual_prior':0}
            torch.save(saved,path)
            policy=PolicyAdapter(path,self.db,self.geo.runtime,state,split_digest='unit')
            self.assertEqual(policy.manual_prior,0)
            answer,stored=repair(entries,self.geo,random.Random(1),time.monotonic()+5,policy=policy)
            self.assertTrue(validate_layout(list(answer.values()),self.db).valid)
            self.assertEqual(set(answer)|set(stored),set(range(len(entries))))
            saved['feature_version']='wrong';torch.save(saved,path)
            with self.assertRaisesRegex(ValueError,'feature version'):
                PolicyAdapter(path,self.db,self.geo.runtime,state,split_digest='unit')

    def test_action_training_cache_to_checkpoint_roundtrip(self):
        from backpack_ai.joint_policy import train_joint
        from backpack_ai.provenance import digest,atomic_json
        from backpack_ai.repair_policy import PolicyAdapter
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);m={'seed':1,'run_roles':{'a':'train','b':'validation'},'run_groups':{'a':'a','b':'b'},
                'canonical_runs':{'a':'a','b':'b'},'states':[],'counts':{'train':0,'validation':0,'development':0,'test':0}}
            m['split_digest']=digest({k:m[k] for k in ('seed','run_groups','run_roles','states')})
            atomic_json(root/'manifest.json',m);atomic_json(root/'references-index.json',{'split_digest':m['split_digest'],'roles':{}})
            atomic_json(root/'opponents.json',{'split_digest':m['split_digest'],'snapshots':[]})
            entries=[{'id':'Leather Bag'},{'id':'Carrot'}];cache=root/'cache.jsonl'
            rows=[{'entries':entries,'targets':[[0,0,0],[0,0,0]],'class':1,'round':5,
                'run':run,'split':split,'split_digest':m['split_digest']} for run,split in m['run_roles'].items()]
            cache.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            atomic_json(str(cache)+'.meta.json',{'kind':'repair-corpus-v2','experiment':str(root),
                'item_to_idx':self.index,'split_digest':m['split_digest']})
            train_joint(cache,root/'policy.pt',epochs=1,batch_size=1,device='cpu',examples_per_epoch=4,
                        network_variant='action',manual_prior=0,seed=9)
            state=torch.load(root/'policy.pt',weights_only=False)
            self.assertEqual(state['kind'],KIND);self.assertEqual(state['feature_version'],FEATURE_VERSION)
            policy=PolicyAdapter(root/'policy.pt',self.db,self.geo.runtime,{'character':'Ranger','round':5})
            self.assertIsInstance(policy.model,ActionPolicy)


if __name__=='__main__':unittest.main()
