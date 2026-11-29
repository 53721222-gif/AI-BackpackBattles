"""Compare legacy checkpoint outputs with archived R5/R6 source forwards."""
import hashlib
import json
import sys
import types
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from backpack_ai.value import load_value,value_features,collate
from backpack_ai.provenance import atomic_json
from engine.data import load_items
from simulator.gd_core_engine import runtime_data


def main():
    torch.set_num_threads(1);db=load_items();rt=runtime_data()
    layout={'character':'Ranger','round':5,'items':[
        {'id':'Leather Bag','at':[1,1],'r':0},
        {'id':'Wooden Sword','at':[1,1],'r':0,'gems':['Chipped Ruby',None]},
        {'id':'Carrot','at':[1,2],'r':0}], 'storage':[{'id':'Garlic'}]}
    rows=[]
    for label,source,checkpoint in [
        ('r5','output/backpack_ai/round5/sources-release/backpack_ai/value.py','output/backpack_ai/checkpoints/value-round5.pt'),
        ('r6','output/backpack_ai/round7/sources-before/backpack_ai/value.py','output/backpack_ai/checkpoints/value-round6.pt')]:
        code=Path(source).read_text().replace('from .static_rules import predicate',f'from .legacy_static_rules_{label} import predicate')
        module=types.ModuleType('backpack_ai._compat_'+label);module.__package__='backpack_ai';exec(compile(code,source,'exec'),module.__dict__)
        old,meta=module.load_value(checkpoint);new,state=load_value(checkpoint)
        oldrow=module.value_features(layout,db,rt,meta['item_to_idx'],old)
        newrow=value_features(layout,db,rt,state['item_to_idx'],new)
        import numpy as np
        for a,b in zip(oldrow,newrow):np.testing.assert_array_equal(a,b)
        with torch.no_grad():a=old(*module.collate([oldrow],'cpu'));b=new(*collate([newrow],'cpu'))
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'resaved.pt';saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
            saved['compatibility_probe']='metadata-only edit';torch.save(saved,path)
            resaved,_=load_value(path)
            resavedrow=value_features(layout,db,rt,state['item_to_idx'],resaved)
            with torch.no_grad():c=resaved(*collate([resavedrow],'cpu'))
            torch.testing.assert_close(a,c,rtol=0,atol=0)
        rows.append({'legacy':label,'checkpoint':checkpoint,'sha256':hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            'archived_source':source,'expected':a.tolist(),'actual':b.tolist(),'bit_exact':True,'resave_preserves_semantics':True})
    report={'passed':True,'rows':rows};atomic_json('output/backpack_ai/round7/compatibility-gate.json',report);print(json.dumps(report))


if __name__=='__main__':main()
