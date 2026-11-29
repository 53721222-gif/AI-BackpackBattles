"""Enumerate known bag AND star predicates against production pure queries.

Unknown dynamic state is counted, never converted into a false label. This
complements (and does not claim to replace) the separate original Godot gate.
"""
import json
import sys
import contextlib
import io
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backpack_ai.provenance import atomic_json,fingerprints
from backpack_ai.static_rules import predicate
from engine.data import load_items
from simulator.gd_core_engine import runtime_data,kernel,GDCoreEngine


def main():
    from engine.data import load_characters
    from backpack_ai.board import to_engine_lineup
    db=load_items();runtime=runtime_data();k=kernel();items={}
    empty=to_engine_lineup({'items':[]},character='Engineer',round_no=7)
    with contextlib.redirect_stdout(io.StringIO()):engine=GDCoreEngine(empty,empty,db,load_characters(),seed=7)
    # Production assembly registers all descriptors BEFORE any onready aliases
    # are cached. Preserve that order; replacing placeholders afterwards would
    # manufacture false failures of reference-identity queries such as isA().
    for name in runtime['items']:
        if name in db:engine._descriptor(engine.ctx,name)
    for name,data in runtime['items'].items():
        if name not in db:continue
        with contextlib.redirect_stdout(io.StringIO()):
            item=engine._place(engine.ctx,engine._p,name,0,0,0,int(k['CoreConst'].Owner.PlayerInventory))
        items[name]=item
    counts=Counter();unknown=Counter();errors=[]
    methods=['canAffect','canAffect_secondary','canAffect_tertiary','canAffect_lightning']
    for name,source in items.items():
        bag='bag' in db[name].get('types',[])
        for target,item in items.items():
            for color in range(1 if bag else 4):
                method='canApplyEffect' if bag else methods[color]
                predicted=predicate(db,name,target,color,bag=bag,runtime=runtime)
                category='bag' if bag else 'star_'+str(color)
                if predicted is None:unknown[category]+=1;continue
                try:actual=bool(getattr(source,method)(item))
                except Exception as e:
                    errors.append({'source':name,'target':target,'method':method,'error':repr(e)});continue
                counts[category]+=1
                if actual!=predicted:
                    errors.append({'source':name,'target':target,'method':method,'expected':actual,'predicted':predicted})
    report={'passed':not errors,'comparisons':dict(counts),'unknown':dict(unknown),'errors':errors,
        'fingerprints':fingerprints(),'scope':'known AI bag and four-color star predicates vs production setup/ready initialized pure queries; excludes dynamic game state and original-scene equivalence'}
    output=sys.argv[1] if len(sys.argv)>1 else 'output/backpack_ai/round7/predicate-gate.json'
    atomic_json(output,report);print(json.dumps({k:v for k,v in report.items() if k!='errors'}));print('errors',len(errors))
    return 0 if not errors else 1


if __name__=='__main__':raise SystemExit(main())
