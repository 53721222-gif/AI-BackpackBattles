"""Compare statically known bag targets with production Python descriptor queries.

This is an AI heuristic gate, not a replacement for original Godot combat gates.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine.data import load_items
from simulator.gd_core_engine import runtime_data,kernel
from backpack_ai.static_rules import predicate
from backpack_ai.provenance import atomic_json,fingerprints


def main():
    db=load_items();runtime=runtime_data()['items'];k=kernel();registry=k['_R'];items={}
    for name,data in runtime.items():
        if name not in db:continue
        item=registry.C(data['script'])()
        item.descriptor=k['CoreItemData']().fromDict(data['descr']);items[name]=item
    known=Counter();errors=[]
    for name,bag in items.items():
        if 'bag' not in db[name].get('types',[]):continue
        for target,item in items.items():
            predicted=predicate(db,name,target,bag=True)
            if predicted is None:continue
            try:actual=bool(bag.canApplyEffect(item))
            except Exception as e:errors.append([name,target,str(e)]);continue
            known[name]+=1
            if actual!=predicted:errors.append([name,target,predicted,actual])
    report={'passed':not errors,'comparisons':sum(known.values()),'by_bag':dict(known),'errors':errors,
            'fingerprints':fingerprints(),
            'scope':'known static bag predicates vs production pure queries; dynamic overrides remain unknown; not an original-Godot combat equivalence claim'}
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path('output/backpack_ai/round5/static-predicate-gate.json')
    atomic_json(path,report);print(json.dumps({k:v for k,v in report.items() if k not in ('by_bag','fingerprints')}))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
