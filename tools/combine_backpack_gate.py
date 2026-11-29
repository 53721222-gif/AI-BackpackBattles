"""Combine separately evidenced stage4 scorer checks; never invent a baseline."""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backpack_ai.provenance import atomic_json,fingerprints,digest


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='output/backpack_ai/stage4')
    ap.add_argument('--round7',action='store_true');args=ap.parse_args()
    root=Path(args.root)
    names=('timer-gate.json','original-gate.json','directed-gate.json')
    if args.round7:names+=('oracle-source-gate.json','original-relations-gate.json','predicate-gate.json','charge-path-gate.json','compatibility-gate.json')
    evidence={n:json.loads((root/n).read_text()) for n in names}
    smoke=(root/'smoke.log').read_text()
    current=fingerprints()
    passed=all(v.get('passed') for v in evidence.values()) and 'SMOKE: PASS' in smoke and 'SMOKE: FAIL' not in smoke
    passed &= evidence['original-gate.json']['fingerprints']['rules']==current['rules']
    if args.round7:
        passed &= evidence['original-gate.json']['fingerprints'].get('oracle')==current['oracle']
        for name in ('oracle-source-gate.json','original-relations-gate.json','predicate-gate.json','charge-path-gate.json'):
            passed &= all(evidence[name]['fingerprints'][k]==current[k] for k in ('items','rules','search','oracle'))
    report={'passed':bool(passed),'original_oracle_passed':evidence['original-gate.json'].get('original_oracle_passed',False),
            'fingerprints':current,'evidence':{n:digest(v) for n,v in evidence.items()},
            'scope':f"7 original recorder cases across all classes; {evidence['directed-gate.json']['godot_rows']} focused gd/py fights; extracted timer contracts; smoke",
            'historical_1690_revalidated':False}
    if args.round7:report['round7_relationship_checks_passed']=bool(passed)
    atomic_json(root/'scorer-gate.json',report);print(json.dumps(report,ensure_ascii=False))
    return 0 if passed else 1


if __name__=='__main__':sys.exit(main())
