"""Three-way fresh original/GDScript/Python comparison using isolated outputs."""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from backpack_ai.provenance import atomic_json,fingerprints


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--godot',required=True)
    ap.add_argument('--oracle',default='output/backpack_ai/stage4/oracle')
    ap.add_argument('--output',default='output/backpack_ai/stage4/original-gate.json');args=ap.parse_args()
    import verify_oracle as v
    import godot_headless as gh
    item_link=ROOT/'gd_core_test/gd_core_items'
    if not item_link.exists():item_link.symlink_to(ROOT/'gd_core_items',target_is_directory=True)
    root=Path(args.oracle).resolve();align=root/'align';align.mkdir(exist_ok=True)
    import shutil
    # A gate run always regenerates both legs; resumed outputs must never turn
    # a source change into a false pass with a new fingerprint.
    for leg in ('gdcore','py'):
        if (align/leg).exists():shutil.rmtree(align/leg)
    v.FIGHTS_DIR=str(root/'fights');v.ALIGN_DIR=str(align)
    v.GD_OUT=str(align/'gdcore');v.PY_OUT=str(align/'py');v.RENDER_DIR=str(align/'render')
    v.LINEUP_OUT=str(align/'lineups');v.CASES_JSON=str(align/'cases.json')
    v.GODOT=str(Path(args.godot).resolve());gh.GODOT=v.GODOT
    v._GD_ENV_EXTRA={'ORACLE_ALIGN_CASES_JSON':v.CASES_JSON,'ORACLE_ALIGN_FIGHTS_ROOT':v.FIGHTS_DIR}
    portable=json.loads((root/'portable-report.json').read_text())
    table={c['case_id']:c for c in json.loads((ROOT/'oracle/fights.json').read_text())['cases']}
    cases=[{**table[r['case']],'dir':str(root/'fights'/r['case'])} for r in portable['cases'] if r['events_present']]
    if not cases:raise ValueError('no original cases available')
    atomic_json(root/'cases.json',{'cases':cases})
    rc_f=v.gen_fixtures(cases)
    rc_g=v.run_godot([c['case_id'] for c in cases],chunk=7,max_rounds=2) if rc_f==0 else 1
    rc_p=v.run_py(cases) if rc_g==0 else 1
    rows=[v.compare_case(c['case_id'],v._et_names()) for c in cases] if rc_p==0 else []
    classes=sorted({r['class'] for r in portable['cases'] if r['events_present']})
    passed=portable['passed'] and len(classes)==7 and len(rows)==len(cases) and all(r['match']=='三方一致' for r in rows)
    report={'passed':passed,'original_oracle_passed':passed,'fingerprints':fingerprints(),
        'scope':'fresh original recorder/GDScript/Python event and rendered-log equality',
        'classes':classes,'cases':rows,'returncodes':[rc_f,rc_g,rc_p],
        'original_source_digest':portable['source_digest']}
    atomic_json(args.output,report)
    print(json.dumps({'passed':passed,'classes':classes,'matches':[r['match'] for r in rows]},ensure_ascii=False))
    return 0 if passed else 1


if __name__=='__main__':sys.exit(main())
