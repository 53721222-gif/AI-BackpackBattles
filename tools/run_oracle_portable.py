"""Run original battle oracle on macOS without its missing native SQLite plugin.

Only history I/O changes: Python reads the bundled DB read-only into JSON. The
original BuildHistoryData construction, deserializer, items and battle driver
are retained. Each selected case runs in a fresh process and writes a new root.
"""
from __future__ import annotations
import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backpack_ai.provenance import atomic_json,digest


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--godot',required=True)
    ap.add_argument('--output',default='output/backpack_ai/stage4/oracle')
    ap.add_argument('--cases',help='comma-separated case IDs; default one per class')
    ap.add_argument('--timeout',type=float,default=90);args=ap.parse_args()
    original=ROOT/'oracle';work=ROOT/'work/stage4-oracle-portable';work.mkdir(parents=True,exist_ok=True)
    for p in original.iterdir():
        if p.name in ('project.godot','oracle_fight.gd'):continue
        dest=work/p.name
        if not dest.exists():dest.symlink_to(p,target_is_directory=p.is_dir())
    (work/'project.godot').write_bytes((original/'project.godot').read_bytes())
    db=sqlite3.connect((original/'data/history.db').as_uri()+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    rows={t:[dict(r) for r in db.execute('SELECT * FROM '+t)] for t in ('runData','roundData')};db.close()
    atomic_json(work/'portable_history.json',rows)
    source=(original/'oracle_fight.gd').read_text()
    a=source.index('func load_history_runs()');b=source.index('\n\n# ──',a)
    body=source[a:b]
    body=body[body.index('\tvar out = {}'):]
    body=body.replace('\tdb.query("select * from runData;")\n\tfor row in db.query_result:',
                      '\tfor row in source_data["runData"]:')
    body=body.replace('\tdb.query("select * from roundData;")\n\tfor row in db.query_result:',
                      '\tfor row in source_data["roundData"]:')
    body=body.replace('\tdb.close_db()\n','')
    # Godot JSON numbers are floats; native SQLite returned integer IDs.
    body=body.replace('out.get(row["runID"], null)', 'out.get(int(row["runID"]), null)')
    replacement='''func load_history_runs() -> Dictionary :
    var f = File.new()
    f.open("res://portable_history.json", File.READ)
    var source_data = parse_json(f.get_as_text())
    f.close()
'''.replace('    ','\t')+body
    source=source[:a]+replacement+source[b:]
    source=source.replace('res://fights.json','res://portable_cases.json')
    (work/'oracle_fight.gd').write_text(source)
    all_cases=json.loads((original/'fights.json').read_text())['cases']
    run_classes={r['runID']:r['class'] for r in rows['runData']}
    if args.cases:
        names=args.cases.split(',');selected=[c for c in all_cases if c['case_id'] in names]
        if {c['case_id'] for c in selected}!=set(names):raise ValueError('unknown case')
    else:
        found={}
        for c in all_cases:
            cls=run_classes.get(c['run_id'])
            if cls is not None:found.setdefault(cls,c)
        selected=[found[k] for k in sorted(found)]
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    reports=[]
    for c in selected:
        atomic_json(work/'portable_cases.json',{'cases':[c]})
        env={**os.environ,'ORACLE_FIGHTS_ROOT':str(out/'fights')}
        log=out/(c['case_id']+'.log')
        with log.open('w') as f:
            try:
                p=subprocess.run([str(Path(args.godot).resolve()),'--no-window','--audio-driver','Dummy',
                    '--path',str(work),'--script','oracle_fight.gd'],env=env,stdout=f,stderr=subprocess.STDOUT,timeout=args.timeout)
                code=p.returncode
            except subprocess.TimeoutExpired:code=-1
        events=out/'fights'/c['case_id']/'events.json'
        row={'case':c['case_id'],'class':run_classes[c['run_id']],'returncode':code,
             'events_present':events.exists(),'log':str(log)}
        reports.append(row);print(json.dumps(row),flush=True)
    report={'scope':'fresh original oracle; JSON history I/O replacing unavailable SQLite plugin',
            'source_digest':digest(source),'cases':reports,
            'passed':bool(reports) and all(r['returncode']==0 and r['events_present'] for r in reports)}
    atomic_json(out/'portable-report.json',report)
    return 0 if report['passed'] else 1


if __name__=='__main__':sys.exit(main())
