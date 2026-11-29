"""Finish the active baseline, then continue from the immutable source tree."""
import os
import sys
import time
import json
import shutil
from pathlib import Path
root=Path(__file__).resolve().parents[1]
report=root/'output/backpack_ai/round7/development-baseline-128.json'
while not report.exists():time.sleep(5)
rerun=root/'output/backpack_ai/round7/background-audit-rerun.json'
if not rerun.exists():
    # A read-only extraction unexpectedly consumed a CPU during these timed
    # requests. Preserve their raw results, then repeat a conservative enclosing
    # interval under the locked four-worker load before accepting the baseline.
    archive=root/'output/backpack_ai/round7/baseline-background-audit-affected'
    archive.mkdir(exist_ok=True)
    shutil.copy2(report,archive/report.name)
    indices=list(range(74,95))
    for i in indices:
        path=root/'output/backpack_ai/round7/development-baseline-128.states'/f'{i:05d}.json'
        shutil.move(path,archive/path.name)
    report.unlink()
    rerun.write_text(json.dumps({'indices':indices,'reason':'read-only extraction CPU interference; rerun under isolated four-worker configuration'}))
locked=root/'output/backpack_ai/round7/sources-locked'
(root/'output/backpack_ai/round7/locked-execution-started').write_text(str(time.time()))
os.chdir(locked)
os.execv(sys.executable,[sys.executable,'tools/execute_backpack_round7.py'])
