"""Compare original rage start + original recorder Timer driver with both cores.

No reimplementation of the reference: the two GDScript functions are extracted
from oracle sources and executed with a real Godot Timer in an isolated project.
This proves recorder semantics, not live asynchronous scene timing.
"""
from __future__ import annotations
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backpack_ai.provenance import atomic_json, digest


def function(source,name):
    match=re.search(r'(?ms)^func '+name+r'\(.*?(?=^func |\Z)',source)
    if not match:raise ValueError(name)
    return match.group(0).rstrip()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--godot',required=True)
    ap.add_argument('--output',default='output/backpack_ai/stage4/timer-gate.json');args=ap.parse_args()
    char=(ROOT/'oracle/Core/Character.gd').read_text();driver=(ROOT/'oracle/oracle_fight.gd').read_text()
    start=function(char,'startBattleRage').split('\n\tvar event =')[0]
    # Retain the original timer-affecting statements exactly; visual/event code
    # after Timer.start cannot alter this timer and is not part of this probe.
    drive=function(driver,'drive_timers').split('\n\n# SceneTreeTimer')[0]
    work=ROOT/'work/stage4-timer-contract';work.mkdir(parents=True,exist_ok=True)
    project=(ROOT/'gd_core_test/project.godot').read_text()
    (work/'project.godot').write_text(project)
    if not (work/'gd_core').exists():(work/'gd_core').symlink_to(ROOT/'gd_core',target_is_directory=True)
    script='''extends SceneTree
var battleRageTimer
var battleRageBonusDur = 0.0
var U = {"oracleTimerLefts": {}, "time": 0.0}
var _dbg_ticks = false
var poll_timers = false
var core
var rows = []
func _init():
    call_deferred("probe")
func probe():
    battleRageTimer = Timer.new()
    battleRageTimer.one_shot = true
    root.add_child(battleRageTimer)
    U.oracleTimerLefts[battleRageTimer] = [0.0, 0.0]
    var ctx = CoreContext.new(777, null)
    core = CoreCharacter.new(ctx, CoreCharacter.ID.PLAYER)
    battleRageBonusDur = 0.5
    core.battleRageBonusDur = 0.5
    startBattleRage(null, 0.2)
    core.startBattleRage(null, 0.2)
    tick(1, "bonus")
    tick(20, "before_restart")
    startBattleRage(null, 0.2, null, false)
    core.startBattleRage(null, 0.2, null, false)
    tick(1, "restart_no_bonus")
    tick(20, "expired")
    battleRageBonusDur = 0
    core.battleRageBonusDur = 0
    startBattleRage(null, 1.0)
    core.startBattleRage(null, 1.0)
    tick(24, "running")
    startBattleRage(null, 1.0)
    core.startBattleRage(null, 1.0)
    tick(1, "same_duration")
    startBattleRage(null, 2.0)
    core.startBattleRage(null, 2.0)
    tick(1, "different_duration")
    print("TIMER_ROWS=" + to_json(rows))
    battleRageTimer.queue_free()
    quit()
func tick(n, label):
    for _i in n:
        drive_timers(false, 1.0/60.0)
        core.tickPhysicsTimers(1.0/60.0)
    rows.append({"label":label, "oracle_left":U.oracleTimerLefts[battleRageTimer][0],
        "oracle_running":not battleRageTimer.is_stopped(),
        "gd_left":core._rage_left, "gd_running":core.isBattleRaging()})
'''
    script+='\n'+start+'\n\n'+drive+'\n'
    (work/'Probe.gd').write_text(script)
    p=subprocess.run([str(Path(args.godot).resolve()),'--no-window','--audio-driver','Dummy',
                      '--path',str(work),'--script','Probe.gd'],capture_output=True,text=True,timeout=60)
    (work/'godot.log').write_text(p.stdout+p.stderr)
    line=next((s for s in p.stdout.splitlines() if s.startswith('TIMER_ROWS=')),None)
    if not line:raise RuntimeError('timer oracle failed; inspect '+str(work/'godot.log'))
    rows=json.loads(line.split('=',1)[1])
    from simulator.gd_core_engine import kernel
    k=kernel();ctx=k['CoreContext'](777,None);core=k['CoreCharacter'](ctx,k['CoreCharacter'].ID.PLAYER)
    core.battleRageBonusDur=.5;core.startBattleRage(None,.2)
    operations=[(1,None),(20,None),(1,(.2,False)),(20,None),(24,(1.,True)),(1,(1.,True)),(1,(2.,True))]
    errors=[]
    for row,(ticks,restart) in zip(rows,operations):
        if restart:
            if restart[0]==1.:core.battleRageBonusDur=0.
            core.startBattleRage(None,restart[0],None,restart[1])
        for _ in range(ticks):core.tickPhysicsTimers(1/60)
        row['py_left']=core._rage_left;row['py_running']=core.isBattleRaging()
        # Recorder writes -1 for stopped timers; the kernel retains its firing
        # residue. Only a running timer's countdown is an observable contract.
        for leg in ('gd','py'):
            if row[leg+'_running']!=row['oracle_running'] or (row['oracle_running'] and abs(row[leg+'_left']-row['oracle_left'])>1e-6):
                errors.append(row['label']+':'+leg)
    report={'passed':not errors and p.returncode==0,'scope':'extracted original startBattleRage and recorder driver; real Godot Timer',
            'reference_digest':digest([start,drive]),'rows':rows,'errors':errors}
    atomic_json(args.output,report);print(json.dumps(report,ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__=='__main__':sys.exit(main())
