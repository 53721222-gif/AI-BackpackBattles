"""Run or resume the direct-reward experiment; the formal holdout has no entry point."""
import argparse
import fcntl
import subprocess
import sys
import time
from pathlib import Path

from backpack_ai.joint_data import file_digest
from backpack_ai.provenance import atomic_json
from backpack_v2.late_experiment import checked_read
from backpack_v2.late_release import _late_sample, measure_latency
from backpack_v2.reward_data import FROZEN, OUT, independent_development
from backpack_v2.reward_eval import evaluate
from backpack_v2.reward_train import index_bank, read


def fit(seeds, mixed=False):
    children = {}
    for seed in seeds:
        tag = ('mixed-' if mixed else 'human-')+str(seed)
        if (OUT/tag/'complete.json').exists():
            continue
        command = [sys.executable,'-u','-m','backpack_v2.reward_train','--seed',str(seed)]
        if mixed:
            command.append('--mixed')
        # Reattach to an active trainer in this checkout only.
        running = subprocess.check_output(['ps','-axo','pid=,command='],text=True)
        matching = [int(line.split()[0]) for line in running.splitlines()
                    if line.strip().split()[2:]==command[1:]]
        matching = [pid for pid in matching if ('n'+str(OUT.parents[2])) in subprocess.run(
            ['lsof','-a','-p',str(pid),'-d','cwd','-Fn'],capture_output=True,text=True).stdout.splitlines()]
        if matching:
            children[tag]=matching[0]
        else:
            with (OUT/(tag+'.log')).open('a') as log:
                children[tag]=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
    while children:
        for tag,proc in list(children.items()):
            if (OUT/tag/'complete.json').exists():
                del children[tag]
            elif isinstance(proc,int):
                result = subprocess.run(['ps','-p',str(proc),'-o','state='],capture_output=True,text=True)
                if result.returncode or 'Z' in result.stdout:
                    raise RuntimeError(f'{tag} stopped before completion')
            elif proc.poll() is not None:
                raise RuntimeError(f'{tag} exited {proc.returncode}')
        if children:
            time.sleep(10)


def run(workers):
    index_bank()
    independent_development()
    def stage(name,**fields):
        atomic_json(OUT/'progress.json',{'stage':name,**fields})
        print(name,flush=True)
    stage('training')
    fit((17,29,43))
    stage('inner-screen')
    screen = evaluate('screen',workers)
    stage('independent-human-development',selected=screen['selected_seed'])
    report = evaluate('development',workers)
    if report['selfplay_eligible']:
        stage('selfplay-opponent-ablation')
        seed = int(screen['selected_seed'].split('-')[1])
        fit([seed],mixed=True)
        report = evaluate('development',workers,mixed=True)
    eligible = [a for a,v in report['winrate_gates'].items() if v and a not in ('A-live','joint-legacy')]
    timing = {}
    for arm in eligible:
        stage('end-to-end-latency',arm=arm)
        method = 'reward-'+(arm if arm in ('B','C') else 'D')
        paths = {'surrogate':FROZEN/'surrogate_v3_best.pt','policy':FROZEN/'policy_v3.pt'}
        if arm!='B':
            paths['relations']=OUT/'patterns.json'
        if method=='reward-D':
            paths['reward_policy']=OUT/arm/'policy.pt'
        boards = _late_sample(read(OUT/'independent-development.json'),42)
        args = argparse.Namespace(output=OUT/'latency'/arm,threads=1,budget=28,frozen=FROZEN,limit=None)
        timing[arm] = measure_latency(args,method,paths,boards,checked_read(FROZEN,'search-development.json'),
                                      {k:file_digest(p) for k,p in paths.items()})['passed']
    stage('complete',selected_seed=screen['selected_seed'],development_winrate_gates=report['winrate_gates'],
          end_to_end_latency=timing,selfplay_ran=report['selfplay_eligible'],formal_opened=False)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=5)
    args = p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run(args.workers)
        except Exception as exc:
            atomic_json(OUT/'failure.json',{'error':repr(exc)})
            raise
