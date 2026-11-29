"""Sequential final diagnostics after the gated main experiment finishes."""
import json
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    from tools.round7_source_guard import verify_current_sources
    verify_current_sources()
    root=ROOT/'output/backpack_ai/round7';decision=root/'decision.json'
    while True:
        if decision.exists():
            d=json.loads(decision.read_text())
            if d['status']=='retain_corrected_round6' or d.get('validation_run'):break
            if d['status']=='no_teacher_targets':raise RuntimeError('no teacher targets; no matched training comparison')
        time.sleep(5)
    def run(label,args):
        print(json.dumps({'phase':label,'status':'running'}),flush=True)
        with (root/(label+'.log')).open('a') as log:
            result=subprocess.run([sys.executable,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(label+' failed; inspect '+str(root/(label+'.log')))
    run('final-audit',['tools/finalize_backpack_round7.py'])
    run('tests-live',['-m','unittest','discover','-s','backpack_ai/tests','-q'])
    run('storage-diagnostic',['tools/check_round7_storage.py'])
    run('fixed-pool-diagnostic',['tools/diagnose_backpack_round5.py',
        '--report',str(root/'development-baseline-28.json'),'--output',str(root/'pool-diagnostic-28.json')])
    run('fixed-pool-legacy-value',['tools/rerank_backpack_round5_pool.py',
        '--report',str(root/'development-baseline-28.json'),'--diagnostic',str(root/'pool-diagnostic-28.json'),
        '--checkpoint','output/backpack_ai/checkpoints/value-round6.pt','--output',str(root/'pool-legacy-value-28.json')])
    run('online-latency',['tools/benchmark_backpack_round5_online.py',
        '--checkpoint',str(root/'layout-policy-round7-best.pt'),'--seconds','28','--combat-workers','4',
        '--output',str(root/'online-latency.json')])
    run('final-audit-with-latency',['tools/finalize_backpack_round7.py'])
    (root/'completed.json').write_text(json.dumps({'completed':True,'formal_test_used':False}))
    print(json.dumps({'completed':True}),flush=True)


if __name__=='__main__':main()
