"""Run the locked Round 7 sequence, with promotion gates and checkpoint resume.

Each subprocess has a dedicated log. No formal-test command exists here.
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backpack_ai.provenance import atomic_json,fingerprints,digest


def main():
    from tools.round7_source_guard import verify_current_sources
    verify_current_sources()
    root=ROOT/'output/backpack_ai/round7';root.mkdir(exist_ok=True)
    locked=root/'locked-source-manifest.json'
    if locked.exists() and fingerprints()!=json.loads(locked.read_text())['fingerprints']:
        import os
        snapshot=root/'sources-locked'
        print('Continuing the locked experiment from '+str(snapshot),flush=True)
        os.chdir(snapshot);os.execv(sys.executable,[sys.executable,'tools/execute_backpack_round7.py'])
    initial=fingerprints();started=time.time();history=[]
    def run(label,arguments):
        if fingerprints()!=initial:raise RuntimeError('source changed during locked experiment')
        command=[sys.executable,*arguments];print(json.dumps({'phase':label,'status':'running'}),flush=True)
        with (root/(label+'.log')).open('a') as log:
            result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        history.append({'phase':label,'returncode':result.returncode,'elapsed_seconds':time.time()-started})
        atomic_json(root/'execution.json',{'fingerprints':initial,'history':history,'running':False})
        if result.returncode:raise RuntimeError(label+' failed; inspect '+str(root/(label+'.log')))
    entry=['tools/run_backpack_round7.py']
    run('baseline-28',entry+['baseline','--limit','28'])
    # The fresh first 28 are a prefix of the locked 128 and have exactly the
    # same protocol/seed/model. Carry those completed requests forward once.
    pilot=json.loads((root/'development-baseline-28.json').read_text())
    if pilot['config']['fingerprints']!=initial:raise ValueError('stale baseline pilot')
    target=root/'development-baseline-128.states';target.mkdir(exist_ok=True)
    for i in range(28):
        src=root/'development-baseline-28.states'/f'{i:05d}.json';dst=target/src.name
        if not dst.exists():shutil.copy2(src,dst)
    run('baseline-128',entry+['baseline','--limit','128'])
    run('prefix-pilot',entry+['teacher','--limit','8','--replay',str(root/'prefix-pilot')])
    from backpack_ai.prefix_teacher import audit
    pilot_audit=audit(root/'prefix-pilot','output/backpack_ai/round5/experiment')
    if not pilot_audit['passed']:raise RuntimeError('prefix pilot correctness audit failed')
    if pilot_audit['accepted']==0:
        atomic_json(root/'decision.json',{'status':'no_teacher_targets','pilot':pilot_audit,'formal_test_used':False});return
    run('prefix-teacher',entry+['teacher','--limit','128','--replay',str(root/'prefix-teacher')])
    full=audit(root/'prefix-teacher','output/backpack_ai/round5/experiment')
    if not full['passed']:raise RuntimeError('prefix teacher audit failed')
    run('prefix-distill',entry+['distill'])
    for group in ('control','prefix'):
        # Resume for the number of epochs still missing, rather than repeating
        # four more epochs on each rerun of the execution driver.
        checkpoint=root/f'policy-{group}.pt';epochs=4;resume=[]
        if checkpoint.exists():
            import torch
            epochs-=torch.load(checkpoint,map_location='cpu',weights_only=False)['epoch'];resume=['--resume']
        if epochs>0:run('train-'+group,entry+['train-'+group,'--epochs',str(epochs),*resume])
        run('evaluate-'+group,entry+['evaluate-'+group,'--limit','128'])
    from backpack_ai.combat_evaluation import bootstrap_mean
    reports={g:json.loads((root/f'development-{g}-128.json').read_text()) for g in ('control','prefix')}
    a,b=reports['control'],reports['prefix']
    if any(a['config'][k]!=b['config'][k] for k in ('seed','fights','split_digest','inventory_workers','protocol','opponent_digest')):
        raise ValueError('unmatched continuation control protocol')
    delta=[]
    for x,y in zip(a['rows'],b['rows']):
        if x['group']!=y['group'] or x['name']!=y['name']:raise ValueError('unpaired development inventories')
        ax=next(r['win_rate'] for r in x['results'] if r['layout']['method']=='ai_search')
        by=next(r['win_rate'] for r in y['results'] if r['layout']['method']=='ai_search')
        delta.append(by-ax)
    ci=bootstrap_mean(delta);mean=sum(delta)/len(delta);promote=mean>=.01 and ci[0]>0
    decision={'status':'promote_to_validation' if promote else 'retain_corrected_round6',
        'states':len(delta),'prefix_minus_control':mean,'paired_group_bootstrap_95':ci,
        'teacher':full,'formal_test_used':False,'validation_run':False}
    atomic_json(root/'decision.json',decision)
    if promote:
        # Validation is a development-stage set: checkpoint selection already
        # used all 128, and the old teacher evaluated 32. Report that exposure.
        from backpack_ai.stage4 import evaluate_search
        for group in ('control','prefix'):
            evaluate_search('output/backpack_ai/round5/experiment',root/f'validation-{group}.json',
                role='validation',policy=str(root/f'policy-{group}.pt'),workers=4,seconds=30,fights=128,seed=647,
                baseline_report=str(root/'validation-control.json') if group=='prefix' else None)
        decision['validation_run']=True
        vr={g:json.loads((root/f'validation-{g}.json').read_text()) for g in ('control','prefix')}
        previous=json.loads((ROOT/'output/backpack_ai/round5/teacher/manifest.json').read_text())
        exposed={s['name'] for s in previous['states'] if s['split']=='validation'}
        validation={}
        for label,exclude in [('all128',set()),('previously_unseen96',exposed)]:
            differences=[]
            for x,y in zip(vr['control']['rows'],vr['prefix']['rows']):
                if x['name'] in exclude:continue
                rate=lambda row:next(r['win_rate'] for r in row['results'] if r['layout']['method']=='ai_search')
                differences.append(rate(y)-rate(x))
            validation[label]={'states':len(differences),'difference':sum(differences)/len(differences),
                'paired_group_bootstrap_95':bootstrap_mean(differences)}
        decision.update(validation=validation,eligible_for_512=validation['all128']['paired_group_bootstrap_95'][0]>0,
            validation_exposure='All used in pretraining checkpoint selection; 32 also used by old teacher.')
        atomic_json(root/'decision.json',decision)
    print(json.dumps(decision,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
