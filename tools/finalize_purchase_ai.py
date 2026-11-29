"""Audit Step 3.2 artifacts; never promote a weak buyer by hiding its controls."""
import argparse
import ast
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
BASE=ROOT/'output/backpack_v2/stage3_2'


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--primary',default='prototype-v3');args=parser.parse_args()
    out=BASE/args.primary;summary=read(out/'summary.json');archive=read(out/'frozen-archive.json')
    assert not summary['evolution_errors'] and not summary['confirmation_errors']
    assert summary['evolution_history_actual_fights']>0 and summary['evolution_history_search_uses']>0
    assert sha(out/'frozen-archive.json')==summary['frozen_archive_sha256']
    partitions=read(out/'partitions.json');groups={k:set(v) for k,v in partitions['groups'].items()}
    assert not groups['search']&groups['fitness'] and not groups['fitness']&groups['confirmation']
    assert not groups['search']&groups['confirmation']
    evolution=[read(p) for p in (out/'evaluations').glob('*.json')]
    confirmation=[read(p) for p in (out/'confirmation').glob('*.json')]
    runs=[r for e in evolution for r in e['runs']]+confirmation
    assert all(r['terminated'] and not r['error'] and r['score']==r['wins']==r['reward'] for r in runs)
    assert all(1<=r['rounds']<=18 and r['reason'] in ('zero_hearts','round_limit') for r in runs)
    assert all(r['hearts']==0 if r['reason']=='zero_hearts' else r['rounds']==18 for r in runs)
    for e in evolution:
        assert e['quality']==sum(r['wins'] for r in e['runs'])/len(e['runs'])
    for r in runs:
        assert len(r['turns'])==r['rounds']
        for t in r['turns']:
            assert t['before']['hearts']>0
            assert t['combat']['live_deferred']
            assert t['opponent'] not in t['search_opponents']
            assert all(len(a['scalars'])==4 and a['scalars'][2]>0 for a in t['actions'])
    action_counts=Counter(a['action']['type'] for r in runs for t in r['turns'] for a in t['actions'])
    assert set(action_counts)=={'buy','sell','lock','reroll','end'}
    fallback=[t for r in runs for t in r['turns'] if t['placement'].get('rejected_search_candidate')]
    latencies=[t['placement']['wall_s'] for r in runs for t in r['turns']]
    # Old experiment outputs remain byte-identical. Four shop-interface source
    # fixes are intentional and recorded separately from the frozen networks.
    preserved={};mismatch=[]
    for stage,key in [('stage1','results_sha256'),('stage2','result_sha256'),('stage2_1','outputs_sha256'),
                      ('stage2_1/step2','artifact_sha256'),('stage2_2','artifact_sha256'),('stage2_warm_start','artifact_sha256')]:
        directory=ROOT/'output/backpack_v2'/stage;items=read(directory/'manifest.json')[key]
        for name,expected in items.items():
            path=ROOT/name
            if not path.exists():path=directory/name
            if sha(path)!=expected:mismatch.append(str(path))
        preserved[stage]=len(items)
    old=read(BASE/'prior-stage3_1-alignment-sha256.json');source_changes=[];alignment_outputs=0
    for name,expected in old.items():
        if name.startswith('backpack_v2/') or name.startswith('tools/'):
            if sha(ROOT/name)!=expected:source_changes.append(name)
        else:
            alignment_outputs+=1
            if sha(ROOT/name)!=expected:mismatch.append(name)
    allowed={'backpack_v2/shop_runtime.py','backpack_v2/shop_scripts.py','backpack_v2/shop_crafting.py','backpack_v2/shop_solver.py'}
    assert set(source_changes)==allowed,source_changes
    prior=read(ROOT/'output/backpack_v2/stage3_1_alignment/prior-stage3_1-sha256.json')
    for name,expected in prior.items():
        if sha(ROOT/name)!=expected:mismatch.append(name)
    preserved['stage3_1']=len(prior);preserved['stage3_1_alignment']=alignment_outputs
    assert not mismatch,mismatch
    frozen=read(ROOT/'output/backpack_v2/stage3_1/preservation.json')['frozen_source_sha256']
    assert all(sha(ROOT/name)==expected for name,expected in frozen.items())
    from backpack_v2.purchase_policy import GENOME_DIM
    from backpack_v2.purchase_pool import OpponentRepository
    from backpack_v2.shop_catalog import shop_catalog
    repository=OpponentRepository(read(ROOT/'output/backpack_v2/late119b/frozen/search-train.json'))
    for path in sorted(out.glob('archive-generation-*.json')):
        generation=int(re.search(r'generation-(\d+)',path.name)[1])
        for elite in read(path)['cells']:
            for run in elite['evaluation']['runs']:
                repository.add_completed_training_run(run,elite['genome']['identifier'],generation)
    write(out/'history-opponents.json',repository.history_record())
    online=[f'backpack_v2/purchase_{name}.py' for name in ('policy','archive','pool','rollout')]
    literals={}
    for name in online:
        strings={n.value for n in ast.walk(ast.parse((ROOT/name).read_text())) if isinstance(n,ast.Constant) and isinstance(n.value,str)}
        literals[name]=sorted(strings&set(shop_catalog().items))
    assert not any(literals.values())
    tests=(BASE/'regression-final.log').read_text();count=int(re.search(r'Ran (\d+) tests',tests)[1])
    assert tests.rstrip().endswith('OK') and count>=137
    original=read(BASE/'original-regression/original-rules-comparison.json')
    assert not original['failures'] and original['checks']==6286
    deltas=summary['paired_vs_random_buy4']
    strength=deltas['champion']['paired_seed_bootstrap_95'][0]>0
    manifest=dict(stage='3.2',status='prototype_functional_acceptance_complete',primary=args.primary,
        neural_training_started=False,step3_3_started=False,imitation_used=False,
        objective='actual terminal total wins under real five-heart rules',
        genotype_parameters=GENOME_DIM,tests_passed=count,original_rule_checks=original['checks'],
        actual_run_count=len(runs),evolution_games=sum(len(e['runs']) for e in evolution),
        confirmation_games=len(confirmation),native_lifecycle_fights=sum(r['rounds'] for r in runs),
        passive_diagnostic_replays=len(runs),early_deaths=sum(r['reason']=='zero_hearts' for r in runs),
        max_round_reached=max(r['rounds'] for r in runs),action_counts=dict(action_counts),
        niches=len(archive['cells']),core_items=sorted({e['niche'][0] for e in archive['cells']}),
        damage_families=sorted({e['niche'][1] for e in archive['cells']}),
        historical_actual_fights=summary['evolution_history_actual_fights'],historical_search_uses=summary['evolution_history_search_uses'],
        historical_policy_boards=sum(len(rows) for rows in repository.past.values()),
        invalid_candidate_fallbacks=len(fallback),placement_latency=dict(mean=sum(latencies)/len(latencies),max=max(latencies)),
        comparisons=deltas,strength_significantly_above_buy4=strength,
        promoted_to_default=False,confirmation_used_for_selection=False,
        preserved_outputs=preserved,changed_shop_sources=source_changes,frozen_sources_verified=len(frozen),
        item_name_literals=literals,frozen_archive_sha256=summary['frozen_archive_sha256'],
        created_utc=datetime.now(timezone.utc).isoformat())
    write(BASE/'acceptance.json',manifest)
    sources=online+['backpack_v2/test_purchase_ai.py','tools/run_purchase_ai.py','tools/play_purchase_ai.py',
        'tools/purchase_baselines.py','tools/finalize_purchase_ai.py']+source_changes
    for name in sources:
        target=BASE/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    manifest['source_sha256']={name:sha(ROOT/name) for name in sources}
    write(BASE/'manifest.json',manifest)
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
