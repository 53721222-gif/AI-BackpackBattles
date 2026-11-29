"""Seal the independently measured shop acceptance without rerunning old stages."""
import ast
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'output/backpack_v2/stage3_1_alignment'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def write(name,data):(OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def main():
    from backpack_v2.persistent_effects import resolve_board,codecs
    from backpack_v2.shop_catalog import shop_catalog
    from backpack_v2.live_shop import LiveShopEnv
    original=read(OUT/'original-rules-comparison.json')
    audit=max(OUT.glob('hook-audit-v*.json'),key=lambda p:int(re.search(r'v(\d+)',p.name)[1]))
    hooks=read(audit);native=read(OUT/'native-loop.json')
    log=(OUT/'all-tests-final.log').read_text()
    test_count=int(re.search(r'Ran (\d+) tests',log)[1])
    assert test_count>=113 and log.rstrip().endswith('OK')
    assert not original['failures'] and original['checks']==6286
    assert hooks['total']==3108 and hooks['errors']==0 and not hooks['compile_audit']['compile_errors']
    assert not native['errors'] and len(native['runs'])==11
    assert all(r['ended']==18 for r in native['runs'] if r['kind'].startswith('synthetic'))
    historical=[r for r in native['runs'] if r['kind']=='historical_random']
    assert len(historical)==8 and all(r['hearts']==0 and r['reason']=='zero_hearts' for r in historical)
    assert all(r['reward']==r['wins'] for r in native['runs'])
    native['run_battle_count']=sum(len(r['rounds']) for r in native['runs'])
    native['battle_count']=native['run_battle_count']+int('compound_transition' in native)
    assert native['quick_latency']['max']<=1.5
    assert all(row['wall_s']<=row['budget_s'] for row in native['placement'])
    write('native-loop.json',native)
    preserved={};mismatches=[]
    for stage,key in [('stage1','results_sha256'),('stage2','result_sha256'),('stage2_1','outputs_sha256'),
                      ('stage2_1/step2','artifact_sha256'),('stage2_2','artifact_sha256'),('stage2_warm_start','artifact_sha256')]:
        directory=ROOT/'output/backpack_v2'/stage;pairs=read(directory/'manifest.json')[key]
        for name,expected in pairs.items():
            path=ROOT/name
            if not path.exists():path=directory/name
            if digest(path)!=expected:mismatches.append(str(path.relative_to(ROOT)))
        preserved[stage]=len(pairs)
    snapshot=read(OUT/'prior-stage3_1-sha256.json')
    for name,expected in snapshot.items():
        if digest(ROOT/name)!=expected:mismatches.append(name)
    preserved['stage3_1']=len(snapshot)
    frozen=read(ROOT/'output/backpack_v2/stage3_1/preservation.json')['frozen_source_sha256']
    for name,expected in frozen.items():
        if digest(ROOT/name)!=expected:mismatches.append(name)
    assert not mismatches,mismatches
    write('preservation.json',dict(preserved_outputs=preserved,frozen_sources=len(frozen),mismatches=mismatches))
    pool=read(ROOT/'output/backpack_v2/late119b/frozen/search-train.json');encoded=resolved=0
    for board in pool:
        encoded+=sum(e.get('pd') is not None for f in ('items','storage') for e in board.get(f,[]))
        result=resolve_board(board)
        resolved+=sum(e.get('pd') is not None and e.get('effects') is not None for f in ('items','storage') for e in result.get(f,[]))
    assert encoded==resolved==270
    online=['shop_scripts.py','shop_runtime.py','shop_crafting.py','shop_trade.py','live_shop.py','shop_solver.py','persistent_effects.py']
    literals={}
    for name in online:
        path=ROOT/'backpack_v2'/name
        strings={n.value for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.Constant) and isinstance(n.value,str)}
        literals[str(path.relative_to(ROOT))]=sorted(strings&set(shop_catalog().items))
    assert not any(literals.values()),literals
    write('persistent-and-freeze-audit.json',dict(board_count=len(pool),encoded_items=encoded,resolved_items=resolved,
        codec_capabilities=len(codecs()),online_item_name_literals=literals,training_started=False,
        weights={p:digest(ROOT/p) for p in frozen if p.endswith(('.pt','.dylib'))}))
    assert LiveShopEnv().require_purchase_evaluation_ready()
    summary=dict(status='reaper_shop_acceptance_complete',scope='standard Reaper/default arena/loadout0',
        tests_passed=test_count,original_checks=original['checks'],original_differences=len(original['failures']),
        original_recipes=original['recipe_count'],hook_paths=hooks['total'],hook_errors=hooks['errors'],
        hook_artifact=audit.name,native_battles=native['battle_count'],native_runs=len(native['runs']),
        synthetic_full_runs=3,historical_runs=8,historical_rounds=[r['ended'] for r in historical],
        actual_total_win_rewards_verified=True,quick_latency=native['quick_latency'],
        round_placement=native['placement'],startup_preparation_s=native['preparation_s'],
        persistent_items_resolved=resolved,old_outputs_verified=sum(preserved.values()),
        policy_optimizer_started=False,training_started=False,resource_repair_default=False,
        limitations=['Shop RNG is reproducible within Python, not bit-identical to Godot PCG/cosmetic draws',
                     'Godot comparison checks economic rules/data/callbacks, not full UI-scene parity',
                     'Synthetic full runs test lifecycle; uniform-shopping historical runs do not measure buying-AI strength',
                     'Other character/loadout/custom-mode acceptance remains gated'])
    write('acceptance.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
