"""Actual C++ lifecycle and Step2 adapter acceptance, with no buying optimizer.

Random shopping below is an engineering exerciser, not a buying policy result.
Historical battles may end early. Synthetic HP fixtures test only lifecycle.
"""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import json
import random
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'output/backpack_v2/stage3_1_alignment'

from backpack_v2.live_shop import LiveShopEnv
from backpack_v2.shop_solver import place_inventory,prepare_shop_solver,physical_legal
from backpack_v2.solver import load_solver_context
from backpack_v2.late_oracle import _board
from backpack_v2.persistent_effects import resolve_board


def random_shopping(env,rng):
    # Uniform legal operations; no item name, class or value judgement.
    for _ in range(4):
        choices=[i for i,o in enumerate(env.offers) if o and o.price<=env.progress.gold]
        if not choices:break
        env.buy(rng.choice(choices))
    if env.special and env.progress.gold>=env.reroll_cost():env.reroll()
    if rng.random()<.5 and env.progress.gold>=env.reroll_cost():env.reroll()
    if not env.special and rng.random()<.3:
        choices=[i for i,o in enumerate(env.offers) if o]
        if choices:env.lock(rng.choice(choices))


def fixture(round_no,health):
    board=_board([]);board.update(round=round_no,health_override=health,name=f'synthetic-hp-{health}:r{round_no}')
    return board


def main():
    setup_start=time.monotonic()
    import torch
    torch.set_num_threads(1)
    ctx=load_solver_context(surrogate_ckpt=ROOT/'output/backpack_v2/checkpoints/surrogate_v4_best.pt',
        policy_ckpt=ROOT/'output/backpack_v2/checkpoints/policy_v4.pt',device='cpu',n_threads=4,allow_missing=False)
    prepare_shop_solver()
    preparation_s=time.monotonic()-setup_start
    pool=json.loads((ROOT/'output/backpack_v2/late119b/frozen/search-train.json').read_text())
    rounds=defaultdict(list)
    for board in pool:rounds[board['round']].append(board)
    report=dict(scope='actual live_deferred C++ combat; uniform shopping is only an engineering exerciser',
        preparation_s=preparation_s,runs=[],placement=[],errors=[])
    # Inventory change, socket filling and bag oversupply use the real bridge.
    for name,extras in [('ordinary',[]),('surplus_bags',['Leather Bag']*30)]:
        env=LiveShopEnv(seed=880)
        for key in extras:env.storage.append(env._entry(key))
        random_shopping(env,random.Random(880))
        before=env.owned();res=place_inventory(env,rounds[1][:4],ctx=ctx,seed=880,speed='round')
        if env.owned()!=before or not physical_legal(env.inventory_state()):raise AssertionError('Placement conservation')
        report['placement'].append(dict(case=name,**res['shop_placement'],origin=res['origin']))
        print('placement',report['placement'][-1],flush=True)
    from backpack_v2.test_live_shop import fixture as inventory_fixture,offer
    env=inventory_fixture([('Wooden Sword',0,0,['Chipped Ruby']),('Whetstone',0,1)],seed=881)
    env.end_shop();env.fight_against(fixture(1,1),seed=881)
    hero=next(e for e in env.items if e['id']=='Hero Sword')
    if hero['gems']!=['Chipped Ruby']:raise AssertionError('Crafting lost socketed gem')
    identity=hero['instance_id']
    for key in ('Leather Bag','Chipped Topaz'):
        offer(env,key);env.buy(0)
    before=env.owned()
    res=place_inventory(env,rounds[2][:4],ctx=ctx,seed=881,speed='quick')
    if env.owned()!=before or not any(e.get('instance_id')==identity for e in env.items+env.storage):
        raise AssertionError('Actual crafting-to-new-shopping inheritance lost inventory identity')
    report['compound_transition']=dict(native_battle=env.combat_log[-1],
        hero_identity_preserved=True,inventory_conserved=True,placement=res['shop_placement'])
    cases=[('synthetic_eighteen',901),('synthetic_mixed',902),('synthetic_shopping_eighteen',903)]+[('historical_random',s) for s in range(910,918)]
    mixed=[False]*4+[True]*10+[False]+[True]*3
    for kind,seed in cases:
        env=LiveShopEnv(seed=seed);rng=random.Random(seed);row=dict(kind=kind,seed=seed,rounds=[])
        try:
            while not env.progress.terminated:
                rnd=env.progress.round
                # Synthetic cases preserve the original starting inventory;
                # actual shopping/insertion is exercised by all historical runs.
                if kind in ('historical_random','synthetic_shopping_eighteen'):random_shopping(env,rng)
                if kind=='historical_random':
                    candidates=rng.sample(rounds[rnd],min(9,len(rounds[rnd])))
                    panel=candidates[:4];opponent=candidates[-1]
                else:panel=[fixture(rnd,1)];opponent=fixture(rnd,1 if kind in ('synthetic_eighteen','synthetic_shopping_eighteen') or mixed[rnd-1] else 1000000)
                res=place_inventory(env,panel,ctx=ctx,seed=seed*100+rnd,speed='quick')
                if not physical_legal(env.inventory_state()):raise AssertionError('Illegal accepted board')
                env.end_shop();env.fight_against(opponent,seed=seed*100+rnd)
                row['rounds'].append(dict(**env.combat_log[-1],placement=res['shop_placement'],
                    gold=env.progress.gold,owned=dict(env.owned()),board=env.previous_board))
            row.update(wins=env.progress.wins,hearts=env.progress.hearts,ended=env.progress.rounds_played,
                reason=env.progress.termination_reason,reward=sum(env.rewards),ledger=env.ledger)
            if sum(env.rewards)!=env.progress.wins:raise AssertionError('Reward is not real total wins')
            if kind in ('synthetic_eighteen','synthetic_shopping_eighteen') and env.progress.rounds_played!=18:raise AssertionError('18-round boundary failed')
            if kind=='synthetic_mixed' and env.results!=mixed:raise AssertionError('Mixed fixture did not produce expected actual native outcomes')
        except Exception:
            row['error']=traceback.format_exc();report['errors'].append(dict(kind=kind,seed=seed,error=row['error']))
        report['runs'].append(row)
        (OUT/'native-loop-progress.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print(kind,seed,{k:row.get(k) for k in ('wins','hearts','ended','error')},flush=True)
    report['run_battle_count']=sum(len(r['rounds']) for r in report['runs'])
    report['battle_count']=report['run_battle_count']+int('compound_transition' in report)
    walls=[p['placement']['wall_s'] for r in report['runs'] for p in r['rounds']]
    report['quick_latency']=dict(count=len(walls),mean=sum(walls)/len(walls) if walls else None,max=max(walls,default=None))
    report['historical_summary']=[{k:r[k] for k in ('seed','wins','hearts','ended','reason')} for r in report['runs'] if r['kind']=='historical_random' and 'error' not in r]
    (OUT/'native-loop.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print('finished',report['battle_count'],'errors',len(report['errors']),report['quick_latency'])
    return bool(report['errors'])

if __name__=='__main__':sys.exit(main())
