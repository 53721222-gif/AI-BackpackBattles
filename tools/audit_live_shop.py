"""Enumerate original shop hooks; diagnostics are not buying-policy results."""
from copy import copy,deepcopy
from collections import Counter
from pathlib import Path
import json
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backpack_v2.live_shop import LiveShopEnv
from backpack_v2.shop_runtime import ShopRuntime,ScriptItem
from backpack_v2.shop_scripts import compiled_scripts
from backpack_v2.board_ops import is_valid_layout_fast
from backpack_v2.late_oracle import _board


def main():
    out=ROOT/'output/backpack_v2/stage3_1_alignment';out.mkdir(exist_ok=True)
    base=LiveShopEnv(seed=0);records=[]
    _,compile_audit,_=compiled_scripts()
    skipped=[]
    probe=ShopRuntime(base)
    with probe.active():released_items={key:probe.book.getDescriptor(key).isReleased() for key in base.catalog.items}
    for number,key in enumerate(base.catalog.items):
        if not released_items[key]:skipped.append(dict(item=key,reason='Original descriptor is unreleased'));continue
        hooks=('ready','onBought','onDropped','shopEntered','reroll','crafting') if '--extended' in sys.argv else ('ready','onBought','shopEntered')
        for hook in hooks:
            env=copy(base)
            env.__dict__.update({k:deepcopy(v) for k,v in base.__dict__.items() if k not in ('catalog','rules')})
            env.items=[];env.storage=[];env.offers=[None]*5;env.stashed=None;env.script_data={}
            env.progress=__import__('dataclasses').replace(env.progress,gold=100)
            for e in _board([])['items']:
                env.items.append(dict(env._entry(e['id']),at=e['at'],r=e['r']))
            entry=env._entry(key);placed=False
            if env.catalog.items[key].types[0]=='bag':
                env.items=[dict(entry,at=[0,0],r=0)];entry=env.items[0];placed=True
            else:
                env.storage.append(entry)
                for row in range(7):
                    for col in range(9):
                        trial=dict(entry,at=[row,col],r=0)
                        if is_valid_layout_fast(env.items+[trial],[]):
                            env.storage.remove(entry);env.items.append(trial);entry=trial;placed=True;break
                    if placed:break
            record=dict(item=key,hook=hook,placed=placed)
            if hook=='onDropped':
                # A newly offered item has not previously run inventory-ready.
                # Do not accidentally construct it as an owned item while the
                # runtime refreshes its class inventory before this delivery.
                if entry in env.items:env.items.remove(entry)
                if entry in env.storage:env.storage.remove(entry)
                record['placed']=False
            before=env.progress.gold
            try:
                rt=ShopRuntime(env)
                with rt.active():
                    owner=ScriptItem.Owner.Shop if hook=='onDropped' else ScriptItem.Owner.PlayerInventory if placed else ScriptItem.Owner.PlayerStorageBox
                    item=rt.item(entry,owner)
                    if hook=='onBought':item.onBought()
                    elif hook=='onDropped' and item.has_method('onDropped'):
                        rt.flush_deferred();rt.store(item);item.onDropped(ScriptItem.DropResult.AddedToStorageBox)
                    elif hook=='shopEntered':item.shopEntered(True)
                    elif hook=='reroll':
                        env.progress=__import__('dataclasses').replace(env.progress,round=16)
                        env._roll_live(rt)
                    rt.flush()
                if hook=='crafting':env.end_shop();env.settle(True)
                record.update(ok=True,gold_delta=env.progress.gold-before,
                              storage=[e['id'] for e in env.storage],items=[e['id'] for e in env.items])
            except Exception:
                record.update(ok=False,error=traceback.format_exc())
            records.append(record)
        if number%50==0:print(number,len([r for r in records if not r['ok']]),flush=True)
    errors=[r for r in records if not r['ok']]
    report=dict(scope='direct original-hook execution/serialization smoke; not full-scene parity',
                compile_audit=compile_audit,records=records,total=len(records),errors=len(errors),
                skipped=skipped,
                error_kinds=dict(Counter(r['error'].splitlines()[-1] for r in errors)))
    version=1
    while (out/f'hook-audit-v{version}.json').exists():version+=1
    target=out/f'hook-audit-v{version}.json';target.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(target,report['total'],report['errors'])
    print(json.dumps(report['error_kinds'],ensure_ascii=False,indent=2))


if __name__=='__main__':main()
