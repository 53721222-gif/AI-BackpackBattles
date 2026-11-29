"""Re-extract oracle behaviors to a new file and audit live asset differences."""
import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backpack_ai.provenance import atomic_json,digest


def main():
    from simulator import extract_items as extractor
    root=Path(__file__).resolve().parents[1];out=root/'output/backpack_ai/round7'
    live=root/'assets/battle_items.json';target=out/'oracle-reextracted-items.json'
    if '--review-existing' not in sys.argv:
        shutil.copy2(live,target);extractor.DB_PATH=str(target);extractor.main()
    before=json.loads(live.read_text());after=json.loads(target.read_text());changed=[]
    for name,data in before['items'].items():
        old=data.get('behavior');new=after['items'][name].get('behavior')
        if old!=new:
            fields=sorted(k for k in set(old or {})|set(new or {}) if (old or {}).get(k)!=(new or {}).get(k))
            changed.append({'name':name,'fields':fields,'old_digest':digest(old),'oracle_digest':digest(new)})
    report={'read_only_live_assets':True,'oracle_source':extractor.ITEMS_SRC,'extracted_file':str(target),
        'changed_behaviors':changed,'class_methods_changed':before.get('class_methods')!=after.get('class_methods'),
        'live_asset_digest':digest(before),'extracted_asset_digest':digest(after),
        'scope':'extractor output comparison, including parser and enrichment differences; changes require semantic review before replacing live assets'}
    queries={'canAffect','canAffect_secondary','canAffect_tertiary','canAffect_lightning','canApplyEffect','affectsEmpty'}
    presence={'onChargeReceived','onChargeLeft','onPreDealDamage_early','onPreDealDamage_late','onDealtDamage','onCombatStart'}
    relevant=[]
    for section in ('items','class_methods'):
        for name,old in before[section].items():
            new=after[section][name]
            if section=='items':old=old.get('behavior',{});new=new.get('behavior',{})
            for group in ('methods','methods_raw'):
                for method in queries:
                    if old.get(group,{}).get(method)!=new.get(group,{}).get(method):relevant.append([section,name,group,method])
                for method in presence:
                    if (method in old.get(group,{}))!=(method in new.get(group,{})):relevant.append([section,name,group,method,'presence'])
    report['heuristic_query_differences']=relevant
    report['heuristic_queries_unchanged']=not relevant
    report['heuristic_comparison_scope']='predicate function bodies, plus event-handler existence queried by _has_any_method; handler bodies are not executed by these hints'
    report['manual_review']={'Amulet of Darkness':'environment-gated debug logging',
        'Eggscalibur':'environment-gated debug logging and dump helpers',
        'Echoing Battlecry':'environment-gated debug logging and dump helpers',
        'Con-Trap-Tron':'sprite-only size/offset','Eat-o-matic':'sprite-only size/offset',
        'Time Pendant':'extractor/onready and activation translation difference; live production kernel retains original activate()'}
    atomic_json(out/'extraction-audit.json',report);print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
