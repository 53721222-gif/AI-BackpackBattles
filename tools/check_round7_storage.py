"""Same weights, optional-storage decoder ablation; development only."""
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    import torch
    from backpack_ai.stage4 import evaluate_search
    from backpack_ai.provenance import atomic_json
    from tools.finalize_backpack_round7 import comparison
    root=Path('output/backpack_ai/round7');reports={}
    for group in ('control','prefix'):
        source=root/f'policy-{group}.pt';target=root/f'policy-{group}-storage.pt'
        if not target.exists():
            state=torch.load(source,map_location='cpu',weights_only=False)
            state['allow_voluntary_storage']=True
            state['decoder_version']='all-optional-storage-v1'
            state['decoder_ablation']={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'same_weights':True}
            torch.save(state,target)
        reports[group]=evaluate_search('output/backpack_ai/round5/experiment',root/f'development-{group}-storage-28.json',
            policy=str(target),workers=4,seconds=30,fights=128,seed=647,limit=28,
            baseline_report=str(root/'development-baseline-128.json'))
    old={g:json.loads((root/f'development-{g}-128.json').read_text()) for g in ('control','prefix','baseline')}
    comparisons={group+'_storage_minus_legacy':comparison(reports[group]['rows'],old[group]['rows'][:28])
                 for group in ('control','prefix')}
    comparisons['prefix_storage_minus_control_storage']=comparison(reports['prefix']['rows'],reports['control']['rows'])
    comparisons['prefix_storage_minus_baseline']=comparison(reports['prefix']['rows'],old['baseline']['rows'][:28])
    result={'states':28,'same_training_weights':True,'comparisons':comparisons,
        'win_rates':{g:r['methods']['ai_search']['win_rate'] for g,r in reports.items()},
        'formal_test_used':False,'scope':'secondary decoder diagnostic; no validation promotion from a 28-inventory result'}
    atomic_json(root/'storage-diagnostic.json',result);print(json.dumps(result))


if __name__=='__main__':main()
