"""Resumable local combat replay generation, graph ranking and held-out evaluation."""
from __future__ import annotations
import collections
import contextlib
import copy
import hashlib
import io
import json
import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .board import occupied, placements, is_bag, validate_layout, to_engine_lineup
from .relations import features, heuristic
from .search import wilson


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)); tmp.replace(path)


def layout_key(layout):
    return json.dumps([(e['id'], e['at'], e.get('r', 0)) for e in layout['items']], separators=(',', ':'))


def mutate(source, item_db, rng, steps=1, allow_storage=False):
    """Keep instance order and bindings; every accepted move passes independent validation."""
    result = copy.deepcopy(source)
    for _ in range(steps):
        if not result['items']:
            break
        i = rng.randrange(len(result['items']))
        entry = result['items'][i]
        candidate = copy.deepcopy(result)
        if rng.random() < .35 and len(result['items']) > 1:
            j = rng.randrange(len(result['items']))
            candidate['items'][i]['at'], candidate['items'][j]['at'] = (
                candidate['items'][j]['at'], candidate['items'][i]['at'])
        else:
            # Random legal-grid anchor and directional rotation; bag moves are joint
            # proposals accepted only when every remaining item is still supported.
            p = rng.choice(list(placements(item_db, entry['id'])))
            candidate['items'][i].update(p)
        if validate_layout(candidate['items'], item_db).valid:
            result = candidate
    if allow_storage and len(result['items']) > 1 and rng.random() < .15:
        choices = [i for i, e in enumerate(result['items']) if not is_bag(item_db, e['id'])]
        if choices:
            i = rng.choice(choices)
            result.setdefault('storage', []).append(result['items'].pop(i))
    return result


def candidates_for(state, item_db, runtime, item_to_idx, count, seed, proposal=None):
    rng = random.Random(seed)
    original = {**state, 'method': 'human'}
    variants = []
    current = copy.deepcopy(state)
    seen = {layout_key(state)}
    for _ in range(max(60, count*12)):
        current = mutate(current, item_db, rng, steps=8)
        key = layout_key(current)
        if key not in seen:
            variants.append(current);seen.add(key)
    if not variants:
        return [original]
    random_layout = {**variants[-1], 'method': 'random'}
    best = max(variants, key=lambda x: heuristic(x, item_db, runtime, item_to_idx))
    layouts = [original, random_layout, {**best, 'method': 'heuristic'}]
    if proposal is not None:
        from .search import propose_layout
        proposed = propose_layout(state, item_db, seed=seed, count=2,
                                  policy=proposal, item_to_idx=item_to_idx)
        if proposed:
            layouts.append({**state, **proposed[0], 'method': 'pretrained'})
    rng.shuffle(variants)
    for variant in variants:
        if len(layouts) >= count:
            break
        layouts.append({**variant, 'method': 'mutation'})
    return layouts


def cold_start_candidates_for(state, item_db, runtime, item_to_idx, count, seed,
                              policy=None):
    """Pack only from inventory; human coordinates are never consulted."""
    from .search import propose_layout
    inventory = copy.deepcopy(state)
    for item in inventory['items']:
        item.pop('at', None)
        item.pop('r', None)
        item.pop('rotation', None)
        item.pop('row', None)
        item.pop('col', None)
        item.pop('_input_index', None)
    random_count = count if policy is None else max(1, count - count // 2)
    packed = [(x, 'cold_random') for x in propose_layout(
        inventory, item_db, seed=seed, count=random_count)]
    if policy is not None and count > 1:
        packed.extend((x, 'cold_policy') for x in propose_layout(
            inventory, item_db, seed=seed + 15485863, count=max(1,count-random_count),
            policy=policy, item_to_idx=item_to_idx))
    unique = {}
    def instance_key(entry):
        return json.dumps({k:v for k,v in entry.items() if k not in
                           ('at','r','rotation','row','col','_input_index')},
                          ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    inventory_counts=collections.Counter(instance_key(e) for e in state['items'])
    for layout, method in packed:
        layout = {**{k:v for k,v in state.items() if k not in
                     ('items','storage','human_reference')}, **layout, 'method':method}
        packed_counts=collections.Counter(instance_key(e) for e in
                                          layout['items']+layout.get('storage', []))
        if packed_counts != inventory_counts:
            raise ValueError('cold-start packing changed inventory or bound item attributes')
        unique.setdefault(layout_key(layout), layout)
    layouts = list(unique.values())
    if not layouts:
        raise ValueError('冷启动搜索没有生成合法摆盘')
    if len(layouts) > 1:
        best = max(layouts, key=lambda x: heuristic(x, item_db, runtime, item_to_idx))
        layouts = [{**copy.deepcopy(best), 'method': 'cold_heuristic'}] + [
            x for x in layouts if layout_key(x) != layout_key(best)]
        layouts = layouts[:count]
    if not layouts:
        raise ValueError('candidate packing returned no distinct legal layouts')
    return layouts


_DB = _CHARS = _RUNTIME = _INDEX = None


def init_worker():
    global _DB, _CHARS, _RUNTIME, _INDEX
    from engine.data import load_items, load_characters
    from simulator.gd_core_engine import runtime_data
    _DB, _CHARS, _RUNTIME = load_items(), load_characters(), runtime_data()
    _INDEX = {name: i+1 for i, name in enumerate(sorted(_DB))}


def evaluate_layouts(layouts, state, pool, fights, seed):
    from simulator.gd_core_engine import GDCoreEngine
    rng = random.Random(seed)
    opponents = rng.choices(pool, weights=[o['pool_weight'] for o in pool], k=fights)
    results = []
    for candidate in layouts:
        check = validate_layout(candidate['items'], _DB)
        if not check.valid:
            raise ValueError(f'candidate failed independent check: {check.errors}')
        if any(e.get('in') is not None for e in candidate['items']):
            raise ValueError('nested contents cannot be simulated by this adapter')
        player = to_engine_lineup(candidate, character=state['character'], round_no=state['round'],
                                  class_modifiers=state['class_modifiers'])
        outcomes, by_class = [], {}
        for i, opponent in enumerate(opponents):
            other = to_engine_lineup(opponent, character=opponent['character'], round_no=opponent['round'],
                                     class_modifiers=opponent['class_modifiers'])
            with contextlib.redirect_stdout(io.StringIO()):
                eng = GDCoreEngine(player, other, _DB, _CHARS, seed=seed+i, max_time=180).run()
            if not eng.fight_ended:
                raise RuntimeError(f'battle timeout: {state["name"]} vs {opponent["name"]}')
            won = int(eng.player_wins());outcomes.append(won)
            bucket = by_class.setdefault(opponent['character'], [0, 0])
            bucket[0] += won;bucket[1] += 1
        wins = sum(outcomes)
        results.append({'layout': candidate, 'wins': wins, 'fights': fights,
                        'win_rate': wins/fights, 'confidence_95': wilson(wins,fights),
                        'outcomes': outcomes, 'by_class': by_class})
    return results


def replay_job(job):
    state, pool, config = job
    seed = config['seed'] + int(hashlib.sha256(state['name'].encode()).hexdigest()[:7],16)
    start = time.monotonic()
    proposal = None
    if config.get('proposal_checkpoint'):
        from .cli import _policy
        # Policy proposal on CPU avoids separate MPS contexts in simulator workers.
        proposal = _policy(config['proposal_checkpoint'], state, _INDEX, _DB, device_name='cpu')
    if config.get('cold_start'):
        layouts = cold_start_candidates_for(state, _DB, _RUNTIME, _INDEX,
                                            config['candidates'], seed, proposal)
    else:
        layouts = candidates_for(state, _DB, _RUNTIME, _INDEX, config['candidates'], seed, proposal)
    results = evaluate_layouts(layouts, state, pool, config['fights'], seed)
    return {'schema': 2, 'run': state['run'], 'split': state['split'], 'name': state['name'],
            'round': state['round'], 'character': state['character'], 'seed': seed,
            'seconds': time.monotonic()-start, 'results': results,
            'human_reference': state.get('human_reference') if config.get('cold_start') else None}


def choose_states(pool, train_states, validation_states, test_states, seed, min_round=3, max_round=12,
                  exclude_runs=()):
    rng = random.Random(seed)
    excluded=set(exclude_runs)
    grouped = collections.defaultdict(list)
    # At most one state from any run in the complete replay manifest.
    for s in pool:
        if min_round <= s['round'] <= max_round and s['run'] not in excluded:
            grouped[s['split']].append(s)
    chosen = []
    for split, count in [('train', train_states), ('validation', validation_states+test_states)]:
        states = grouped[split];rng.shuffle(states);seen=set();selected=[]
        for s in states:
            if s['run'] in seen:
                continue
            selected.append(s);seen.add(s['run'])
            if len(selected) == count:
                break
        if len(selected) < count:
            raise ValueError(f'insufficient distinct runs for {split}: {len(selected)} < {count}')
        for i, s in enumerate(selected):
            chosen.append({**s, 'stage_split': split if split=='train' else
                           ('validation' if i < validation_states else 'test')})
    return chosen


def replay_config_matches(saved, current):
    return {k: v for k, v in saved.items() if k != 'workers'} == {
        k: v for k, v in current.items() if k != 'workers'}


def generate_replay(pool_path, output, *, train_states=128, validation_states=24, test_states=32,
                    candidates=8, fights=16, workers=4, seed=71, proposal_checkpoint=None,
                    min_round=3, max_round=12, gate=None, cold_start=False,
                    exclude_runs=()):
    if workers < 1 or fights < 1 or candidates < 4:
        raise ValueError('workers/fights must be positive; candidates >= 4')
    gate_result = json.loads(Path(gate).read_text()) if gate else {}
    if not gate_result.get('passed'):
        raise ValueError('passing scorer gate required before combat label generation')
    pool_data = json.loads(Path(pool_path).read_text());pool=pool_data['snapshots']
    config = dict(train_states=train_states, validation_states=validation_states, test_states=test_states,
                  candidates=candidates, fights=fights, workers=workers, seed=seed,
                  proposal_checkpoint=proposal_checkpoint, min_round=min_round, max_round=max_round,
                  cold_start=cold_start, exclude_runs=sorted(exclude_runs),
                  candidate_generator_version=3)
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    manifest_path=out/'manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if not replay_config_matches(manifest['config'], config) or manifest['pool_signature'] != pool_data['signature']:
            raise ValueError('resume configuration/source mismatch; use a new replay directory')
        states=manifest['states']
    else:
        states=choose_states(pool,train_states,validation_states,test_states,seed,min_round,max_round,
                             exclude_runs)
        if cold_start:
            states=[{**s, **({'human_reference': {'items':copy.deepcopy(s['items']),
                                                   'storage':copy.deepcopy(s.get('storage', []))}}
                              if s['stage_split']=='test' else {}),
                     'items':[{k:v for k,v in item.items() if k not in
                               ('at','r','rotation','row','col')} for item in s['items']]}
                    for s in states]
        if len(states) != train_states+validation_states+test_states:
            raise ValueError('not enough states remaining after excluding prior runs')
        manifest={'schema': 2, 'config': config, 'pool_signature': pool_data['signature'],
                  'gate': gate_result, 'states': states}
        atomic_json(manifest_path,manifest)
    state_runs={s['run'] for s in states}
    buckets=collections.defaultdict(list)
    for s in pool:
        if s['run'] not in state_runs:
            buckets[(s['split'],s['round'])].append(s)
    jobs=[]
    for i,s in enumerate(states):
        target=out/f'state-{i:05d}.json'
        if target.exists():
            continue
        opponents=buckets[('train' if s['stage_split']=='train' else 'validation',s['round'])]
        if not opponents:
            raise ValueError('empty round-matched opponent bucket')
        jobs.append((i,(s,opponents,config)))
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),
                             initializer=init_worker, max_tasks_per_child=4) as executor:
        # A bounded number of tasks are in flight; completed snapshots are atomic.
        pending={}
        iterator=iter(jobs)
        def submit_one():
            entry=next(iterator,None)
            if entry is not None:
                i,job=entry;pending[executor.submit(replay_job,job)]=i
        for _ in range(workers*2):submit_one()
        from concurrent.futures import wait,FIRST_COMPLETED
        completed=0
        while pending:
            ready,_=wait(pending,timeout=30,return_when=FIRST_COMPLETED)
            if not ready:
                print(json.dumps({'phase':'replay','completed':completed,'pending':len(pending),
                                  'seconds':round(time.monotonic()-start,1)}),flush=True)
            for future in ready:
                i=pending.pop(future)
                result=future.result();result['split']=states[i]['stage_split']
                atomic_json(out/f'state-{i:05d}.json',result)
                completed+=1
                if completed % 4 == 0:
                    print(json.dumps({'phase':'replay','completed':completed,'remaining':len(jobs)-completed,
                                      'seconds':round(time.monotonic()-start,1)}),flush=True)
                submit_one()
    return manifest


def train_value(replay_dir, checkpoint, *, epochs=60, batch_size=32, device='auto', seed=73, resume=False,
                feature_version=2, split_digest=None, paired_ranking=False):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from .train import device_for
    from .value import LayoutValue,collate,VALUE_KIND,VALUE_KIND_V3,VALUE_KIND_V4,VALUE_KIND_V5,value_features,confident_preferences,feature_signature
    from engine.data import load_items
    from simulator.gd_core_engine import runtime_data
    if paired_ranking and feature_version not in (3,4):raise ValueError('paired value training requires directed features')
    if feature_version==4 and not paired_ranking:raise ValueError('contact ranking requires paired evidence')
    torch.set_num_threads(4);torch.manual_seed(seed)
    db=load_items();runtime=runtime_data();index={n:i+1 for i,n in enumerate(sorted(db))}
    def feature_row(c,cache):
        if feature_version==3:
            # The legacy training entry must produce checkpoints whose loader
            # uses these exact historical features, including its predicates.
            from .legacy_value_r5 import value_features as legacy_features
            return legacy_features(c,db,runtime,index,version=3,predicate_cache=cache)
        return value_features(c,db,runtime,index,version=feature_version,predicate_cache=cache)
    roots=[Path(p) for p in str(replay_dir).split(',') if p]
    if not roots:raise ValueError('at least one replay required')
    groups=[];digest=hashlib.sha256()
    all_runs=set();test_runs=set()
    for root in roots:
        manifest=json.loads((root/'manifest.json').read_text())
        if feature_version==4:
            from .provenance import fingerprints
            from .protocol import PROTOCOL
            cfg=manifest.get('config',{});current=fingerprints()
            if (cfg.get('protocol')!=PROTOCOL or any(cfg.get('fingerprints',{}).get(k)!=current[k] for k in ('rules','items','oracle'))):
                raise ValueError('contact-ranking replay protocol/rules mismatch')
            digest.update((root/'manifest.json').read_bytes())
        if split_digest and manifest.get('split_digest')!=split_digest:
            raise ValueError('replay split mismatch')
        missing=[i for i in range(len(manifest['states']))
                 if not (root/f'state-{i:05d}.json').exists()]
        if missing:raise ValueError(f'replay incomplete: {root}: {len(missing)} states missing')
        for path in sorted(root.glob('state-*.json')):
            row=json.loads(path.read_text())
            if row['run'] in all_runs:
                raise ValueError('duplicate run across replay sources')
            all_runs.add(row['run'])
            if row['split']=='test':
                test_runs.add(row['run']);continue
            if row['split'] not in ('train','validation'):
                raise ValueError('unknown replay split')
            digest.update(path.read_bytes())
            predicate_cache={}
            if feature_version==4:
                for r in row['results']:
                    outcomes=r.get('outcomes',[])
                    if (r['fights']<=0 or len(outcomes)!=r['fights'] or sum(outcomes)!=r['wins']
                            or any(x not in (0,1) for x in outcomes)):
                        raise ValueError('unfinished or inconsistent paired labels')
            groups.append((row['split'],row['run'],[(feature_row(r['layout'],predicate_cache),
                                                   r['wins'],r['fights'],r.get('outcomes')) for r in row['results']]))
    train=[g for g in groups if g[0]=='train'];valid=[g for g in groups if g[0]=='validation']
    if not train or not valid:raise ValueError('both training and validation runs required')
    if {g[1] for g in train} & {g[1] for g in valid}:raise ValueError('run split leakage')
    device=device_for(device);model=LayoutValue(len(index),version=feature_version).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=1e-3)
    rng=random.Random(seed);first=0;best=float('inf');history=[];best_model=None
    best_bce=float('inf');best_epoch=0
    replay_digest=digest.hexdigest()
    if resume and Path(checkpoint).exists():
        state=torch.load(checkpoint,map_location=device,weights_only=False)
        if state.get('split_digest')!=split_digest:raise ValueError('checkpoint split mismatch')
        if state['item_to_idx']!=index:raise ValueError('checkpoint index mismatch')
        if state['metadata'].get('replay_digest')!=replay_digest:
            raise ValueError('resume replay content mismatch')
        if state['metadata'].get('paired_ranking',False)!=paired_ranking:raise ValueError('resume ranking mode mismatch')
        if state['metadata'].get('feature_version',3)!=feature_version:raise ValueError('resume feature version mismatch')
        if feature_version==4 and state['metadata'].get('feature_signature')!=feature_signature():raise ValueError('resume feature implementation mismatch')
        if state['metadata'].get('selection_metric')!='selection_regret':
            raise ValueError('checkpoint selection metric mismatch; use a new checkpoint')
        model.load_state_dict(state.get('last_model',state['model']))
        optimizer.load_state_dict(state['optimizer']);first=state['epoch'];best=state['best_validation']
        history=state.get('history',[]);best_model=copy.deepcopy(state['model'])
        best_bce=state['best_bce'];best_epoch=state['best_epoch']
        if 'random_state' in state:rng.setstate(state['random_state'])
        if 'torch_state' in state:torch.set_rng_state(state['torch_state'].cpu())
        if 'train_order' in state:
            lookup={g[1]:g for g in train};train=[lookup[key] for key in state['train_order']]
    def measure(group_list):
        model.eval();bce_sum=0;count=0;concordant=pair_count=0;regret=[]
        with torch.no_grad():
            for _,_,records in group_list:
                pred=model(*collate([r[0] for r in records],device))
                targets=torch.tensor([r[1]/r[2] for r in records],device=device)
                bce_sum+=float(F.binary_cross_entropy_with_logits(pred,targets,reduction='sum'))
                count+=len(records)
                p=pred.cpu().tolist();truth=targets.cpu().tolist()
                regret.append(max(truth)-truth[max(range(len(p)),key=lambda i:p[i])])
                for i in range(len(p)):
                    for j in range(i):
                        supported=abs(truth[i]-truth[j])>=.125
                        if paired_ranking:
                            from .round5 import paired_evidence
                            supported=paired_evidence(records[i][3],records[j][3])['supported']
                        if supported:
                            pair_count+=1;concordant+=int((p[i]-p[j])*(truth[i]-truth[j])>0)
        return {'bce':bce_sum/count,'pair_accuracy':concordant/max(1,pair_count),
                'pairs':pair_count,'selection_regret':float(np.mean(regret))}
    for epoch in range(first,first+epochs):
        rng.shuffle(train);model.train();total=0;steps=0
        for start in range(0,len(train),max(1,batch_size//8)):
            selected=train[start:start+max(1,batch_size//8)]
            records=[r for _,_,rs in selected for r in rs]
            prediction=model(*collate([r[0] for r in records],device))
            targets=torch.tensor([r[1]/r[2] for r in records],device=device)
            loss=F.binary_cross_entropy_with_logits(prediction,targets)
            ranking=[];offset=0
            for _,_,rs in selected:
                size=len(rs);p=prediction[offset:offset+size];t=targets[offset:offset+size];offset+=size
                diff=t.unsqueeze(1)-t.unsqueeze(0);mask=diff.abs().ge(.125)
                if paired_ranking:
                    from .round5 import paired_evidence
                    mask=torch.zeros((size,size),device=device,dtype=torch.bool)
                    confidence=torch.zeros((size,size),device=device)
                    for i in range(size):
                        for j in range(i):
                            e=paired_evidence(rs[i][3],rs[j][3])
                            if e['supported']:
                                mask[i,j]=True;confidence[i,j]=1-e['p_two_sided']
                elif feature_version==3:
                    # Shared outcomes remain available for paired reports; use
                    # conservative Wilson separation for training preferences.
                    ns=torch.tensor([r[2] for r in rs],device=device)
                    mask=confident_preferences(t,ns)
                if bool(mask.any()):
                    margin=p.unsqueeze(1)-p.unsqueeze(0)
                    if paired_ranking:
                        soft=.5+.5*confidence[mask]*diff[mask].sign()
                        ranking.append(F.binary_cross_entropy_with_logits(margin[mask],soft,
                            weight=(diff[mask].abs()*4).clamp(max=1)))
                    else:ranking.append((F.softplus(-margin[mask]*diff[mask].sign())*diff[mask].abs()).mean())
            if feature_version==4:
                if not ranking:continue
                loss=torch.stack(ranking).mean()
            elif ranking:
                rloss=torch.stack(ranking).mean()
                loss=(0.35*loss+1.5*rloss) if paired_ranking else (loss+rloss)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
            total+=float(loss.detach());steps+=1
        validation=measure(valid)
        history.append({'epoch':epoch+1,'loss':total/max(1,steps),'validation':validation})
        # The deployed task selects a layout within one inventory. Prefer
        # validation selection regret; BCE only breaks ties in that objective.
        tie=-validation['pair_accuracy'] if feature_version==4 else validation['bce']
        if (validation['selection_regret'], tie) < (best, best_bce):
            best=validation['selection_regret'];best_bce=tie;best_epoch=epoch+1
            best_model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        path=Path(checkpoint);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
        torch.save({'kind':VALUE_KIND_V5 if feature_version==4 else VALUE_KIND_V4 if paired_ranking else VALUE_KIND_V3 if feature_version==3 else VALUE_KIND,
                    'split_digest':split_digest,'model':best_model,'last_model':model.state_dict(),
                    'optimizer':optimizer.state_dict(),'epoch':epoch+1,'item_to_idx':index,
                    'best_validation':best,'best_bce':best_bce,'best_epoch':best_epoch,
                    'history':history,'random_state':rng.getstate(),
                    'train_order':[g[1] for g in train],
                    'torch_state':torch.get_rng_state(),
                    'metadata':{'device':str(device),'train_runs':len(train),'validation_runs':len(valid),
                                'replay_digest':replay_digest,
                                'selection_metric':'selection_regret',
                                'paired_ranking':paired_ranking,
                                'feature_version':feature_version,'objective':'paired_ranking_only' if feature_version==4 else 'legacy_mixed',
                                'legacy_forward':'r5' if feature_version!=4 else None,
                                'feature_signature':feature_signature() if feature_version==4 else None,
                                'fingerprints':fingerprints() if feature_version==4 else None,
                                'preference_filter':'paired_exact_sign95_soft' if paired_ranking else 'wilson95_separation' if feature_version==3 else 'gap_0.125',
                                'test_runs_excluded':len(test_runs),
                                'replay':','.join(str(p.resolve()) for p in roots)}},tmp);tmp.replace(path)
        if (epoch+1)%5==0 or epoch==first:
            print(json.dumps({'phase':'value_train','device':str(device),**history[-1]}),flush=True)
    return history
