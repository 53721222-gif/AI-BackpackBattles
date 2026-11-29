"""Validated model proposals with separate combat selection and confirmation."""
from __future__ import annotations

import copy

from .board import is_bag, validate_layout


def solve_lns(payload, item_db, character_db, *, policy_checkpoint=None,
              value_checkpoint=None, opponents=None, count=16,
              combat_candidates=8, fights=64, seed=1, seconds=30,
              max_operations=256, split_digest=None, record_traces=False,
              combat_workers=1, combat_pool=None, use_feedback=True, ops_budget=None,
              independent_confirmation=True, battle_fn=None):
    import time
    from .budget import CombatPool
    start=time.monotonic();own_pool=None
    if policy_checkpoint or value_checkpoint:
        import torch
        torch.set_num_threads(1)
    if combat_workers<1:raise ValueError('combat_workers must be positive')
    if combat_pool is None and combat_workers>1 and opponents is not None:
        own_pool=CombatPool(combat_workers);combat_pool=own_pool
    try:
        result=_solve_lns(payload,item_db,character_db,policy_checkpoint=policy_checkpoint,
            value_checkpoint=value_checkpoint,opponents=opponents,count=count,
            combat_candidates=combat_candidates,fights=fights,seed=seed,seconds=seconds,
            max_operations=max_operations,split_digest=split_digest,record_traces=record_traces,
            combat_pool=combat_pool,use_feedback=use_feedback,start=start,ops_budget=ops_budget,
            independent_confirmation=independent_confirmation,battle_fn=battle_fn)
    finally:
        if own_pool:own_pool.close()
    result['search']['elapsed_seconds']=time.monotonic()-start
    result['search']['combat_workers']=combat_pool.workers if combat_pool else 1
    return result


def _solve_lns(payload, item_db, character_db, *, policy_checkpoint,
              value_checkpoint, opponents, count, combat_candidates, fights,
              seed, seconds, max_operations, split_digest, record_traces,
              combat_pool, use_feedback, start, ops_budget, independent_confirmation, battle_fn):
    """Anytime cold solve: every reported win is a completed independent fight."""
    import time
    import hashlib
    import math
    from pathlib import Path
    from simulator.gd_core_engine import runtime_data
    from .lns import improve,shortlist,Geometry
    from .provenance import unpositioned, fingerprints
    from .budget import battle, race, confirm
    battle_fn = battle if battle_fn is None else battle_fn
    if not math.isfinite(seconds) or seconds<=0 or count<1 or fights<1 or combat_candidates<1:
        raise ValueError('positive time/candidate/fight budgets required')
    if ops_budget is not None and (int(ops_budget)<1 or int(ops_budget)!=ops_budget):
        raise ValueError('ops_budget must be a positive integer')
    if payload.get('character') not in character_db or int(payload.get('round',0))<1:
        raise ValueError('valid character and round required')
    runtime=runtime_data();entries=validate_request(payload,item_db,runtime)
    state={k:v for k,v in payload.items() if k not in ('human_reference','storage','items')}
    state.update(items=[copy.deepcopy(unpositioned(e)) for e in entries],storage=[])
    index={n:i+1 for i,n in enumerate(sorted(item_db))};policy=None
    policy_split=value_split=None
    if policy_checkpoint:
        from .repair_policy import PolicyAdapter
        policy=PolicyAdapter(policy_checkpoint,item_db,runtime,state,split_digest=split_digest)
        policy_split=policy.split_digest
    values=None;value_model=None
    if value_checkpoint:
        import torch
        from .value import load_value
        value_model,meta=load_value(value_checkpoint,'cpu')
        if meta['item_to_idx']!=index:raise ValueError('value item index mismatch')
        if split_digest and meta.get('split_digest')!=split_digest:raise ValueError('value split mismatch')
        value_split=meta.get('split_digest')
    if policy_split and value_split and policy_split!=value_split:
        raise ValueError('policy/value split mismatch')
    model_splits=([policy_split] if policy_checkpoint else [])+([value_split] if value_checkpoint else [])
    reported_split=split_digest
    if reported_split is None and model_splits and all(model_splits) and len(set(model_splits))==1:
        reported_split=model_splits[0]
    setup=time.monotonic()-start
    batch_fn=combat_pool.batch if combat_pool else None
    pool=None
    if opponents is not None:
        pool=[o for o in opponents if o['round']==state['round'] and
              (not state.get('run') or o.get('run')!=state['run']) and
              (not state.get('group') or o.get('group')!=state['group'])]
        if not pool:raise ValueError('empty independent round-matched opponent pool')
    feedback=bool(use_feedback and pool)
    # Ops budget: phases are sized by operation count instead of wall clock so that
    # A/B runs are deterministic despite CPU contention (see round9 report section 7).
    if ops_budget:
        horizon=3600.0
        gen_ops=max(24,int(round(ops_budget*0.55)))
        second_ops=max(12,int(ops_budget)-gen_ops)
        generation_deadline=start+horizon
    else:
        horizon=None
        gen_ops=second_ops=max_operations
        generation_deadline=start+seconds*(5.5 if feedback else 7.5)/30
    if generation_deadline<=time.monotonic():
        raise ValueError('time budget exhausted loading models; increase time budget')
    layouts,search=improve(state,item_db,runtime,seed=seed,count=count,
                           seconds=max(1.0,generation_deadline-time.monotonic()),
                           max_operations=gen_ops,policy=policy)
    geo=Geometry(item_db,runtime)
    predicate_cache={}
    def contenders(proposals,local_seed):
        vals=None
        if value_model:
            import torch
            from .value import collate,value_features
            with torch.no_grad():
                vals=value_model(*collate([value_features(c,item_db,runtime,index,value_model,predicate_cache=predicate_cache) for c in proposals],'cpu')).tolist()
        order=shortlist(proposals,geo,combat_candidates,local_seed,vals)
        return [proposals[i] for i in order],([vals[i] for i in order] if vals is not None else None)
    layouts,values=contenders(layouts,seed+103)
    if feedback:
        _,preliminary=race(layouts,pool,item_db,character_db,seed=seed+3000017,
                           deadline=start+(horizon if horizon else seconds*9.5/30),stages=(3,),batch_fn=batch_fn,battle_fn=battle_fn)
        ranked=sorted(preliminary['results'],key=lambda r: r['win_rate'] if r['win_rate'] is not None else -1,reverse=True)
        parents=[r['layout'] for r in ranked[:2] if r['fights']>0]
        if parents and (horizon or time.monotonic()<start+seconds*11.5/30):
            revised,second=improve(state,item_db,runtime,seed=seed+200003,count=count,
                seconds=(horizon if horizon else start+seconds*11.5/30-time.monotonic()),
                max_operations=second_ops,policy=policy,initial_layouts=parents)
            from .provenance import layout_key
            merged=list({layout_key(x):x for x in layouts+revised}.values())
            layouts,values=contenders(merged,seed+107)
            # A combat-selected parent always survives static/model filtering.
            if not any(layout_key(x)==layout_key(parents[0]) for x in layouts):
                layouts[-1]=parents[0]
                if values is not None:values[-1]=None
            search['operations']+=second['operations'];search['legal_candidates']+=second['legal_candidates']
            for k,v in second['operations_by_type'].items():search['operations_by_type'][k]=search['operations_by_type'].get(k,0)+v
            search['traces']+=second['traces']
        search['feedback_selection']=preliminary
    selection=None;evaluation=None;winner=layouts[0]
    if opponents is not None:
        stages=tuple(sorted({min(fights,n) for n in (6,16,64)}))
        winner,selection=race(layouts[:combat_candidates],pool,item_db,character_db,
                              seed=seed,deadline=start+(horizon if horizon else seconds*25.5/30),
                              stages=stages,batch_fn=batch_fn,battle_fn=battle_fn)
        if independent_confirmation:
            evaluation=confirm(winner,pool,item_db,character_db,seed=seed+1000003,
                                fights=fights,deadline=start+(horizon if horizon else seconds),batch_fn=batch_fn,battle_fn=battle_fn)
    if not record_traces:search.pop('traces',None)
    search.update({'cold_start':True,'seed':seed,'time_budget_seconds':seconds,
                   'setup_seconds':setup,'elapsed_seconds':time.monotonic()-start,
                   'contender_families':[x.get('proposal_family') for x in layouts],
                   'contender_storage_counts':[len(x.get('storage',[])) for x in layouts],
                   'selection':selection,'value_logits':values,'ops_budget':ops_budget,
                   'stop_reason':search['stop_reason'] if ops_budget else
                                ('time_budget' if time.monotonic()>=start+seconds else search['stop_reason'])})
    def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
    return {'status':'ok','game_version':'1.1.9','board':[7,9],
            'layout':winner['items'],'storage':winner.get('storage',[]),
            'evaluation':evaluation,'search':search,
            'fingerprints':{**fingerprints(),'split':reported_split,
                            'policy_split':policy_split,'value_split':value_split,
                            'policy':file_hash(policy_checkpoint),'value':file_hash(value_checkpoint)},
            'notice':None if evaluation and evaluation['fights'] else '没有完成独立战斗确认；不提供实测胜率'}


def validate_instance_effects(entry, item_db, i):
    name = entry['id']
    if entry.get('pd') and not entry.get('effects'):
        raise ValueError(f'items[{i}]: pd 必须先解码为明确的 effects，不能忽略实例属性')
    ring_count = int(item_db[name].get('named_params', {}).get('effects', 0)) if 'Ring' in name else 0
    effects = entry.get('effects') or []
    if len(effects) != ring_count:
        raise ValueError(f'items[{i}]: 需要 {ring_count} 个明确的戒指实例效果')
    for effect in effects:
        if set(effect) != {'stackType', 'triggerType'} or effect['stackType'] not in range(101, 111) or effect['triggerType'] not in range(4):
            raise ValueError(f'items[{i}]: 无效的戒指实例效果')


def validate_request(payload, item_db, runtime):
    from .search import _flat_input
    if payload.get('version', 1) not in (1, 2):
        raise ValueError('请求版本只支持 1/2')
    if payload.get('game_version', '1.1.9') != '1.1.9':
        raise ValueError('当前模拟内核仅支持 1.1.9')
    if payload.get('board', [7, 9]) != [7, 9]:
        raise ValueError('棋盘必须为 7 行 9 列')
    if payload.get('storage'):
        raise ValueError('请将全部可用物品（包括储物箱物品）列入输入 items；storage 由求解器输出')
    entries = _flat_input(payload)
    if not entries:
        raise ValueError('输入 items 不能为空')
    for i, entry in enumerate(entries):
        extra = set(payload['items'][i]) - {'id', 'at', 'r', 'rotation', 'row', 'col',
                                          'gems', 'effects', 'crafted', 'pd', 'in'}
        if extra:
            raise ValueError(f'items[{i}]: 不支持的实例属性 {sorted(extra)}')
        name = entry['id']
        if name not in item_db or name not in runtime['items']:
            raise ValueError(f'items[{i}]: 未知或内核不支持的物品 {name}')
        if entry.get('in') is not None:
            raise ValueError('当前战斗适配器尚不支持特殊容器内部物品；拒绝忽略或改变 in 绑定')
        if entry['r'] not in (0, 90, 180, 270):
            raise ValueError(f'items[{i}]: 朝向必须为 0/90/180/270')
        gems = entry.get('gems') or []
        if len(gems) > runtime['items'][name]['sockets']:
            raise ValueError(f'items[{i}]: 宝石槽数量超过当前内核容量')
        for g in gems:
            if g is None:
                continue
            gem = g.get('id') if isinstance(g, dict) else g
            if isinstance(g, dict) and set(g) != {'id'}:
                raise ValueError(f'items[{i}]: 宝石实例只支持 id 属性')
            if gem not in item_db or gem not in runtime['items']:
                raise ValueError(f'items[{i}]: 未知宝石 {gem}')
            if 'gem' not in item_db[gem].get('types', []) and item_db[gem].get('category') != 'gem':
                raise ValueError(f'items[{i}]: 插槽中不是宝石: {gem}')
        validate_instance_effects(entry, item_db, i)
    return entries


def solve_layout(payload, item_db, character_db, *, policy=None, value_checkpoint=None,
                 opponents=None, count=8, combat_candidates=4, fights=24, seed=1):
    from simulator.gd_core_engine import runtime_data
    from .search import score_candidates
    from .combat_training import cold_start_candidates_for, layout_key
    if count < 1 or fights < 1 or combat_candidates < 1:
        raise ValueError('候选数、复核数和对局数必须为正整数')
    if payload.get('character') not in character_db:
        raise ValueError(f"未知职业: {payload.get('character')}")
    if int(payload.get('round', 0)) < 1:
        raise ValueError('round 必须是正整数')
    runtime = runtime_data()
    entries = validate_request(payload, item_db, runtime)
    index = {name: i + 1 for i, name in enumerate(sorted(item_db))}
    state = copy.deepcopy(payload)
    state.setdefault('storage', [])
    # Coordinates supplied by callers never seed model inference. The human
    # reference belongs exclusively to the separate evaluation pipeline.
    state.pop('human_reference', None)
    state['items'] = [{k:v for k,v in e.items() if k not in
                       ('at','r','rotation','row','col','_input_index')} for e in entries]
    layouts = cold_start_candidates_for(state, item_db, runtime, index, count, seed, policy)
    unique = {}
    for layout in layouts:
        # Bags are required inventory in this solver; report failed packing.
        if any(is_bag(item_db, e['id']) for e in layout.get('storage', [])):
            continue
        check = validate_layout(layout['items'], item_db)
        if not check.valid:
            raise AssertionError('候选未通过独立校验: ' + '; '.join(check.errors))
        unique.setdefault(layout_key(layout), layout)
    layouts = list(unique.values())
    if not layouts:
        raise ValueError('搜索预算内没有找到能放下全部背包的合法布局；请检查包占格总数或增加候选数')
    values = None
    if value_checkpoint:
        import torch
        from .value import load_value, collate, value_features
        from .relations import features
        torch.set_num_threads(4)
        model, meta = load_value(value_checkpoint, 'cpu')
        if meta['item_to_idx'] != index:
            raise ValueError('价值检查点物品索引与当前数据不匹配')
        with torch.no_grad():
            values = model(*collate([value_features(c, item_db, runtime, index, model) for c in layouts], 'cpu')).tolist()
        order = sorted(range(len(layouts)), key=lambda i: values[i], reverse=True)
        layouts = [layouts[i] for i in order]
        values = [values[i] for i in order]
    selection = None
    evaluation = None
    winner = layouts[0]
    if opponents is not None:
        if payload.get('run'):
            opponents = [o for o in opponents if o.get('run') != payload['run']]
        shortlisted = layouts[:combat_candidates]
        selected = score_candidates(shortlisted, payload, opponents, item_db, character_db,
                                    fights=fights, seed=seed)
        winner = selected['layout']
        selection = {k: v for k, v in selected.items() if k != 'layout'}
        # Report a fresh confirmation, not the winner's optimistically selected score.
        confirmed = score_candidates([winner], payload, opponents, item_db, character_db,
                                     fights=fights, seed=seed + 1000003)
        evaluation = {k: v for k, v in confirmed.items() if k != 'layout'}
        evaluation['scope'] = '同回合 rating>=300 采集池的模拟估计；独立于候选选择的随机种子'
    output = {'status': 'ok', 'game_version': '1.1.9', 'board': [7, 9],
              'layout': winner['items'], 'storage': winner.get('storage', []),
              'evaluation': evaluation,
              'search': {'legal_candidates': len(layouts), 'value_checkpoint': value_checkpoint,
                         'cold_start': True,
                         'value_logits': values, 'selection': selection,
                         'selected_proposal': winner.get('method')}}
    if opponents is None:
        output['notice'] = '未提供对手池，尚未进行战斗复核；价值模型输出不作为实测胜率'
    else:
        output['opponent_pool'] = {'rating_min': 300, 'snapshots': len(opponents)}
    return output
