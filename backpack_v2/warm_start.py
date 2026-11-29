"""Inventory-safe incremental placement and short-budget native racing.

Current inventory and context are authoritative. The prior board contributes
only surviving instance positions and still-owned socket assignments.
"""
from collections import Counter
from copy import deepcopy
import math
import random
import time

import numpy as np

from backpack_ai.budget import schedule
from backpack_ai.provenance import digest
from backpack_v2.board_ops import (assemble_for_sim,extract_inventory_parts,get_placement_table,
    is_valid_layout_fast,item_occ_mask,pack_bags_contiguous,pack_remaining_items,
    strip_for_entry,topology_key)
from backpack_v2.gems import gem_id,gem_inventory,check_gem_inventory,socket_catalog
from backpack_v2.resource_profiles import socket_profile
from backpack_v2.semantics import get_catalog

SPEED_BUDGETS={'quick':1.2,'round':5.0,'full':28.0}


def prepare_incremental():
    """One-time service setup; no per-board search, combat or learned updates."""
    from backpack_v2.resource_repair import profiles
    get_catalog();get_placement_table();profiles()


def _bare(entry):
    return {k:v for k,v in strip_for_entry(entry,keep_placement=False).items() if k!='gems'}


def reconcile_inventory(state,previous):
    """Match duplicates deterministically; stable instance_id takes precedence."""
    cat=get_catalog();gem_ids,counts=socket_catalog();_,available=gem_inventory(state)
    available=Counter(available);old=[];used=set();matched=0;new=0
    if previous is not None:
        if not is_valid_layout_fast(previous.get('items',[]),previous.get('storage',[]),cat):
            raise ValueError('previous board must have a legal layout')
        if state.get('run') and previous.get('run') and state['run']!=previous['run']:
            raise ValueError('previous board belongs to another run')
        old=[e for e in previous.get('items',[])+previous.get('storage',[]) if e['id'] not in gem_ids]
    entries=[];ordered=[]
    for source in state.get('items',[])+state.get('storage',[]):
        if source['id'] in gem_ids:continue
        e=strip_for_entry(source,keep_placement=False);e['gems']=[]
        candidates=[i for i,p in enumerate(old) if i not in used and p['id']==e['id']]
        if e.get('instance_id') is not None:
            candidates=[i for i in candidates if old[i].get('instance_id')==e['instance_id']]
        else:
            candidates=[i for i in candidates if old[i].get('instance_id') is None]
        candidates.sort(key=lambda i:(digest(_bare(old[i]))!=digest(_bare(e)),i))
        prior=old[candidates[0]] if candidates else None
        if prior is not None:
            used.add(candidates[0]);matched+=1
            if 'at' in prior:e.update(at=list(prior['at']),r=prior.get('r',0))
        else:new+=1
        ordered.append((candidates[0] if prior is not None else len(old)+len(ordered),e,prior))
    ordered.sort(key=lambda row:row[0])
    for _,e,prior in ordered:
        if prior is not None:
            slots=[]
            for gem in prior.get('gems',[])[:counts.get(e['id'],0)]:
                g=gem_id(gem)
                if g and available[g]>0:slots.append(g);available[g]-=1
                else:slots.append(None)
            e['gems']=slots
        entries.append(e)
    # Standalone gems are real active items too; preserve their geometry before
    # offering socket-fill alternatives. Never recreate an unowned gem.
    loose=[]
    for prior in (previous or {}).get('items',[]):
        g=prior['id']
        if g in gem_ids and available[g]>0 and 'at' in prior:
            loose.append(dict(id=g,gems=[],at=list(prior['at']),r=prior.get('r',0)))
            available[g]-=1
    loose += [dict(id=g,gems=[]) for g,n in sorted(available.items()) for _ in range(n)]
    return entries,loose,dict(matched=matched,new=new,removed=len(old)-len(used),
        matching='stable instance_id when supplied; otherwise same item and metadata, deterministic multiset matching')


def _mask(entries):
    cat=get_catalog();result=0
    for e in entries:result|=item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0))
    return result


def _retile_bags(bags,rng,deadline):
    """Prefer existing bag positions; optional surplus bags may stay in storage."""
    from ortools.sat.python import cp_model
    cat=get_catalog();tbl=get_placement_table();model=cp_model.CpModel();cells={};choices=[];obj=[]
    for e in bags:
        sp=cat.spec_of(e['id']);terms=[]
        for p in tbl.get(sp.idx):
            v=model.new_bool_var('');terms.append((v,p));mask=p.occ_mask
            while mask:
                bit=mask&-mask;cells.setdefault(bit,[]).append(v);mask^=bit
            exact=('at' in e and e['at']==[p.r,p.c] and e.get('r',0)==p.rot_deg)
            obj.append((p.n_cells*100000+int(exact)*1000-int(abs(p.center_r-3)+abs(p.center_c-4)))*v)
            if exact:model.add_hint(v,1)
        model.add(sum(v for v,p in terms)==1) if sp.mandatory_static else model.add(sum(v for v,p in terms)<=1)
        choices.append((e,terms))
    for terms in cells.values():model.add(sum(terms)<=1)
    model.maximize(sum(obj));solver=cp_model.CpSolver();solver.parameters.num_search_workers=1
    solver.parameters.max_time_in_seconds=min(.12,max(.005,deadline-time.monotonic()-.03))
    solver.parameters.random_seed=rng.randrange(1<<29)
    if time.monotonic()>=deadline-.02:return None
    status=solver.solve(model)
    if status not in (cp_model.FEASIBLE,cp_model.OPTIMAL):return None
    placed=[];stored=[]
    for e,terms in choices:
        p=next((p for v,p in terms if solver.value(v)),None)
        if p is None:stored.append(strip_for_entry(e,keep_placement=False))
        else:placed.append({**e,'at':[p.r,p.c],'r':p.rot_deg})
    return placed,stored


def dense_bag_cover(bags,rng,deadline):
    """Bounded exact cover for nearly full boards; identical shapes share counts."""
    cat=get_catalog();tbl=get_placement_table();total=sum(len(cat.spec_of(e['id']).occ_cells[0]) for e in bags)
    if not 56<=total<=63:return None
    keys=sorted({e['id'] for e in bags});index={k:i for i,k in enumerate(keys)}
    remaining=[sum(e['id']==k for e in bags) for k in keys];cover=[[] for _ in range(63)]
    hints={(e['id'],item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0))) for e in bags if 'at' in e}
    for k in keys:
        seen=set()
        for p in tbl.get(cat.spec_of(k).idx):
            if p.occ_mask in seen:continue
            seen.add(p.occ_mask);mask=p.occ_mask
            priority=(int((k,p.occ_mask) in hints),p.n_cells,rng.random())
            while mask:
                bit=mask&-mask;cover[bit.bit_length()-1].append((index[k],p,priority));mask^=bit
    for choices in cover:choices.sort(key=lambda c:c[2],reverse=True)
    full=(1<<63)-1;dead=set();path=[];nodes=0
    def visit(occupied,holes):
        nonlocal nodes
        nodes+=1
        if nodes%64==0 and time.monotonic()>=deadline:return False
        if occupied==full:return not any(remaining)
        key=(occupied,tuple(remaining),holes)
        if key in dead:return False
        free=full^occupied;bit=free&-free;cell=bit.bit_length()-1
        for kind,p,_ in cover[cell]:
            if not remaining[kind] or p.occ_mask&occupied:continue
            remaining[kind]-=1;path.append((kind,p))
            if visit(occupied|p.occ_mask,holes):return True
            path.pop();remaining[kind]+=1
            if time.monotonic()>=deadline:return False
        if holes and visit(occupied|bit,holes-1):return True
        if len(dead)<50000:dead.add(key)
        return False
    if time.monotonic()>=deadline or not visit(0,63-total):return None
    placed=[None]*len(bags);free_indices=set(range(len(bags)));left=[]
    # Give exact old footprints back to their original metadata/instance IDs.
    for kind,p in path:
        matching=[i for i in sorted(free_indices) if bags[i]['id']==keys[kind] and 'at' in bags[i]
                  and item_occ_mask(cat.spec_of(keys[kind]),*bags[i]['at'],bags[i].get('r',0))==p.occ_mask]
        if not matching:left.append((kind,p));continue
        i=matching[0];free_indices.remove(i);placed[i]=dict(bags[i])
    for kind,p in left:
        i=next(i for i in sorted(free_indices) if bags[i]['id']==keys[kind]);free_indices.remove(i)
        placed[i]={**bags[i],'at':[p.r,p.c],'r':p.rot_deg}
    return placed,[]


def _bags(entries,rng,deadline):
    cat=get_catalog();tbl=get_placement_table();bags=[e for e in entries if cat.spec_of(e['id']).is_bag]
    kept=[];pending=[];occupied=0
    for e in bags:
        mask=item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0)) if 'at' in e else -1
        if mask>=0 and not mask&occupied:kept.append(e);occupied|=mask
        else:pending.append(e)
    pending.sort(key=lambda e:(not cat.spec_of(e['id']).mandatory_static,-len(cat.spec_of(e['id']).occ_cells[0])))
    missing=[]
    for e in pending:
        options=[p for p in tbl.get(cat.spec_of(e['id']).idx) if not p.occ_mask&occupied]
        if options:
            p=max(options,key=lambda p:((p.occ_mask<<1|p.occ_mask>>1|p.occ_mask<<9|p.occ_mask>>9)&occupied).bit_count()
                  -.05*((p.center_r-3)**2+(p.center_c-4)**2)+rng.random()*.1)
            kept.append({**e,'at':[p.r,p.c],'r':p.rot_deg});occupied|=p.occ_mask
        else:missing.append(e)
    if missing and time.monotonic()<deadline-.15:
        retiled=_retile_bags(bags,rng,deadline)
        if retiled is not None:return retiled
    if missing:
        cover=dense_bag_cover(bags,rng,min(deadline-.10,time.monotonic()+.25))
        if cover is not None:return cover
        # A large bag change may need a full rebuild. This is a generic geometry
        # fallback, not a copied target layout or a special bag/build rule.
        for _ in range(3):
            if time.monotonic()>=deadline-.18:break
            rebuilt=pack_bags_contiguous(bags,random.Random(rng.randrange(1<<30)),allow_cpsat=True)
            if rebuilt is not None:return rebuilt[0],[]
    if any(cat.spec_of(e['id']).mandatory_static for e in missing):
        raise ValueError('cannot place mandatory bag within this budget')
    return kept,[strip_for_entry(e,keep_placement=False) for e in missing]


def _pack(board,bags,kept,pending,stored_bags,rng,*,mechanisms=False):
    cat=get_catalog()
    placed,stored,_=pack_remaining_items(bags,_mask(bags),kept,_mask(kept),pending,rng,noise=.15,
        build_card_chain=mechanisms,build_charge_cluster=mechanisms,build_potion_chain=False)
    result={**board,'items':bags+placed,'storage':stored_bags+stored,'gem_pool':[]}
    if not is_valid_layout_fast(result['items'],result['storage'],cat):return None
    return result


def inherited_seeds(state,previous,rng,deadline):
    cat=get_catalog();gem_ids,_=socket_catalog();entries,loose,stats=reconcile_inventory(state,previous)
    bags,stored_bags=_bags(entries,rng,deadline);coverage=_mask(bags);kept=[];pending=[];occupied=0
    for e in entries+loose:
        sp=cat.spec_of(e['id'])
        if sp.is_bag:continue
        mask=item_occ_mask(sp,*e['at'],e.get('r',0)) if 'at' in e else -1
        if mask>=0 and mask&coverage==mask and not mask&occupied:
            kept.append(e);occupied|=mask
        else:pending.append(strip_for_entry(e,keep_placement=False))
    old_order={(e['id'],tuple(e['at']),e.get('r',0)):i
               for i,e in enumerate((previous or {}).get('items',[])) if 'at' in e}
    kept.sort(key=lambda e:old_order.get((e['id'],tuple(e['at']),e.get('r',0)),len(old_order)))
    stats.update(kept_positions=sum(e['id'] not in gem_ids for e in kept),
        kept_loose_gem_positions=sum(e['id'] in gem_ids for e in kept),kept_bag_positions=sum('at' in e and any(
        b['id']==e['id'] and b['at']==e['at'] and b.get('r',0)==e.get('r',0) for b in bags)
        for e in entries if cat.spec_of(e['id']).is_bag),previous_placed=sum(
        not cat.spec_of(e['id']).is_bag and e['id'] not in gem_ids for e in (previous or {}).get('items',[])))
    # Keep a minimally disturbed incumbent, including any required new equipment.
    mandatory=[e for e in pending if cat.spec_of(e['id']).mandatory_static]
    optional=[e for e in pending if not cat.spec_of(e['id']).mandatory_static]
    base=_pack(state,bags,kept,mandatory,stored_bags+optional,rng)
    if base is None:raise ValueError('cannot preserve a legal incremental incumbent')
    inserted=_pack(state,bags,kept,pending,stored_bags,rng,mechanisms=previous is None)
    for b in (base,inserted):
        if b is not None:check_gem_inventory(b,state)
    return base,inserted,stats


def fill_empty_sockets(board):
    """Generic slot effects only; retain equipped gems, no item-name rules."""
    from backpack_v2.resource_repair import profiles
    table=profiles();cat=get_catalog();gem_ids,counts=socket_catalog();result=deepcopy(board)
    entries=result['items']+result.get('storage',[]);active=len(result['items']);removed=set()
    options=[]
    for k,e in enumerate(entries):
        if e['id'] not in gem_ids:continue
        for i,host in enumerate(entries[:active]):
            if counts.get(host['id'],0)<=sum(bool(gem_id(g)) for g in host.get('gems',[])):continue
            sp=cat.spec_of(host['id']);value=0.
            for row in socket_profile(table,e['id'],host['id'])['effects']:
                effect=row['effect'];amount=row['effective_base_coefficient'] or 0
                if amount<=0:continue
                if effect['operation']=='Modify' and effect['resource'] in ('speed','damage_bonus','damage_factor'):
                    value+=math.log1p(amount*(10 if effect['resource']=='speed' else 1))*max(0,sp.dps)
                elif effect['operation']=='Produce':
                    value+=math.log1p(amount)*(1+min(3,sp.expected_act_rate))*max(.5,sp.recipient_weight)
            if value>0:options.append((value,k,i))
    for value,k,i in sorted(options,reverse=True):
        if k in removed:continue
        host=entries[i];slots=[gem_id(g) for g in host.get('gems',[])]
        slots += [None]*max(0,counts[host['id']]-len(slots))
        if None not in slots:continue
        slots[slots.index(None)]=entries[k]['id'];host['gems']=slots;removed.add(k)
    result['items']=[e for i,e in enumerate(entries[:active]) if i not in removed]
    result['storage']=[e for i,e in enumerate(entries[active:],active) if i not in removed]
    check_gem_inventory(result,board)
    return result


def local_insert(board,rng,deadline):
    """Repack a small neighborhood, including a possible newly bought large item."""
    cat=get_catalog();bags=[e for e in board['items'] if cat.spec_of(e['id']).is_bag]
    body=[e for e in board['items'] if not cat.spec_of(e['id']).is_bag]
    stored_bags=[e for e in board.get('storage',[]) if cat.spec_of(e['id']).is_bag]
    storage=[e for e in board.get('storage',[]) if not cat.spec_of(e['id']).is_bag]
    mutable=[i for i,e in enumerate(body) if not cat.spec_of(e['id']).mandatory_static]
    if not mutable and not storage:return None
    remove=set(rng.sample(mutable,min(len(mutable),rng.choice((1,2,3)))))
    if storage and time.monotonic()<deadline-.03:
        target=max(storage,key=lambda e:cat.spec_of(e['id']).recipient_weight+cat.spec_of(e['id']).dps*.1)
        masks=[item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0)) for e in body]
        valid=[];coverage=_mask(bags)
        for p in get_placement_table().get(cat.spec_of(target['id']).idx):
            if p.occ_mask&coverage!=p.occ_mask:continue
            blockers={i for i,m in enumerate(masks) if m&p.occ_mask}
            if len(blockers)<=3 and blockers.issubset(mutable):valid.append(blockers)
        if valid:remove=rng.choice(valid)
    kept=[e for i,e in enumerate(body) if i not in remove]
    pending=[strip_for_entry(e,keep_placement=False) for i,e in enumerate(body) if i in remove]+storage
    return _pack(board,bags,kept,pending,stored_bags,rng)


def solve_incremental(state,opponents,*,previous,ctx,seed,deadline,budget_s,speed,live_deferred,
                      simulator=None,candidate_audit=None,return_trace=False,active_fusions=None):
    from backpack_v2.lns import (_TrackedCand,_advance_evaluations,score_boards_batch,
        hub_repack_lns,star_reclaim_lns,dual_layer_bag_lns)
    from backpack_v2.board_ops import build_layout_full_greedy
    from native_sim.sim import get_simulator
    cat=get_catalog();sim=simulator or get_simulator();rng=random.Random(seed);start=time.monotonic()
    if candidate_audit is not None:candidate_audit.start(start,max(0,deadline-start))
    base,inserted,stats=inherited_seeds(state,previous,rng,deadline)
    from backpack_v2.fusion_constraints import arrange,satisfied
    fusion_groups=active_fusions or []
    fusion_board=None;fusion_info=dict(requested=0,satisfied=True,status='not_requested')
    if fusion_groups:
        fusion_board,fusion_info=arrange(inserted or base,state,fusion_groups,seed=seed,
            seconds=max(.001,min(.25 if speed=='quick' else .6,deadline-time.monotonic()-.10)))
    tracked=[];seen=set();fights=0;iterations=0;latency=[]
    quick=speed=='quick';s1,s2,s3=(2,4,8) if quick else ((4,10,24) if speed=='round' else (8,20,44))
    raw=schedule(list(opponents),s3,seed);cache={};plan=[]
    for opp,fseed in raw:
        if id(opp) not in cache:cache[id(opp)]=sim.pack_side(assemble_for_sim(opp,cat))
        plan.append((cache[id(opp)],fseed))
    rating=state.get('rating')
    options=dict(rnd=int(state.get('round') or 1),below_master=rating is not None and float(rating)<400,
        n_threads=ctx.n_threads,sim=sim,cat=cat,live_deferred=live_deferred,
        deadline=deadline,latency=latency,candidate_audit=candidate_audit,
        safety_s=.035 if quick else .10)
    def add(boards,phase,iteration=0,protected=False):
        rows=[]
        for b,origin in boards:
            if b is None:continue
            if fusion_groups and phase!='initial' and not satisfied(b,fusion_groups):continue
            check_gem_inventory(b,state)
            if not is_valid_layout_fast(b['items'],b.get('storage',[]),cat):continue
            if candidate_audit is not None:candidate_audit.observe(b,origin,phase,iteration)
            k=topology_key(b,cat)
            if fusion_groups:
                from backpack_v2.fusion_protocol import uid
                k=(k,tuple(sorted((uid(e) or '',tuple(e.get('at',[])),e.get('r',0)) for e in b['items'])))
            if k in seen:
                if candidate_audit is not None:candidate_audit.mark(b,'deduplicated')
                continue
            seen.add(k);b['_origin']=origin;rows.append((b,origin,k))
        if not rows:return []
        scores,_=score_boards_batch(state,[b for b,_,_ in rows],cat,ctx.surrogate,ctx.surr_device)
        chosen=list(range(len(rows))) if protected else np.argsort(-scores).tolist()[:(2 if quick else 4)]
        if candidate_audit is not None:candidate_audit.screen([b for b,_,_ in rows],scores,scores,chosen)
        cands=[_TrackedCand(board=rows[i][0],origin=rows[i][1],tkey=rows[i][2],surr_score=float(scores[i])) for i in chosen]
        tracked.extend(cands);return cands
    def advance(candidates,count):
        nonlocal fights
        fights+=_advance_evaluations(candidates,count,plan,**options)
    seeds=[(base,'warm_base' if previous is not None else 'cold_base'),(inserted,'warm_insert' if previous is not None else 'cold_insert')]
    if inserted is not None and time.monotonic()<deadline-.18:seeds.append((fill_empty_sockets(inserted),'empty_socket_fill'))
    if fusion_board is not None:seeds.append((fusion_board,'active_fusion_joint'))
    initial=add(seeds,'initial',protected=True);incumbent=initial[0]
    advance(initial,s1)
    # A cold alternative has its own race place, rather than a surrogate veto.
    cold_attempts=0
    if previous is not None and time.monotonic()<deadline-(.40 if quick else .60):
        cold_attempts+=1;cold=build_layout_full_greedy(state,rng,noise=.3)
        if cold is not None:
            cold=fill_empty_sockets(cold)
            advance(add([(cold,'cold_restart')],'initial',protected=True),s1)
    def rank(c,count):return (sum(c.outcomes[:count]),sum(c.margins[:count]),c.surr_score)
    reserve=.12 if quick else min(.8,budget_s*.16)
    while time.monotonic()<deadline-reserve-.10 and iterations<(4 if quick else 100):
        iterations+=1
        eligible=[c for c in tracked if c.eval_count>=s1]
        parent=max(eligible,key=lambda c:rank(c,s1)) if eligible else incumbent
        proposals=[]
        for j in range(2 if quick else 5):
            if time.monotonic()>=deadline-reserve-.08:break
            trial=local_insert(parent.board,rng,deadline)
            if trial is not None:proposals.append((trial,'local_insert'))
        if not quick and time.monotonic()<deadline-reserve-.25:
            op=(hub_repack_lns,star_reclaim_lns,dual_layer_bag_lns)[iterations%3]
            trial=op(parent.board,rng,cat,noise=.2)
            if trial is not None:proposals.append((trial,'local_structure'))
        if time.monotonic()<deadline-reserve-.08:
            proposals.append((fill_empty_sockets(parent.board),'empty_socket_fill'))
        fresh=add(proposals,'lns',iterations)
        if fresh:advance(fresh,s1)
        if not quick and iterations%3==0 and cold_attempts<3 and time.monotonic()<deadline-reserve-.6:
            cold_attempts+=1;cold=build_layout_full_greedy(state,rng,noise=.5)
            if cold is not None:advance(add([(fill_empty_sockets(cold),'cold_restart')],'lns',iterations,protected=True),s1)
        if iterations%2==0:
            contenders=sorted((c for c in tracked if c.eval_count>=s1),key=lambda c:rank(c,s1),reverse=True)[:3]
            advance(list({id(c):c for c in contenders+[incumbent]}.values()),s2)
        if not fresh and quick:break
    eligible=[c for c in tracked if c.eval_count>=s1]
    contenders=sorted(eligible,key=lambda c:rank(c,s1),reverse=True)[:3]
    advance(list({id(c):c for c in contenders+[incumbent]}.values()),s3)
    valid=[c for c in tracked if not fusion_groups or satisfied(c.board,fusion_groups)]
    best=max(valid,key=lambda c:(c.eval_count>=s1,rank(c,min(c.eval_count,s1)))) if fusion_groups and valid else incumbent
    for c in tracked:
        if fusion_groups:
            if c not in valid:continue
            shared=min(c.eval_count,best.eval_count)
            if shared>=s1 and rank(c,shared)>rank(best,shared):best=c
            continue
        common=min(c.eval_count,incumbent.eval_count)
        if common<s1:continue
        if (sum(c.outcomes[:common]),sum(c.margins[:common]))<=(sum(incumbent.outcomes[:common]),sum(incumbent.margins[:common])):continue
        shared=min(c.eval_count,best.eval_count)
        if best is incumbent or rank(c,shared)>rank(best,shared):best=c
    if candidate_audit is not None:candidate_audit.finish(best)
    def clean(b):
        out={**b,'items':[strip_for_entry(e) for e in b['items']],
             'storage':[strip_for_entry(e,keep_placement=False) for e in b.get('storage',[])]}
        out.pop('_origin',None);out.pop('_resource_repaired',None);return out
    result=dict(board=clean(best.board),origin=best.origin,win_rate=best.win_rate if best.eval_count else None,
        mean_margin=best.mean_margin if best.eval_count else None,eval_count=best.eval_count,
        surr_score=best.surr_score,lns_rounds=iterations,unique_seen=len(seen),total_sims=fights,
        elapsed_s=time.monotonic()-start,speed=speed,budget_s=budget_s,
        estimate_kind='native_race' if best.eval_count else 'surrogate_only',
        warm_start=dict(enabled=previous is not None,**stats,cold_attempts=cold_attempts,
            inherited_seed_raced=incumbent.eval_count>=s1,incumbent_eval_count=incumbent.eval_count,
            stages=[s1,s2,s3],unassessed=best.eval_count==0))
    result['fusion_constraints']=dict(fusion_info,satisfied=satisfied(result['board'],fusion_groups),protected_seed_generated=fusion_board is not None)
    if return_trace:result['trace']=[dict(board=clean(c.board),origin=c.origin,eval_count=c.eval_count,
        win_rate=c.win_rate if c.eval_count else None,surr_score=c.surr_score) for c in tracked]
    check_gem_inventory(result['board'],state)
    return result
