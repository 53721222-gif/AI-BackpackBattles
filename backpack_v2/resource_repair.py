"""Bounded, opt-in resource-gap repairs. No build names, templates or model changes.

Geometry is a proposal surrogate only. Full candidates must compete in the native
race; neither conditional resource thresholds nor CP objectives select the winner.
"""
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
import math
import random
import time

from ortools.sat.python import cp_model

from backpack_ai.provenance import digest
from backpack_v2.board_ops import (assemble_for_sim, get_placement_table,
                                  is_valid_layout_fast, item_occ_mask, strip_for_entry)
from backpack_v2.combat_diagnostics import load_profiles
from backpack_v2.gems import check_gem_inventory, gem_id, socket_catalog, battle_key
from backpack_v2.resource_profiles import resource_offers, socket_profile
from backpack_v2.semantics import get_catalog


@lru_cache(maxsize=1)
def profiles():
    return load_profiles()


def bits(mask):
    while mask:
        bit=mask & -mask
        yield bit
        mask ^= bit


def prepare_groups(board, table):
    groups=[]
    for i,e in enumerate(board['items']):
        p=table['items'][e['id']]
        context='loose' if p['is_gem'] else 'equipped'
        groups.extend(dict(g,item_index=i) for g in p['consume_groups'] if g['context']==context)
    return groups


def gaps(board, log, table):
    """Conditional shortages and real starvation are separate kinds of evidence."""
    requests=[]
    observed=max(.001,log['observed_s'])
    for group in log['cost_groups']:
        i=group['item_index'];costs=group['requirements']
        # Ordinary stamina usage is handled by actual failure events below.
        needed={r:s/observed for r,s in group['shortage_seconds'].items()
                if r!='health' and costs.get(r,0)>0 and s/observed>=.15}
        if not needed:continue
        item=log['items'][i]
        spends=sum(item['spend_events'].get(r,0) for r in costs if r!='health')
        weight=(2 if spends==0 else .5)*sum(needed.values())*math.sqrt(len(costs))
        requests.append(dict(kind='conditional_cost',index=i,resources=needed,
                             target=group['target'],priority=weight,group_id=group['id'],
                             evidence='sampled base-cost shortage; not a proven failed branch'))
    for i,item in enumerate(log['items']):
        if item['stamina_failure_seconds']/observed>=.08:
            requests.append(dict(kind='stamina',index=i,resources={'stamina':1.},target='self',
                                 priority=1+item['stamina_failure_seconds']/observed,
                                 evidence='actual OutOfStamina ticks'))
    cat=get_catalog();compiled=cat.compile_board(board)
    for i,e in enumerate(board['items']):
        sp=cat.spec_of(e['id']);item=log['items'][i]
        disconnected=(sp.is_card and not compiled.node_struct[i,0])
        unpowered=((sp.is_charge_relay or sp.reacts_to_charge) and not compiled.node_struct[i,2])
        if (disconnected or unpowered) and item['activations']+item['mini_activations']==0:
            requests.append(dict(kind='card' if disconnected else 'charge',index=i,
                                 resources={},target='self',priority=2.,evidence='unconnected graph and zero measured activations'))
        if any(sp.affects_empty):
            entry=e;ri=entry.get('r',0)//90
            cells=[(entry['at'][0]+dr,entry['at'][1]+dc) for c in range(4) if sp.affects_empty[c]
                   for dr,dc in sp.aff_cells[ri][c]]
            blocked=sum(0<=r<7 and 0<=c<9 and compiled.item_occ[r,c]>=0 for r,c in cells)
            if blocked:
                requests.append(dict(kind='empty_stars',index=i,resources={},target='self',priority=1+blocked/max(1,len(cells)),evidence='blocked empty-benefit star cells'))
    return sorted(requests,key=lambda x:-x['priority'])


def offer_strength(offer, table, target):
    effects=[offer['effect']] if offer['kind']=='item' else [e['effect'] for e in offer['effects']]
    values=[e['amount']['base_coefficient'] or 0 for e in effects if e['target']==target]
    if not values:return 0.
    power=offer.get('gem_power',1.)
    # A conditional coefficient is just a proposal priority, never forecast output.
    return max(values)*power


def move_gem(board, gem, host_index):
    """Transfer one owned instance, preserving all other socket contents/metadata."""
    result=deepcopy(board);entries=result['items']+result.get('storage',[])
    host=entries[host_index];_,counts=socket_catalog()
    values=[gem_id(g) for g in host.get('gems',[])];values += [None]*(counts.get(host['id'],0)-len(values))
    if gem in values:return result,None
    donor=None
    for i,e in enumerate(entries):
        if i==host_index:continue
        for j,g in enumerate(e.get('gems',[])):
            if gem_id(g)==gem:donor=('socket',i,j);break
        if donor:break
        if e['id']==gem:donor=('loose',i,None);break
    if donor is None and gem in result.get('gem_pool',[]):donor=('pool',None,None)
    if donor is None:return None
    slot=next((i for i,g in enumerate(values) if g is None),len(values)-1)
    if slot<0:return None
    displaced=values[slot];values[slot]=gem;host['gems']=values
    kind,i,j=donor
    removed=None
    if kind=='socket':entries[i]['gems'][j]=displaced
    else:
        if kind=='pool':result['gem_pool'].remove(gem)
        elif i<len(result['items']):result['items'].pop(i);removed=i
        else:result['storage'].pop(i-len(result['items']))
        if displaced:result.setdefault('storage',[]).append({'id':displaced,'gems':[]})
    check_gem_inventory(result,board)
    return result,removed


def plan(board, request, table, log, variant):
    """Follow generic production and activation links for at most two hops."""
    cat=get_catalog();entries=board['items']+board.get('storage',[])
    all_keys={e['id'] for e in entries}|set(board.get('gem_pool',[]))
    all_keys.update(gem_id(g) for e in entries for g in e.get('gems',[]) if g)
    focus={request['index']:6.};edits=[];offers_used=[]
    for resource,severity in sorted(request['resources'].items(),key=lambda x:-x[1]):
        candidates=[]
        for offer in resource_offers(table,resource,all_keys):
            strength=offer_strength(offer,table,request['target'])
            if not strength:continue
            key=offer.get('host',offer.get('item'))
            for i,e in enumerate(entries):
                if e['id']!=key or cat.spec_of(key).is_bag:continue
                actual=log['items'][i] if i<len(log['items']) else {}
                active=actual.get('activations',0)+actual.get('mini_activations',0)
                # A socket effect may listen to global debuffs, independent of
                # its host's own activation rate. Only a direct item offer uses
                # observed item activations as a weak proposal tie breaker.
                score=math.log1p(strength)*(1+.08*min(active,12) if offer['kind']=='item' else 1.)
                if i==request['index']:score *= .25
                # Retain diversity; every alternative is still checked in battle.
                score += .18*(variant%2)*(cat.spec_of(key).star_out_total>0)
                candidates.append((score,i,offer))
        for _,i,offer in sorted(candidates,key=lambda x:-x[0])[:2]:
            focus[i]=max(focus.get(i,0),3+severity)
            if offer['kind']=='socket':edits.append((offer['gem'],i))
            offers_used.append(dict(resource=resource,index=i,offer=offer))
    # Include supply prerequisites and effective recipients together, rather than
    # improving isolated shallow stars. No item ID influences these choices.
    primary=list(focus)
    for i in primary:
        sp=cat.spec_of(entries[i]['id'])
        if sp.star_out_total:
            compatible=[]
            for j,e in enumerate(entries):
                other=cat.spec_of(e['id'])
                if i==j or other.is_bag or table['items'][e['id']]['is_gem']:continue
                if any(cat.star_compatible(sp.idx,other.idx,c,bool(e.get('crafted'))) for c in range(4)):
                    actual=log['items'][j] if j<len(log['items']) else {}
                    importance=other.recipient_weight+math.log1p(actual.get('damage',0))*.4
                    compatible.append((importance,j))
            for _,j in sorted(compatible,reverse=True)[:4]:focus[j]=max(focus.get(j,0),1.)
        for j,e in enumerate(entries):
            other=cat.spec_of(e['id'])
            profile=table['items'][e['id']]
            if j==i or other.is_bag or not other.star_out_total:continue
            if not any(cat.star_compatible(other.idx,sp.idx,c,bool(entries[i].get('crafted'))) for c in range(4)):continue
            # Upstream activation watchers and resource/tempo modifiers.
            if ('activation_dependency' in profile['mechanism_primitives'] or
                any(x['operation']=='Modify' or x['resource']=='mana' for x in profile['effects'])):
                focus[j]=max(focus.get(j,0),2.)
    chosen=sorted(focus,key=lambda i:-focus[i])[:12]
    return dict(focus={i:focus[i] for i in chosen},gem_edits=edits[:2],offers=offers_used,request=request)


def joint_repack(board, focus, rng, *, deadline, strict=False):
    """CP-SAT over joint positions, full-star conjunctions and optional storage.

    Bag coverage stays fixed. Existing connected card positions stay fixed. Every
    movable instance keeps its original position as an option. Exact legality and
    inventory conservation are checked independently after solving.
    """
    cat=get_catalog();table=get_placement_table();entries=board['items']+board.get('storage',[])
    specs=[cat.spec_of(e['id']) for e in entries];n_active=len(board['items'])
    compiled=cat.compile_board(board);coverage=0;masks=[]
    for e,sp in zip(entries,specs):
        mask=item_occ_mask(sp,*e['at'],e.get('r',0)) if 'at' in e else 0
        masks.append(mask)
        if sp.is_bag:coverage |= mask
    movable=[i for i,sp in enumerate(specs) if not sp.is_bag and
             not (i<n_active and sp.is_card and compiled.node_struct[i,0]) and
             (i<n_active or i in focus) and not (sp.is_shop_econ_only and i>=n_active)]
    fixed=set(range(len(entries)))-set(movable)
    blocked=0
    for i in fixed:
        if not specs[i].is_bag:blocked |= masks[i]
    free=coverage & ~blocked
    if time.monotonic()>=deadline-.1:return None,{'status':'time_before_model'}
    model=cp_model.CpModel();options={};cell_terms=defaultdict(list);objectives=[]
    # Candidate domains favor the current core region while retaining global moves.
    region=0
    for i in focus:region |= masks[i]
    for i in movable:
        sp=specs[i];ranked=[]
        for p in table.get(sp.idx):
            if p.occ_mask & ~free:continue
            preserve=int(p.occ_mask==masks[i] and p.rot_deg==entries[i].get('r',0))
            value=4*preserve+.15*(p.occ_mask & region).bit_count()+rng.random()*.65
            for c,aff in enumerate(p.aff_masks):
                if sp.affects_empty[c]:value += .5*(aff & free).bit_count()
                else:value += .12*(aff & coverage).bit_count()
            ranked.append((value,p,preserve))
        ranked.sort(key=lambda x:-x[0]);cap=28 if i in focus else 7
        domain=ranked[:cap]
        original=next((x for x in ranked if x[2]),None)
        if original and original not in domain:domain.append(original)
        choices=[]
        for _,p,preserve in domain:
            var=model.new_bool_var('');choices.append((var,p))
            for bit in bits(p.occ_mask):cell_terms[bit].append(var)
            objectives.append((3*preserve+int(rng.random()*3))*var)
        # Storing weak/contending items is allowed, but carries an explicit cost.
        if not sp.mandatory_static:
            store=model.new_bool_var('');choices.append((store,None))
            penalty=round(22+12*sp.recipient_weight+min(50,sp.dps*4)+25*focus.get(i,0))
            if i>=n_active:penalty=0
            objectives.append(-penalty*store)
        if not choices:return None,{'status':'empty_domain'}
        model.add_exactly_one([v for v,p in choices]);options[i]=choices
        if original:
            for v,p in choices:model.add_hint(v,int(p==original[1]))
    occupied={}
    for bit in bits(coverage):
        occ=model.new_bool_var('');occupied[bit]=occ
        model.add(sum(cell_terms[bit])+int(bool(blocked & bit))==occ)
    focal_sources=[i for i in focus if i in options and specs[i].star_out_total]
    for i in sorted(focal_sources,key=lambda j:-focus[j])[:6]:
        sp=specs[i]
        for x,p in options[i]:
            if p is None:continue
            good_all=[]
            for color in range(4):
                if not sp.only_first_star:
                    good_all.extend([0]*(len(sp.aff_cells[p.rot_idx][color])-p.aff_masks[color].bit_count()))
                # First-target effects are not full-star conjunctions.
                if not p.aff_masks[color]:continue
                for bit in bits(p.aff_masks[color]):
                    if not bit & coverage:
                        if not sp.only_first_star:good_all.append(0)
                        continue
                    terms=[];always=False
                    for j,other in enumerate(specs):
                        if j==i or other.is_bag:continue
                        if not cat.star_compatible(sp.idx,other.idx,color,bool(entries[j].get('crafted'))):continue
                        if j in options:
                            terms.extend(v for v,q in options[j] if q is not None and q.occ_mask & bit)
                        elif masks[j] & bit:always=True
                    if always:good=1
                    elif sp.affects_empty[color]:
                        # Empty inside a bag or occupied by a compatible recipient.
                        good=model.new_bool_var('');model.add(good==1-occupied[bit]+sum(terms))
                    elif terms:
                        good=model.new_bool_var('');model.add(good==sum(terms))
                    else:good=0
                    good_all.append(good)
                    if isinstance(good,int):
                        if good:objectives.append(round(5*focus[i])*x)
                    else:
                        both=model.new_bool_var('');model.add(both<=x);model.add(both<=good);model.add(both>=x+good-1)
                        objectives.append(round(5*focus[i])*both)
            if good_all and not sp.only_first_star:
                complete=model.new_bool_var('');model.add(complete<=x)
                for good in good_all:model.add(complete<=good)
                model.add(complete>=x+sum(good_all)-len(good_all))
                objectives.append(round(30*focus[i])*complete)
                if strict and i==focal_sources[0]:model.add(complete==x)
    if time.monotonic()>=deadline-.03:return None,{'status':'time_after_model'}
    model.maximize(sum(objectives));solver=cp_model.CpSolver()
    solver.parameters.num_search_workers=1
    solver.parameters.max_time_in_seconds=min(.35,max(.01,deadline-time.monotonic()-.015))
    solver.parameters.random_seed=rng.randrange(1<<29)
    status=solver.solve(model)
    info=dict(status=solver.status_name(status),variables=len(model.proto.variables),objective=None)
    if status not in (cp_model.FEASIBLE,cp_model.OPTIMAL):return None,info
    info['objective']=solver.objective_value
    placed=[];stored=[]
    for i,e in enumerate(entries):
        if i in options:
            p=next(p for v,p in options[i] if solver.value(v))
            target=strip_for_entry(e,keep_placement=False)
            if p is not None:target.update(at=[p.r,p.c],r=p.rot_deg);placed.append(target)
            else:stored.append(target)
        elif i<n_active:placed.append(deepcopy(e))
        else:stored.append(deepcopy(e))
    result={**board,'items':placed,'storage':stored}
    if not is_valid_layout_fast(placed,stored,cat):raise RuntimeError('invalid resource repair')
    check_gem_inventory(result,board)
    return result,info


class ResourceRepair:
    """At most two logged parents and four full candidates within the same budget."""
    def __init__(self, *, seed, table=None):
        self.table=table or profiles();self.rng=random.Random(seed ^ 0x51A7)
        self.records=[];self.offered=0;self.attempted=set();self.diagnostic_fights=0

    def propose(self, board, packed_opponent, fight_seed, *, simulator, deadline):
        if len(self.attempted)>=2 or self.offered>=4 or time.monotonic()>=deadline-.2:return []
        key=battle_key(board,get_catalog())
        if key in self.attempted:return []
        self.attempted.add(key);start=time.monotonic()
        # Godot's bag-first sort is intentionally not stable among equal keys.
        # Construct groups and interpret native indices in that exact order.
        board=assemble_for_sim(board)
        groups=prepare_groups(board,self.table)
        if len(board['items'])>128 or len(groups)>256:
            self.records.append(dict(parent_key=key,skipped='diagnostic_capacity',requests=[],proposals=[]))
            return []
        result,log=simulator.run_diagnostic(board,packed_opponent,
                groups=groups,horizon_s=15,seed=fight_seed,
                round_id=board['round'],below_master=board.get('rating',400)<400,
                formal_ev_gate=500000,live_deferred=True)
        self.diagnostic_fights+=1
        if result.timed_out or result.formal_ev_capped:
            self.records.append(dict(parent_key=key,skipped='incomplete_fight',requests=[],proposals=[]))
            return []
        requests=gaps(board,log,self.table)
        record=dict(parent_key=key,requests=requests,observed_s=log['observed_s'],proposals=[])
        self.records.append(record);output=[]
        for variant in range(2):
            if not requests or time.monotonic()>=deadline-.15 or self.offered>=4:break
            request=requests[0] if variant==0 else next((r for r in requests if r['kind']!=requests[0]['kind']),requests[min(1,len(requests)-1)])
            selected=plan(board,request,self.table,log,variant)
            base=board
            for gem,host_index in selected['gem_edits']:
                # Avoid index shifts from loose-gem removals: find the exact host
                # by identity in the unchanged prefix before applying one transfer.
                changed=move_gem(base,gem,host_index)
                if changed is not None:
                    base,removed=changed
                    if removed is not None:
                        selected['focus']={i-int(i>removed):v for i,v in selected['focus'].items() if i!=removed}
                break
            if request['kind'] in ('card','charge'):
                from backpack_v2.lns import card_chain_repair_lns,charge_circuit_repair_lns
                fn=card_chain_repair_lns if request['kind']=='card' else charge_circuit_repair_lns
                trial=fn(base,self.rng,get_catalog(),noise=.15)
                if trial is not None:base=trial
                # Existing generic route operators already return whole layouts;
                # their new battle-driven invocation still races without a prior.
                candidate,cpinfo=base,dict(status='generic_connectivity_repair')
            else:
                candidate,cpinfo=joint_repack(base,selected['focus'],self.rng,
                            deadline=min(deadline,start+1.65),strict=variant==0)
            if candidate is None and base is not board:
                candidate=base;cpinfo['fallback']='owned_gem_transfer_only'
            detail=dict(request=request,focus=selected['focus'],gem_edits=selected['gem_edits'],cp=cpinfo)
            record['proposals'].append(detail)
            if candidate is not None:
                check_gem_inventory(candidate,board)
                candidate={**candidate,'_origin':'resource_joint','_resource_repaired':True}
                output.append(candidate);self.offered+=1
        record['seconds']=time.monotonic()-start
        return output

    def export(self):
        return dict(offered=self.offered,diagnostic_fights=self.diagnostic_fights,records=self.records)
