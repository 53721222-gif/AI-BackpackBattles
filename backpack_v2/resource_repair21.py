"""Early, bounded multi-opponent resource repair. Only mechanism primitives.

The independent worker makes a slow native diagnostic or CP solve cancellable.
No layout is selected here: every returned proposal still enters the native race.
"""
from collections import Counter,defaultdict
from copy import deepcopy
import math
import multiprocessing as mp
import random
import statistics as st
import time

from ortools.sat.python import cp_model

from backpack_ai.provenance import digest
from backpack_v2.board_ops import (assemble_for_sim,get_placement_table,item_occ_mask,
                                   is_valid_layout_fast,strip_for_entry,topology_key)
from backpack_v2.gems import gem_id,socket_catalog,check_gem_inventory
from backpack_v2.resource_repair import profiles,prepare_groups,gaps,plan,joint_repack,bits
from backpack_v2.resource_profiles import socket_profile
from backpack_v2.semantics import get_catalog
from native_sim.sim import get_simulator


def consensus(board,logs,table):
    """Require agreement on >=3/4 fights; optional cheap side effects do not gate repair."""
    cat=get_catalog();n=len(logs);need=math.ceil(.75*n);requests=[]
    if n<3:return [],{},{}
    pressure_rows=[]
    grouped=defaultdict(list)
    for log in logs:
        per_fight={}
        for g in gaps(board,log,table):
            grouped[(g['kind'],g['index'],g.get('group_id',''))].append(g)
        for group in log['cost_groups']:
            if group['target']=='self' and len([r for r in group['requirements'] if r!='health'])>=2:
                for resource in group['requirements']:
                    if resource!='health':
                        severity=group['shortage_seconds'].get(resource,0)/max(.01,log['observed_s'])
                        per_fight[resource]=max(per_fight.get(resource,0),severity)
        pressure_rows.append(per_fight)
    pressure={r:st.median(row.get(r,0) for row in pressure_rows) for r in set().union(*pressure_rows)}
    for (kind,i,gid),values in grouped.items():
        if len(values)<need:continue
        row=values[0];sp=cat.spec_of(board['items'][i]['id'])
        if kind=='empty_stars' and row['priority']<1.5:continue
        if kind=='conditional_cost':
            costs=next(g['requirements'] for g in logs[0]['cost_groups'] if g['id']==gid and g['item_index']==i)
            multi=len([r for r in costs if r not in ('health','stamina')])>=2
            if not multi:
                # A secondary resource sink may be unused while the item is
                # already doing useful work. That is not a zero-trigger core.
                inactive=sum(l['items'][i]['activations']==0 and l['items'][i]['mini_activations']==0
                             and l['items'][i]['damage']==0 and l['items'][i]['healing']==0
                             and not l['items'][i]['produced'] for l in logs)
                if not sp.has_periodic_cd or inactive<need:continue
            zero=sum(not any(l['items'][i]['spend_events'].get(r,0) for r in costs if r!='health') for l in logs)
            if zero<need:continue
            resources={r:st.median([v['resources'].get(r,0) for v in values]) for r in set().union(*(v['resources'] for v in values))}
            resources={r:v for r,v in resources.items() if v>=.35}
            if not resources:continue
            row={**row,'resources':resources}
        requests.append({**row,'agreeing_fights':len(values),'fights':n})
    damages={i:st.median(l['items'][i]['damage'] for l in logs) for i in range(len(board['items']))}
    total=sum(damages.values());core={}
    speed_bags=[(cat.spec_of(e['id']),item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0)))
                for e in board['items'] if cat.spec_of(e['id']).is_bag and cat.spec_of(e['id']).bag_speed_bonus>0]
    loose=sum(1 for e in board['items']+board.get('storage',[]) if table['items'][e['id']]['is_gem'])+len(board.get('gem_pool',[]))
    for i,value in sorted(damages.items(),key=lambda x:-x[1])[:2]:
        e=board['items'][i];sp=cat.spec_of(e['id'])
        if not sp.has_cooldown or value<10 or value<.4*max(total,1):continue
        if sum(l['items'][i]['damage']>0 for l in logs)<need:continue
        mask=item_occ_mask(sp,*e['at'],e.get('r',0))
        current=sum(bool(mask&m) and cat.bag_compatible(b.idx,sp.idx) for b,m in speed_bags)
        possible=min(len(speed_bags),mask.bit_count())
        empty=sp.sockets-sum(bool(g) for g in e.get('gems',[]))
        # Large measurable core, with several unused socket/acceleration slots.
        if possible-current>=2 and (loose>=2 or possible-current>=3) or empty>=2 and loose>=2:
            core[i]=value/max(total,1)
            requests.append(dict(kind='tempo',index=i,resources={},target='self',priority=4+value/max(total,1),
                agreeing_fights=n,fights=n,current_speed_bags=current,optimistic_speed_bags=possible,
                evidence='dominant measured direct-damage source with a large inventory/socket/tempo opportunity'))
    return sorted(requests,key=lambda x:-x['priority']),pressure,core


def proposal_key(board,cat=None):
    """Ignore trailing empty sockets; retain actual gem order and body geometry."""
    def normalize(entry):
        values=[gem_id(g) for g in entry.get('gems',[])]
        while values and values[-1] is None:values.pop()
        return {**entry,'gems':values}
    return topology_key({**board,'items':[normalize(e) for e in board['items']]},cat or get_catalog())


def gem_bundle(board,logs,table,pressure,core,mode,rng,deadline,forbidden=(),*,max_moves=3):
    """Assign individual gem instances to slots; duplicate IDs may share a host."""
    cat=get_catalog();entries=board['items']+board.get('storage',[]);active=len(board['items'])
    _,counts=socket_catalog();slots=[];instances=[]
    for i,e in enumerate(entries):
        for j in range(counts.get(e['id'],0)):
            slots.append((i,j))
            if j<len(e.get('gems',[])) and gem_id(e['gems'][j]):instances.append((gem_id(e['gems'][j]),('slot',i,j)))
        if table['items'][e['id']]['is_gem']:instances.append((e['id'],('loose',i,0)))
    for j,g in enumerate(board.get('gem_pool',[])):instances.append((g,('pool',j,0)))
    if not instances or not slots:return deepcopy(board),dict(moves=0)
    damage=[st.median(l['items'][i]['damage'] for l in logs) if i<active else 0 for i in range(len(entries))]
    peak=max(1,max(damage));candidate_hosts={i for i in range(active) if counts.get(entries[i]['id'],0)}
    score_cache={}
    def utility(gem,host):
        key=(gem,host)
        if key in score_cache:return score_cache[key]
        socket=socket_profile(table,gem,entries[host]['id']);value=0.
        for row in socket['effects']:
            e=row['effect'];amount=row['effective_base_coefficient'] or 0
            if amount<=0:continue
            r=e['resource'];op=e['operation'];strength=math.log1p(amount)
            if op.startswith('Modify') and r in ('speed','damage_bonus','damage_factor'):
                if op=='ModifyDecrease':continue
                modifier_strength=math.log1p(amount*10) if r=='speed' else strength
                value+=modifier_strength*({'tempo':14,'balanced':6,'supply':2}[mode])*damage[host]/peak
            elif op=='Produce':
                if e['target']=='self' and r in ('armor','mana','stamina','health','luck','spikes'):
                    importance=.4+pressure.get(r,0)*(3 if mode=='supply' else 1.5)
                    if r=='mana':importance+=damage[host]/peak
                    value+=strength*importance*({'tempo':.3,'balanced':1.,'supply':1.5}[mode])
                elif e['target']=='opponent' and r in ('poison','cold','blind'):
                    value+=strength*.5*damage[host]/peak
        score_cache[key]=round(100*value)
        return score_cache[key]
    model=cp_model.CpModel();choices={};slot_terms=defaultdict(list);allocation_terms=defaultdict(list);moved=[];objective=[]
    for k,(gem,origin) in enumerate(instances):
        domain=[]
        destinations=[s for s in slots if s[0] in candidate_hosts]
        if origin[0]=='slot' and (origin[1],origin[2]) not in destinations:destinations.append((origin[1],origin[2]))
        for host,j in destinations:
            var=model.new_bool_var('');domain.append((var,('slot',host,j)))
            slot_terms[host,j].append(var)
            allocation_terms[gem,host].append(var)
            same=origin==('slot',host,j)
            objective.append((utility(gem,host)+(2 if same else 0)+rng.randrange(2))*var)
            if not same:moved.append(var)
        if origin[0]!='slot':
            stay=model.new_bool_var('');domain.append((stay,origin))
        choices[k]=domain;model.add_exactly_one([v for v,_ in domain])
    for terms in slot_terms.values():model.add_at_most_one(terms)
    if max_moves is not None:model.add(sum(moved)<=max_moves)
    # No-good assignments break identical solver optima across bundle variants.
    for previous in forbidden:
        counts_before=Counter((instances[k][0],dest[1]) for k,dest in previous.items() if dest[0]=='slot')
        equal=[]
        for key,terms in allocation_terms.items():
            same=model.new_bool_var('');model.add(sum(terms)==counts_before[key]).only_enforce_if(same)
            model.add(sum(terms)!=counts_before[key]).only_enforce_if(same.Not());equal.append(same)
        if equal:model.add(sum(equal)<=len(equal)-1)
    model.maximize(sum(objective));solver=cp_model.CpSolver();solver.parameters.num_search_workers=1
    solver.parameters.max_time_in_seconds=min(.18,max(.005,deadline-time.monotonic()-.03))
    solver.parameters.random_seed=rng.randrange(1<<29)
    if time.monotonic()>=deadline-.02:return None,dict(status='deadline')
    status=solver.solve(model)
    if status not in (cp_model.FEASIBLE,cp_model.OPTIMAL):return None,dict(status=solver.status_name(status))
    assignment={k:next(d for v,d in domain if solver.value(v)) for k,domain in choices.items()}
    result=deepcopy(board);all_entries=result['items']+result.get('storage',[])
    for e in all_entries:
        if counts.get(e['id'],0):e['gems']=[None]*counts[e['id']]
    remove=set();pool_remove=set();edits=[]
    for k,(gem,origin) in enumerate(instances):
        dest=assignment[k]
        if dest[0]=='slot':all_entries[dest[1]]['gems'][dest[2]]=gem
        if dest!=origin:
            edits.append(dict(gem=gem,source=origin,target=dest))
            if origin[0]=='loose':remove.add(origin[1])
            elif origin[0]=='pool':pool_remove.add(origin[1])
    result['items']=[e for i,e in enumerate(all_entries[:active]) if i not in remove]
    result['storage']=[e for i,e in enumerate(all_entries[active:],active) if i not in remove]
    result['gem_pool']=[g for i,g in enumerate(board.get('gem_pool',[])) if i not in pool_remove]
    check_gem_inventory(result,board)
    return result,dict(status=solver.status_name(status),moves=len(edits),edits=edits,assignment=assignment)


def retile_speed_bags(board,target_indices,rng,deadline,forbidden=()):
    """Exact local bag tiling preserves coverage and all body placements."""
    cat=get_catalog();table=get_placement_table();entries=board['items']
    masks=[item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0)) for e in entries]
    bag_ids=[i for i,e in enumerate(entries) if cat.spec_of(e['id']).is_bag]
    cores=[i for i in target_indices if i<len(entries) and not cat.spec_of(entries[i]['id']).is_bag]
    if not cores:return deepcopy(board),dict(status='no_core')
    region=0
    for i in cores:region |= masks[i]
    selected=[i for i in bag_ids if cat.spec_of(entries[i]['id']).bag_speed_bonus>0 or masks[i]&region]
    neighbors=[i for i in bag_ids if i not in selected]
    core_cells=[divmod(bit.bit_length()-1,9) for bit in bits(region)]
    def distance(i):
        return min(abs(r-rr)+abs(c-cc) for bit in bits(masks[i])
                   for r,c in [divmod(bit.bit_length()-1,9)] for rr,cc in core_cells)
    neighbors.sort(key=distance)
    selected+=neighbors[:max(0,min(14-len(selected),4))]
    union=0
    for i in selected:union |= masks[i]
    model=cp_model.CpModel();options={};cells=defaultdict(list);objective=[];identical=defaultdict(list)
    for i in selected:
        sp=cat.spec_of(entries[i]['id']);domain=[]
        for rank,p in enumerate(table.get(sp.idx)):
            if p.occ_mask & ~union:continue
            v=model.new_bool_var('');domain.append((v,p,rank))
            for bit in bits(p.occ_mask):cells[bit].append(v)
            bonus=int(p.occ_mask==masks[i])
            if sp.bag_speed_bonus>0:
                for j in cores:
                    if cat.bag_compatible(sp.idx,cat.spec_of(entries[j]['id']).idx) and p.occ_mask&masks[j]:
                        bonus+=round(1200*sp.bag_speed_bonus)
                # Preserve some speed of other functioning cooldown items.
                bonus+=sum(2 for j,e in enumerate(entries) if j not in cores and cat.spec_of(e['id']).has_cooldown and p.occ_mask&masks[j])
            objective.append((bonus+rng.randrange(2))*v)
            model.add_hint(v,int(p.occ_mask==masks[i]))
        if not domain:return None,dict(status='empty_bag_domain')
        model.add_exactly_one([v for v,_,_ in domain]);options[i]=domain
        identical[digest(strip_for_entry(entries[i],keep_placement=False))].append(i)
    for bit in bits(union):model.add(sum(cells[bit])==1)
    for group in identical.values():
        group.sort(key=lambda i:(entries[i]['at'],entries[i].get('r',0)))
        for a,b in zip(group,group[1:]):
            model.add(sum(rank*v for v,_,rank in options[a])<=sum(rank*v for v,_,rank in options[b]))
    for prior in forbidden:
        terms=[v for i,domain in options.items() for v,p,_ in domain if prior.get(i)==(p.r,p.c,p.rot_deg)]
        if len(terms)==len(options):model.add(sum(terms)<=len(options)-1)
    model.maximize(sum(objective));solver=cp_model.CpSolver();solver.parameters.num_search_workers=1
    solver.parameters.max_time_in_seconds=min(.28,max(.005,deadline-time.monotonic()-.025))
    solver.parameters.random_seed=rng.randrange(1<<29)
    if time.monotonic()>=deadline-.02:return None,dict(status='deadline')
    status=solver.solve(model)
    if status not in (cp_model.FEASIBLE,cp_model.OPTIMAL):return None,dict(status=solver.status_name(status))
    result=deepcopy(board);assignment={}
    for i,domain in options.items():
        p=next(p for v,p,_ in domain if solver.value(v));result['items'][i].update(at=[p.r,p.c],r=p.rot_deg)
        assignment[i]=(p.r,p.c,p.rot_deg)
    if not is_valid_layout_fast(result['items'],result.get('storage',[])):raise RuntimeError('invalid bag retile')
    check_gem_inventory(result,board)
    return result,dict(status=solver.status_name(status),bag_count=len(selected),assignment=assignment)


def focused_opportunities(board,table):
    """Cheap inventory/geometry screen; no fights, CP, names or exam predicates."""
    cat=get_catalog();_,counts=socket_catalog();loose=Counter(board.get('gem_pool',[]))
    for e in board['items']+board.get('storage',[]):
        if table['items'][e['id']]['is_gem']:loose[e['id']]+=1
    bags=[(cat.spec_of(e['id']),item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0)))
          for e in board['items'] if cat.spec_of(e['id']).is_bag and cat.spec_of(e['id']).bag_speed_bonus>0]
    total_weapon_dps=sum(max(0,cat.spec_of(e['id']).dps) for e in board['items']
                         if 'weapon' in table['items'][e['id']]['types'])
    opportunities={}
    for i,e in enumerate(board['items']):
        sp=cat.spec_of(e['id'])
        if 'weapon' not in table['items'][e['id']]['types'] or not sp.has_cooldown or sp.dps<=0:continue
        empty=max(0,counts.get(e['id'],0)-sum(bool(gem_id(g)) for g in e.get('gems',[])))
        speed=[]
        if empty:
            for gem,n in loose.items():
                effects=socket_profile(table,gem,e['id'])['effects']
                gain=sum(r['effective_base_coefficient'] or 0 for r in effects
                         if r['effect']['operation']=='Modify' and r['effect']['resource']=='speed')
                if gain>0:speed.extend([gain]*min(n,empty))
        gem_gain=sum(sorted(speed,reverse=True)[:empty])
        # Normalized against all equipped attack weapons: a small side weapon
        # with one strong gem is not a high-return whole-board repair.
        gem_attack_gain=gem_gain*sp.dps/max(total_weapon_dps,sp.dps)
        mask=item_occ_mask(sp,*e['at'],e.get('r',0))
        compatible=[(b,m) for b,m in bags if cat.bag_compatible(b.idx,sp.idx)]
        current=sum(b.bag_speed_bonus for b,m in compatible if m&mask)
        optimistic=sum(sorted((b.bag_speed_bonus for b,m in compatible),reverse=True)[:mask.bit_count()])
        # At least +20% from loose gems; bag-only work needs +30% and <=half coverage.
        bag_gap=(optimistic>=.4-1e-8 and optimistic-current>=.3-1e-8
                 and current<=optimistic*.5+1e-8)
        if gem_attack_gain>=.2-1e-8 or bag_gap:
            opportunities[i]=dict(empty_slots=empty,loose_gem_speed_gain=gem_gain,
                estimated_inventory_attack_gain=gem_attack_gain,
                current_bag_speed=current,optimistic_bag_speed=optimistic,bag_gap=bag_gap)
    return opportunities


def focused_consensus(board,logs,table):
    """Separate loose-gem opportunity from already-strong-weapon bag deficits."""
    if len(logs)!=4:return [],{},{}
    _,pressure,_=consensus(board,logs,table)
    requests=[];core={}
    for i,opportunity in focused_opportunities(board,table).items():
        shares=[l['items'][i]['damage']/max(1,sum(e['damage'] for e in l['items'])) for l in logs]
        gem_gap=(opportunity['estimated_inventory_attack_gain']>=.2-1e-8
                 and all(l['items'][i]['activations']>=2 for l in logs))
        # A single early death or invulnerable opponent must not erase otherwise
        # consistent evidence. Magnitude uses the four-fight median, not a veto.
        health_ratios=[l['items'][i]['damage']/max(1,l['resources']['opponent']['maximum'].get('health',0)) for l in logs]
        bag_gap=(opportunity['bag_gap'] and st.median(health_ratios)>=.5
                 and all(l['items'][i]['damage']>=10 and l['items'][i]['activations']>=2 and share>=.6
                         for l,share in zip(logs,shares)))
        if not (gem_gap or bag_gap):continue
        core[i]=st.median(shares)
        requests.append(dict(kind='tempo',index=i,resources={},target='self',priority=4+core[i],
            agreeing_fights=4,fights=4,**opportunity,
            median_damage_to_enemy_health=st.median(health_ratios),
            gem_gap=gem_gap,confirmed_bag_gap=bag_gap,
            evidence='four fights confirm active host for >=20% estimated inventory attack gain OR dominant high-damage weapon with severe bag-speed deficit'))
    return requests,pressure,core


def _work(payload,connection):
    board=assemble_for_sim(payload['board']);table=profiles();sim=get_simulator();cat=get_catalog()
    rng=random.Random(payload['seed']^0x2103);deadline=payload['deadline'];logs=[]
    groups=prepare_groups(board,table)
    if len(board['items'])>128 or len(groups)>256:return dict(skipped='capacity',diagnostic_fights=0)
    for opponent,seed in payload['opponents'][:4]:
        if time.monotonic()>=deadline-.1:break
        result,log=sim.run_diagnostic(board,assemble_for_sim(opponent),seed=seed,
                round_id=board['round'],below_master=board.get('rating') is not None and board['rating']<400,
                formal_ev_gate=500000,live_deferred=True,horizon_s=15,groups=groups)
        if result.timed_out or result.formal_ev_capped:return dict(skipped='incomplete',diagnostic_fights=len(logs)+1)
        logs.append(log)
        connection.send(dict(type='progress',diagnostic_fights=len(logs)))
    focused=payload.get('version')=='stage2_2'
    requests,pressure,core=(focused_consensus if focused else consensus)(board,logs,table)
    metadata=dict(diagnostic_fights=len(logs),requests=requests,pressure=pressure,proposals=[],duplicates=0,
                  attempted_bundles=0,no_solution=0)
    connection.send(dict(type='diagnosed',metadata=metadata))
    if not requests:return dict(metadata,skipped='no_consistent_large_bottleneck')
    seen={proposal_key(board,cat)};gem_forbidden=[];bag_forbidden=[]
    for mode in ('balanced','tempo','supply','balanced'):
        if time.monotonic()>=deadline-.1:break
        metadata['attempted_bundles']+=1
        connection.send(dict(type='attempt',number=metadata['attempted_bundles']))
        extra={'max_moves':None} if focused else {}
        base,geminfo=gem_bundle(board,logs,table,pressure,core,mode,rng,deadline,gem_forbidden,**extra)
        if base is None:
            metadata['no_solution']+=1;metadata['stopped']='no_new_assignment';break
        gem_forbidden.append(geminfo.get('assignment',{}))
        # Removing loose gems changes active indices: match preserved equipment
        # instances by their metadata and original placement, not by shifted index.
        targets=[]
        for i in core:
            old=board['items'][i]
            targets.extend(j for j,e in enumerate(base['items']) if e['id']==old['id'] and e['at']==old['at'] and e.get('r',0)==old.get('r',0))
        bagged,baginfo=retile_speed_bags(base,targets,rng,deadline,bag_forbidden)
        if bagged is not None:
            base=bagged
            bag_forbidden.append(baginfo.get('assignment',{}))
        # Resource-only failures may need a joint geometry move as well.
        if not core and requests[0]['kind'] in ('card','charge') and time.monotonic()<deadline-.3:
            from backpack_v2.lns import card_chain_repair_lns,charge_circuit_repair_lns
            repair=card_chain_repair_lns if requests[0]['kind']=='card' else charge_circuit_repair_lns
            trial=repair(base,rng,cat,noise=.15)
            if trial is not None:base=trial
        elif not core and time.monotonic()<deadline-.35:
            median_log={'items':[{k:st.median(l['items'][i][k] for l in logs)
                                 for k in ('activations','mini_activations','damage')}
                                for i in range(len(board['items']))]}
            selection=plan(board,requests[0],table,median_log,0)
            # Gear identities survive gem extraction; remap focus through placement.
            focus={j:w for i,w in selection['focus'].items() for j,e in enumerate(base['items'])
                   if i<len(board['items']) and e['id']==board['items'][i]['id'] and e.get('at')==board['items'][i].get('at')}
            trial,geo=joint_repack(base,focus,rng,deadline=deadline)
            if trial is not None:base=trial
        key=proposal_key(base,cat)
        if key in seen:
            metadata['duplicates']+=1;metadata['stopped']='no_new_physical_layout';break
        seen.add(key);check_gem_inventory(base,board)
        if not is_valid_layout_fast(base['items'],base.get('storage',[])):raise RuntimeError('invalid bundle')
        detail=dict(mode=mode,gems=geminfo,bags=baginfo)
        metadata['proposals'].append(detail)
        connection.send(dict(type='candidate',board={**base,'_origin':'resource_joint21','_resource_repaired':True},detail=detail))
        if len(metadata['proposals'])>=3:break
    return metadata


def _worker(connection):
    profiles();get_catalog();get_placement_table();get_simulator()
    connection.send(dict(type='ready'))
    while True:
        try:payload=connection.recv()
        except EOFError:return
        try:metadata=_work(payload,connection);connection.send(dict(type='done',metadata=metadata))
        except Exception as exc:connection.send(dict(type='error',error=repr(exc)))


class RepairWorker:
    def __init__(self):self.process=None;self.connection=None
    def ready(self,deadline):
        if self.process is not None and self.process.is_alive():return True
        parent,child=mp.get_context('spawn').Pipe();self.connection=parent
        self.process=mp.get_context('spawn').Process(target=_worker,args=(child,),daemon=True)
        self.process.start();child.close()
        if parent.poll(max(0,deadline-time.monotonic())):
            return parent.recv().get('type')=='ready'
        self.stop();return False
    def stop(self):
        if self.process is not None:
            self.process.terminate();self.process.join(.08)
            if self.process.is_alive():self.process.kill();self.process.join(.08)
        if self.connection is not None:self.connection.close()
        self.process=None;self.connection=None


_WORKER=None
def prepare_worker():
    global _WORKER
    if _WORKER is None:_WORKER=RepairWorker()
    if not _WORKER.ready(time.monotonic()+20):raise RuntimeError('resource worker failed to warm')
    return _WORKER


class ResourceRepair21:
    early=True
    def __init__(self,*,seed):
        self.seed=seed;self.records=[];self.offered=0;self.spent_s=0.;self.diagnostic_fights=0
    def propose_early(self,board,opponents,*,deadline):
        global _WORKER
        if self.records:return []
        start=time.monotonic();stop=min(deadline,start+2.6);output=[];record={}
        if _WORKER is None:_WORKER=RepairWorker()
        worker=_WORKER
        try:
            if not worker.ready(stop):record['skipped']='warmup_deadline';return []
            worker.connection.send(dict(board=board,opponents=opponents,seed=self.seed,deadline=stop-.04,
                                        version=getattr(self,'version','stage2_1')))
            while time.monotonic()<stop:
                if not worker.connection.poll(max(0,stop-time.monotonic())):break
                message=worker.connection.recv()
                if message['type']=='candidate':
                    check_gem_inventory(message['board'],board);output.append(message['board'])
                    record.setdefault('proposals',[]).append(message['detail'])
                elif message['type']=='progress':record['diagnostic_fights']=message['diagnostic_fights']
                elif message['type']=='attempt':record['attempted_bundles']=message['number']
                elif message['type']=='diagnosed':record.update(message['metadata'])
                elif message['type']=='done':record.update(message['metadata']);break
                elif message['type']=='error':record['error']=message['error'];break
            else:record['cancelled']=True
            if not record or record.get('cancelled') or time.monotonic()>=stop:
                record['cancelled']=True;worker.stop()
        except (EOFError,BrokenPipeError,OSError) as exc:
            record['error']=repr(exc);worker.stop()
        finally:
            self.spent_s+=time.monotonic()-start
            record['seconds']=self.spent_s;self.records.append(record)
            self.offered=len(output);self.diagnostic_fights=record.get('diagnostic_fights',0)
        return output
    def export(self):
        return dict(version=getattr(self,'version','stage2_1'),offered=self.offered,spent_s=self.spent_s,budget_s=3.,
                    diagnostic_fights=self.diagnostic_fights,records=self.records)


class ResourceRepair22(ResourceRepair21):
    version='stage2_2'
    def propose_early(self,board,opponents,*,deadline):
        if self.records:return []
        start=time.monotonic()
        if not focused_opportunities(board,profiles()):
            self.spent_s=time.monotonic()-start
            self.records.append(dict(skipped='no_inventory_or_bag_opportunity',diagnostic_fights=0,
                                     seconds=self.spent_s,attempted_bundles=0,proposals=[]))
            return []
        # The screen is part of the same aggregate budget as diagnostics and CP.
        result=super().propose_early(board,opponents,deadline=min(deadline,start+2.6))
        self.spent_s=time.monotonic()-start
        self.records[-1]['seconds']=self.spent_s
        return result
