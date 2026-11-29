"""Generic center-neighbor placement for explicit owned-instance fusions.

The bag layer stays fixed. CP-SAT places all requested bodies jointly; spare
items can enter storage. Unknown/time-limit and proven fixed-bag infeasibility
are reported separately. Recipe choice belongs to the original shop matcher.
"""
from copy import deepcopy
import random,time
from backpack_v2.board_ops import get_placement_table,item_occ_mask,pack_remaining_items,strip_for_entry,is_valid_layout_fast
from backpack_v2.fusion_protocol import normalize,uid
from backpack_v2.gems import check_gem_inventory,gem_id
from backpack_v2.semantics import get_catalog


def neighbors(mask):
    out=0
    while mask:
        bit=mask&-mask;i=bit.bit_length()-1;r,c=divmod(i,9);mask^=bit
        for rr,cc in ((r+1,c),(r-1,c),(r,c+1),(r,c-1)):
            if 0<=rr<7 and 0<=cc<9:out|=1<<(rr*9+cc)
    return out


def bodies(board):
    rows={};sockets={}
    for entry in board['items']+board.get('storage',[]):
        u=uid(entry)
        if u:
            rows[u]=entry
            for i,g in enumerate(entry.get('gems',[])):
                if gem_id(g):sockets[f'gem:{(u,i,gem_id(g))}']=u
    return rows,sockets


def satisfied(board,groups):
    rows,sockets=bodies(board);cat=get_catalog();active={uid(e) for e in board['items']}
    def get(u):
        host=sockets.get(u,u);e=rows.get(host)
        return (host,e,item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0))) if e is not None and host in active and 'at' in e else None
    for group in normalize(groups):
        center=get(group['center_uid'])
        if center is None:return False
        for u in group['ingredient_uids']:
            other=get(u)
            if other is None:return False
            if center[0]==other[0]:
                if u not in sockets and group['center_uid'] not in sockets:return False
                continue
            bag=cat.spec_of(center[1]['id']).is_bag or cat.spec_of(other[1]['id']).is_bag
            if not ((center[2]&other[2]) if bag else (neighbors(center[2])&other[2])):return False
    return True


def arrange(board,authoritative,groups,*,seed=1,seconds=.2):
    start=time.monotonic();groups=normalize(groups)
    report=dict(requested=len(groups),satisfied=False,scope='current bag layer',status='not_attempted')
    if satisfied(board,groups):return deepcopy(board),dict(report,satisfied=True,status='already_satisfied')
    rows,sockets=bodies(authoritative);required=[];edges=[]
    for group in groups:
        center=sockets.get(group['center_uid'],group['center_uid'])
        for u in [group['center_uid']]+group['ingredient_uids']:
            body=sockets.get(u,u)
            if body not in rows:return None,dict(report,status='missing_instance')
            if body not in required:required.append(body)
        edges.extend((center,sockets.get(u,u)) for u in group['ingredient_uids'] if center!=sockets.get(u,u))
    cat=get_catalog();bags=[e for e in board['items'] if cat.spec_of(e['id']).is_bag];bagmap={uid(e):e for e in bags};coverage=0
    for e in bags:coverage|=item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0))
    if any(cat.spec_of(rows[u]['id']).is_bag and u not in bagmap for u in required):return None,dict(report,status='required_bag_not_placed')
    from ortools.sat.python import cp_model
    model=cp_model.CpModel();table=get_placement_table();choices={};cells={};objective=[]
    for u in required:
        entry=rows[u];spec=cat.spec_of(entry['id']);options=[]
        poses=[p for p in table.get(spec.idx) if (p.occ_mask&coverage==p.occ_mask if not spec.is_bag else [p.r,p.c]==bagmap[u]['at'] and p.rot_deg==bagmap[u].get('r',0))]
        for p in poses:
            v=model.NewBoolVar(f'b{len(choices)}p{len(options)}');options.append((v,p))
            exact=entry.get('at')==[p.r,p.c] and entry.get('r',0)==p.rot_deg
            objective.append(v*(1000*int(exact)-int(abs(p.center_r-3)+abs(p.center_c-4))))
            if not spec.is_bag:
                for i in range(63):
                    if p.occ_mask>>i&1:cells.setdefault(i,[]).append(v)
        if not options:return None,dict(report,status='infeasible_current_bags')
        model.AddExactlyOne([v for v,p in options]);choices[u]=options
    for bucket in cells.values():model.AddAtMostOne(bucket)
    for a,b in edges:
        bag=cat.spec_of(rows[a]['id']).is_bag or cat.spec_of(rows[b]['id']).is_bag
        for v,p in choices[b]:
            compatible=[w for w,q in choices[a] if (q.occ_mask&p.occ_mask if bag else neighbors(q.occ_mask)&p.occ_mask)]
            model.Add(sum(compatible)>=v)
    model.Maximize(sum(objective));solver=cp_model.CpSolver();solver.parameters.num_search_workers=1;solver.parameters.random_seed=seed&0x7fffffff
    remaining=seconds-(time.monotonic()-start)
    if remaining<=0:return None,dict(report,status='time_limit')
    solver.parameters.max_time_in_seconds=remaining;status=solver.Solve(model)
    if status not in (cp_model.FEASIBLE,cp_model.OPTIMAL):return None,dict(report,status='infeasible_current_bags' if status==cp_model.INFEASIBLE else 'time_limit')
    selected=[];used=0
    for u,options in choices.items():
        if cat.spec_of(rows[u]['id']).is_bag:continue
        p=next(p for v,p in options if solver.Value(v));selected.append(dict(rows[u],at=[p.r,p.c],r=p.rot_deg));used|=p.occ_mask
    pending=[];parked=[]
    # The authoritative inventory preserves all instance metadata and socket identities.
    for e in authoritative['items']+authoritative.get('storage',[]):
        u=uid(e)
        if u in required:continue
        if cat.spec_of(e['id']).is_bag:
            if u not in bagmap:parked.append(strip_for_entry(e,keep_placement=False))
        else:pending.append(strip_for_entry(e,keep_placement=False))
    other,stored,_=pack_remaining_items(bags,coverage,selected,used,pending,random.Random(seed),noise=.1)
    result=dict(authoritative,items=bags+other,storage=parked+stored)
    check_gem_inventory(result,authoritative)
    if not is_valid_layout_fast(result['items'],[e for e in result['storage'] if not cat.spec_of(e['id']).is_bag]):raise AssertionError('Illegal joint fusion geometry')
    if not satisfied(result,groups):raise AssertionError('Joint placement violated requested center adjacency')
    return result,dict(report,status='satisfied',satisfied=True,wall_s=time.monotonic()-start)
