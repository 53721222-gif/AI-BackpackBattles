"""Instance-preserving geometric seeds for buying rollouts, without combat or item rules.

Every physical entry is visited once. The frozen full placement search remains
unchanged; this module only supplies its owned-inventory initial seed.
"""
from copy import deepcopy
import time
from backpack_v2.board_ops import item_occ_mask,get_placement_table,strip_for_entry
from backpack_v2.semantics import get_catalog
from backpack_v2.persistent_effects import resolve_board
from backpack_v2.shop_solver import _bag_subset,physical_legal
from backpack_v2.fusion_protocol import uid,normalize
from backpack_v2.fusion_constraints import bodies,neighbors,satisfied
from backpack_v2.gems import check_gem_inventory
from backpack_v2.warm_start import fill_empty_sockets


def insert_owned(board,bags,fixed=()):
    cat=get_catalog();table=get_placement_table();coverage=0;occupied=0;placed=list(deepcopy(fixed));storage=[]
    fixed_ids={uid(e) for e in fixed}
    for e in bags:coverage|=item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0))
    for e in fixed:occupied|=item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0))
    pending=[]
    for original in board['items']+board.get('storage',[]):
        e=deepcopy(original);spec=cat.spec_of(e['id'])
        if spec.is_bag or uid(e) in fixed_ids:continue
        if 'at' in e:
            mask=item_occ_mask(spec,*e['at'],e.get('r',0))
            if mask&coverage==mask and not mask&occupied:placed.append(e);occupied|=mask;continue
        pending.append(e)
    for e in pending:
        spec=cat.spec_of(e['id']);anchor=e.get('at',[3,4]);poses=sorted(table.get(spec.idx),key=lambda p:(abs(p.r-anchor[0])+abs(p.c-anchor[1]),p.rot_deg!=e.get('r',0)))
        pose=next((p for p in poses if p.occ_mask&coverage==p.occ_mask and not p.occ_mask&occupied),None)
        if pose is None:storage.append(strip_for_entry(e,keep_placement=False))
        else:placed.append(dict(e,at=[pose.r,pose.c],r=pose.rot_deg));occupied|=pose.occ_mask
    bag_ids={uid(e) for e in bags}
    storage.extend(strip_for_entry(e,keep_placement=False) for e in board['items']+board.get('storage',[]) if cat.spec_of(e['id']).is_bag and uid(e) not in bag_ids)
    return dict(board,items=deepcopy(bags)+placed,storage=storage)


def incremental_seed(env,seed=1,*,fill=True,adopt=False):
    state=resolve_board(env.inventory_state());working,parked,previous=_bag_subset(state,.012)
    cat=get_catalog();bags=[e for e in working['items'] if cat.spec_of(e['id']).is_bag]
    board=insert_owned(dict(working,storage=working.get('storage',[])+parked),bags)
    if fill:board=fill_empty_sockets(board)
    check_gem_inventory(board,state)
    if not physical_legal(board):raise ValueError('Illegal instance-preserving seed')
    if adopt:env.adopt_layout(board);return env.inventory_state()
    return board


def joint_seed(board,groups,*,seed=1,seconds=.025):
    groups=normalize(groups)
    if satisfied(board,groups):return deepcopy(board)
    cat=get_catalog();table=get_placement_table();rows,sockets=bodies(board);required=[];edges=[]
    for group in groups:
        center=sockets.get(group['center_uid'],group['center_uid'])
        for u in [group['center_uid']]+group['ingredient_uids']:
            body=sockets.get(u,u)
            if body not in rows:return None
            if body not in required:required.append(body)
        edges.extend((center,sockets.get(u,u)) for u in group['ingredient_uids'] if center!=sockets.get(u,u))
    bags=[e for e in board['items'] if cat.spec_of(e['id']).is_bag];bagmap={uid(e):e for e in bags};coverage=0;choices={};adj={}
    for e in bags:coverage|=item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0))
    for u in required:
        e=rows[u];spec=cat.spec_of(e['id'])
        if spec.is_bag:
            if u not in bagmap:return None
            poses=[p for p in table.get(spec.idx) if [p.r,p.c]==bagmap[u]['at'] and p.rot_deg==bagmap[u].get('r',0)]
        else:poses=[p for p in table.get(spec.idx) if p.occ_mask&coverage==p.occ_mask]
        anchor=e.get('at',[3,4]);poses.sort(key=lambda p:([p.r,p.c]!=e.get('at') or p.rot_deg!=e.get('r',0),abs(p.r-anchor[0])+abs(p.c-anchor[1])))
        if not poses:return None
        choices[u]=poses
        for p in poses:adj[p.occ_mask]=neighbors(p.occ_mask)
    chosen={};deadline=time.monotonic()+seconds;steps=0
    def dfs(i,occupied):
        nonlocal steps
        if i==len(required):return True
        if time.monotonic()>=deadline or steps>10000:return False
        u=required[i];bag=cat.spec_of(rows[u]['id']).is_bag
        for p in choices[u]:
            steps+=1
            if not bag and p.occ_mask&occupied:continue
            valid=True
            for a,b in edges:
                other=b if a==u else a if b==u else None
                if other not in chosen:continue
                q=chosen[other];overlap=bag or cat.spec_of(rows[other]['id']).is_bag
                if not (p.occ_mask&q.occ_mask if overlap else adj[p.occ_mask]&q.occ_mask):valid=False;break
            if valid:
                chosen[u]=p
                if dfs(i+1,occupied if bag else occupied|p.occ_mask):return True
                del chosen[u]
        return False
    if not dfs(0,0):return None
    fixed=[dict(rows[u],at=[p.r,p.c],r=p.rot_deg) for u,p in chosen.items() if not cat.spec_of(rows[u]['id']).is_bag]
    result=insert_owned(board,bags,fixed);check_gem_inventory(result,board)
    return result if physical_legal(result) and satisfied(result,groups) else None
