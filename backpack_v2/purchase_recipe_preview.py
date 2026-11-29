"""Inventory-conserving recipe geometry and conditional post-fight valuation."""
from copy import copy,deepcopy
import random

from backpack_v2.board_ops import get_placement_table,item_occ_mask,pack_remaining_items,strip_for_entry
from backpack_v2.gems import check_gem_inventory
from backpack_v2.shop_solver import physical_legal
from backpack_v2.semantics import get_catalog
from backpack_v2.shop_runtime import ShopRuntime
from backpack_v2.shop_crafting import apply_plans


def clone_env(env,seed=None):
    child=copy(env)
    child.__dict__={k:v if k in ('catalog','rules') else deepcopy(v) for k,v in env.__dict__.items()}
    if seed is not None:child.rng=random.Random(seed)
    return child


def recipe_geometry(board,matched,*,seed=1,seconds=.025):
    """Jointly place actual recipe bodies adjacent, keeping the bag layer.

Socket/gem/bag recipes are still handled by the original matcher on ordinary
quick proposals. Unsupported geometry is not treated as a completed recipe.
"""
    cat=get_catalog();group=[]
    for token in matched:
        entry=token['entry']
        if entry is None or cat.spec_of(entry['id']).is_bag or entry.get('instance_id') is None:return None
        group.append(entry)
    if len({e['instance_id'] for e in group})!=len(group) or len(group)>5:return None
    bags=[e for e in board['items'] if cat.spec_of(e['id']).is_bag];coverage=0
    for bag in bags:coverage|=item_occ_mask(cat.spec_of(bag['id']),*bag['at'],bag.get('r',0))
    from ortools.sat.python import cp_model
    model=cp_model.CpModel();table=get_placement_table();choices=[];cells={};obj=[]
    def adjacent(mask):
        points=[i for i in range(63) if mask>>i&1];result=0
        for i in points:
            r,c=divmod(i,9)
            for rr,cc in ((r+1,c),(r-1,c),(r,c+1),(r,c-1)):
                if 0<=rr<7 and 0<=cc<9:result|=1<<(rr*9+cc)
        return result&~mask
    for i,entry in enumerate(group):
        rows=[]
        poses=[p for p in table.get(cat.spec_of(entry['id']).idx) if p.occ_mask&coverage==p.occ_mask]
        anchor=entry.get('at',group[0].get('at',[3,4]))
        poses.sort(key=lambda p:abs(p.r-anchor[0])+abs(p.c-anchor[1]))
        for p in poses[:64]:
            v=model.NewBoolVar(f'{i}_{len(rows)}');rows.append((v,p))
            exact=entry.get('at')==[p.r,p.c] and entry.get('r',0)==p.rot_deg
            obj.append(v*(100*int(exact)-int(abs(p.center_r-3)+abs(p.center_c-4))))
            mask=p.occ_mask
            while mask:
                bit=mask&-mask;cells.setdefault(bit,[]).append(v);mask^=bit
        if not rows:return None
        model.AddExactlyOne([v for v,p in rows]);choices.append(rows)
    for bucket in cells.values():model.AddAtMostOne(bucket)
    for rows in choices[1:]:
        for v,p in rows:
            compatible=[b for b,bp in choices[0] if adjacent(bp.occ_mask)&p.occ_mask]
            model.Add(sum(compatible)>=v)
    model.Maximize(sum(obj));solver=cp_model.CpSolver();solver.parameters.num_search_workers=1
    solver.parameters.max_time_in_seconds=seconds;solver.parameters.random_seed=seed&0x7fffffff
    status=solver.Solve(model)
    if status not in (cp_model.FEASIBLE,cp_model.OPTIMAL):return None
    placed=[];used=0
    for entry,rows in zip(group,choices):
        p=next(p for v,p in rows if solver.Value(v));placed.append(dict(entry,at=[p.r,p.c],r=p.rot_deg));used|=p.occ_mask
    selected={e['instance_id'] for e in group};pending=[];stored_bags=[]
    for e in board['items']+board.get('storage',[]):
        if e.get('instance_id') in selected:continue
        if cat.spec_of(e['id']).is_bag:
            if e not in bags:stored_bags.append(strip_for_entry(e,keep_placement=False))
        else:pending.append(strip_for_entry(e,keep_placement=False))
    other,stored,_=pack_remaining_items(bags,coverage,placed,used,pending,random.Random(seed),noise=.1)
    result=dict(board,items=bags+other,storage=stored_bags+stored)
    try:check_gem_inventory(result,board)
    except ValueError:return None
    return result if physical_legal(result) else None


def fused_preview(env,*,seed):
    """Only a hypothetical future shop. Never commit its inventory to combat."""
    if env.progress.round>=18:return None,[]
    child=clone_env(env,seed);rt=ShopRuntime(child)
    with rt.active():
        if not rt.game.automaticCraftingEnabled():return None,[]
        rt.crafting.resolve();plans=rt.crafting.plans()
        if not plans:return None,[]
        names=[p['recipe'].fusedItem.key if p['recipe'] else None for p in plans]
        apply_plans(rt,plans);rt.flush()
    return child,names
