"""CPU-only geometric previews; no surrogate training or combat calls."""
from copy import deepcopy
import random,time
from backpack_v2.board_ops import item_occ_mask,get_placement_table,pack_remaining_items,strip_for_entry
from backpack_v2.fusion_constraints import bodies,neighbors,satisfied
from backpack_v2.fusion_protocol import uid,normalize
from backpack_v2.gems import check_gem_inventory,gem_id
from backpack_v2.semantics import get_catalog
from backpack_v2.shop_solver import _bag_subset,physical_legal
from backpack_v2.warm_start import inherited_seeds,fill_empty_sockets
from backpack_v2.persistent_effects import resolve_board


def cat_is_gem(entry):
    from backpack_v2.gems import socket_catalog
    return entry['id'] in socket_catalog()[0]


def cheap_place(env,seed,*,fill=True,adopt=False):
    """Keep surviving geometry, insert owned purchases, and fill available sockets."""
    state=resolve_board(env.inventory_state());working,parked,previous=_bag_subset(state,.012)
    # A newly fused bag can temporarily leave old equipment unsupported.
    # Preserve ownership, but use a legal insertion seed rather than illegal history.
    if not physical_legal(previous):
        cat=get_catalog();bags=[e for e in previous['items'] if cat.spec_of(e['id']).is_bag];coverage=0;used=0;kept=[];stored=list(previous.get('storage',[]))
        for e in bags:coverage|=item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0))
        for e in previous['items']:
            if cat.spec_of(e['id']).is_bag:continue
            mask=item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0))
            if mask&coverage==mask and not mask&used:kept.append(e);used|=mask
            else:stored.append(strip_for_entry(e,keep_placement=False))
        previous=dict(previous,items=bags+kept,storage=stored)
    base,inserted,_=inherited_seeds(working,previous,random.Random(seed),time.monotonic()+.025)
    board=inserted or base;board['storage'].extend(parked)
    # Warm-start's anonymous loose gems regain their current shop instance IDs.
    from collections import defaultdict
    loose=defaultdict(list)
    for entry in state['items']+state.get('storage',[]):
        if cat_is_gem(entry):loose[entry['id']].append(entry)
    for entry in board['items']+board.get('storage',[]):
        if cat_is_gem(entry) and loose[entry['id']]:
            prior=loose[entry['id']].pop(0)
            for key in ('instance_id','fusion_locked'):
                if key in prior:entry[key]=prior[key]
    if fill:board=fill_empty_sockets(board)
    check_gem_inventory(board,state)
    if not physical_legal(board):raise ValueError('Illegal cheap inventory placement')
    if adopt:env.adopt_layout(board);return env.inventory_state()
    return board


def greedy_fusion(board,groups,*,seed=1,seconds=.025):
    """Bounded geometric search. Failure is unassessed, never a proof of no solution."""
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
    bags=[e for e in board['items'] if cat.spec_of(e['id']).is_bag];coverage=0;bagmap={uid(e):e for e in bags}
    for e in bags:coverage|=item_occ_mask(cat.spec_of(e['id']),*e['at'],e.get('r',0))
    choices={};adj={}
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
    def dfs(index,occupied):
        nonlocal steps
        if index==len(required):return True
        if time.monotonic()>=deadline or steps>10000:return False
        u=required[index];bag=cat.spec_of(rows[u]['id']).is_bag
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
                if dfs(index+1,occupied if bag else occupied|p.occ_mask):return True
                del chosen[u]
        return False
    if not dfs(0,0):return None
    selected=[];used=0
    for u,p in chosen.items():
        if not cat.spec_of(rows[u]['id']).is_bag:selected.append(dict(rows[u],at=[p.r,p.c],r=p.rot_deg));used|=p.occ_mask
    pending=[];stored_bags=[]
    for e in board['items']+board.get('storage',[]):
        if uid(e) in required:continue
        if cat.spec_of(e['id']).is_bag:
            if uid(e) not in bagmap:stored_bags.append(strip_for_entry(e,keep_placement=False))
        else:pending.append(strip_for_entry(e,keep_placement=False))
    placed,stored,_=pack_remaining_items(bags,coverage,selected,used,pending,random.Random(seed),noise=.1)
    result=dict(board,items=bags+placed,storage=stored_bags+stored)
    check_gem_inventory(result,board)
    return result if physical_legal(result) and satisfied(result,groups) else None


def complete_intents(env,board=None):
    """Enumerate original formulas from owned physical instances, including sockets."""
    from backpack_v2.purchase_potential import recipe_metrics
    _,_,recipes=recipe_metrics(board or env.inventory_state());out=[];seen=set()
    def token_uid(token):
        if token['entry'] is not None:return uid(token['entry'])
        if token.get('host') is not None:return f"gem:{(uid(token['host']),token['slot'],token['key'])}"
    for recipe,matched in recipes:
        ids=[token_uid(t) for t in matched]
        if any(u is None for u in ids) or len(set(ids))!=len(ids):continue
        group=dict(center_uid=ids[0],ingredient_uids=ids[1:]);key=(ids[0],tuple(sorted(ids[1:])))
        if key in seen:continue
        seen.add(key);out.append((group,recipe))
    return out


def coarse_product(board,groups,formulas,seed):
    """Static recipe projection for surrogate ranking ONLY.

Consume flags and socket limits come from original data. Shop callbacks and
persistent crafted effects are intentionally left to the exact shortlisted
preview; this projected inventory can never be committed or run as a battle.
"""
    from types import SimpleNamespace
    from backpack_v2.gems import gem_id,socket_catalog
    result=deepcopy(board);gem_ids,capacities=socket_catalog();serial=0
    def stock():return {uid(e):e for e in result['items']+result.get('storage',[])}
    def locate(token):
        rows=stock()
        if token in rows:return rows[token],None
        for host in rows.values():
            for i,g in enumerate(host.get('gems',[])):
                if gem_id(g) and token==f"gem:{(uid(host),i,gem_id(g))}":return host,i
        raise ValueError('Projected fusion instance missing')
    def remove(entry,slot):
        if slot is not None:entry['gems'][slot]=None;return
        for key in ('items','storage'):
            if entry in result[key]:result[key].remove(entry);return
    def loose(key):
        nonlocal serial
        serial+=1;result['storage'].append(dict(id=key,gems=[],instance_id=f'coarse-gem:{serial}',fusion_locked=True))
    for group,formula in zip(groups,formulas):
        center,slot=locate(group['center_uid']);fused=formula['fused'];transfer=[];where=center.get('at');rotation=center.get('r',0)
        participants=[(center,slot)]+[locate(u) for u in group['ingredient_uids']]
        # Ingredients in a host must be detached before collecting its remaining gems.
        for (entry,index),part in zip(participants[1:],formula['parts'][1:]):
            if part.get('catalyst'):
                if index is not None and entry is center and slot is None:
                    loose(gem_id(entry['gems'][index]));remove(entry,index)
                continue
            if index is not None:remove(entry,index)
        for (entry,index),part in zip(participants,formula['parts']):
            if part.get('catalyst'):continue
            if index is None:
                if entry['id'] not in gem_ids:transfer.extend(gem_id(g) for g in entry.get('gems',[]) if gem_id(g))
                remove(entry,None)
        if slot is not None:
            center['gems'][slot]=fused
        else:
            limit=0 if get_catalog().spec_of(fused).is_bag else capacities.get(fused,0)
            made=dict(id=fused,gems=transfer[:limit],instance_id=f'coarse-product:{group["center_uid"]}',fusion_locked=True)
            if fused not in gem_ids:made['crafted']=True
            for g in transfer[limit:]:loose(g)
            if where is not None and not get_catalog().spec_of(fused).is_bag:made.update(at=list(where),r=rotation)
            result['storage'].append(made)
    proxy=SimpleNamespace(inventory_state=lambda:result)
    return cheap_place(proxy,seed)


def coarse_actions(env,actions,seed,sale_prices):
    """Static visible transaction projection, used ONLY to rank the shortlist.

Exact original purchase/sale callbacks and random gifts execute on separate
copies for the selected actions. This projection never reaches the real env.
"""
    from dataclasses import replace
    from backpack_v2.purchase_recipe_preview import clone_env
    child=clone_env(env,seed)
    child.active_fusions=[];child.gem_fusion_locks={}
    for e in child.items+child.storage:e['fusion_locked']=True
    for action in actions:
        if action['type']=='buy':
            slot=action['slot'];offer=child.offers[slot]
            if offer is None or offer.price>child.progress.gold:raise ValueError('Static purchase is not affordable')
            item=deepcopy(offer.data) if offer.data is not None else child._entry(offer.item)
            item.pop('at',None);item.pop('r',None);item['fusion_locked']=True
            child.progress=replace(child.progress,gold=child.progress.gold-offer.price);child.offers[slot]=None;child.storage.append(item)
        elif action['type']=='sell':
            if action['location']!='storage':raise ValueError('Coarse selling only supports idle inventory')
            item=child.storage.pop(action['index']);price=sale_prices.get(uid(item),int(child.catalog.items[item['id']].price)//2)
            child.progress=replace(child.progress,gold=child.progress.gold+price)
            for gem in item.get('gems',[]):
                if gem_id(gem):child.storage.append(child._entry(gem_id(gem)))
        else:raise ValueError('Unsupported static transaction projection')
    return child
