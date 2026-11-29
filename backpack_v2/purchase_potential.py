"""Data-derived recipe/economy/resource features; no item or build rules."""
import ast
from collections import Counter
from functools import lru_cache
import math

from backpack_v2.shop_runtime import ShopRuntime,Descriptor
from backpack_v2.shop_scripts import compiled_scripts
from backpack_v2.resource_profiles import number,socket_profile
from backpack_v2.combat_diagnostics import load_profiles
from backpack_v2.gems import socket_catalog,gem_id
from backpack_v2.semantics import get_catalog
from backpack_v2.shop_catalog import shop_catalog


@lru_cache(maxsize=1)
def tables():
    from backpack_v2.live_shop import LiveShopEnv
    env=LiveShopEnv(seed=0);rt=ShopRuntime(env);recipes=[];income={}
    registry,_,outputs=compiled_scripts()
    with rt.active():
        for desc in rt.book.descriptorList:
            for recipe in desc.recipes:
                recipes.append(dict(base=desc.key,parts=[dict(key=desc.key,catalyst=False)]+[
                    dict(key=i.key if isinstance(i,Descriptor) else None,type=None if isinstance(i,Descriptor) else int(i),catalyst=bool(c))
                    for i,c in zip(recipe.ingredients,recipe.catalyst)],fused=recipe.fusedItem.key))
            if not desc.isReleased():continue
            obj=rt.item(env._entry(desc.key))
            cls=type(obj);amount=0.
            # Only unconditional, statically resolved original shop gold calls
            # count as static income. Conditional/random gifts are not invented.
            for parent in cls.__mro__:
                if 'onShopEntered' not in parent.__dict__:continue
                code=outputs.get(getattr(parent,'resource_path',''))
                if code:
                    tree=ast.parse(code)
                    fn=next((n for c in tree.body if isinstance(c,ast.ClassDef) for n in c.body
                             if isinstance(n,ast.FunctionDef) and n.name=='onShopEntered'),None)
                    if fn:
                        values={k:v for k,v in vars(obj).items() if isinstance(v,(float,int))}
                        for statement in fn.body:
                            if isinstance(statement,ast.Expr) and isinstance(statement.value,ast.Call):
                                call=statement.value
                                if isinstance(call.func,ast.Attribute) and call.func.attr=='giveGold' and call.args:
                                    value=number(call.args[0],values,desc.data)
                                    if value is not None:amount+=max(0,float(value))
                break
            income[desc.key]=amount
    return dict(recipes=recipes,income=income,resources=load_profiles())


def tokens(board):
    runtime=shop_catalog().runtime;rows=[]
    for e in board['items']+board.get('storage',[]):
        rows.append(dict(key=e['id'],entry=e,host=None,types=set(runtime['items'][e['id']]['descr']['types'])))
        for i,value in enumerate(e.get('gems',[])):
            key=gem_id(value)
            if key:rows.append(dict(key=key,entry=None,host=e,slot=i,types=set(runtime['items'][key]['descr']['types'])))
    for key in board.get('gem_pool',[]):
        rows.append(dict(key=key,entry=None,host=None,types=set(runtime['items'][key]['descr']['types'])))
    return rows


def match_recipe(recipe,stock):
    """Maximum bipartite matching, respecting duplicate physical ingredients."""
    owners={}
    def assign(part,seen):
        req=recipe['parts'][part]
        for j,token in enumerate(stock):
            fits=token['key']==req['key'] if req.get('key') else req['type'] in token['types']
            if not fits or j in seen:continue
            seen.add(j)
            if j not in owners or assign(owners[j],seen):owners[j]=part;return True
        return False
    # Exact requirements go first; augmentation still allows type alternatives.
    for i in sorted(range(len(recipe['parts'])),key=lambda i:not bool(recipe['parts'][i].get('key'))):assign(i,set())
    return {p:j for j,p in owners.items()}


def recipe_metrics(board):
    stock=tokens(board);potential=ready=0.;completed=[]
    for recipe in tables()['recipes']:
        matches=match_recipe(recipe,stock);n=len(recipe['parts']);missing=n-len(matches)
        if len(matches)>=2:potential+=(len(matches)/n)**2/(1+missing)
        if not missing:
            ready+=1;completed.append((recipe,[stock[matches[i]] for i in range(n)]))
    return potential,ready,completed


def economy(board):
    return sum(tables()['income'].get(e['id'],0.) for e in board['items'])


def bag_space(board):
    cat=get_catalog()
    return min(63,sum(len(cat.spec_of(e['id']).occ_cells[0]) for e in board['items']+board.get('storage',[]) if cat.spec_of(e['id']).is_bag))/63


def resource_pressure(logs):
    from statistics import median
    values=[]
    for log in logs:
        pressure={}
        for group in log['cost_groups']:
            if group['target']!='self':continue
            for r,v in group['shortage_seconds'].items():
                pressure[r]=max(pressure.get(r,0),v/max(.01,log['observed_s']))
        values.append(pressure)
    return {r:median(v.get(r,0) for v in values) for r in set().union(*values)} if values else {}


def complement(board,pressure):
    table=tables()['resources'];supply=set();sockets=0.;_,counts=socket_catalog()
    active=board['items'];gems=[];empty_slots=[]
    def effects(gem,host):
        return socket_profile(table,gem,host['id'])['effects']
    def utility(rows,host):
        result=0.
        for row in rows:
            effect=row['effect'];amount=effect.get('amount',{})
            base=amount.get('base_value');effective=row.get('effective_base_value')
            if base is None or base==0:
                base=amount.get('base_coefficient');effective=row.get('effective_base_coefficient')
            scale=max(0,effective/base) if base and effective is not None else 1.
            if effect['operation']=='Produce' and effect['target']=='self':
                result+=scale*pressure.get(effect['resource'],0.)
            elif effect['operation']=='Modify' and effect['resource'] in ('speed','damage_bonus','damage_factor'):
                result+=scale*float(get_catalog().spec_of(host['id']).has_cooldown)
        return result
    for e in active+board.get('storage',[]):
        profile=table['items'][e['id']]
        if profile['is_gem']:gems.append(e['id'])
        if e in active:
            context='loose' if profile['is_gem'] else 'equipped'
            supply.update(row['resource'] for row in profile['effects']
                if row['operation']=='Produce' and row['target']=='self' and row['context']==context)
            for value in e.get('gems',[]):
                key=gem_id(value)
                if key:
                    rows=effects(key,e)
                    supply.update(row['effect']['resource'] for row in rows
                                  if row['effect']['operation']=='Produce' and row['effect']['target']=='self')
                    sockets+=utility(rows,e)
        else:
            gems.extend(gem_id(value) for value in e.get('gems',[]) if gem_id(value))
    gems.extend(board.get('gem_pool',[]))
    for host in active:
        empty=counts.get(host['id'],0)-sum(bool(gem_id(g)) for g in host.get('gems',[]))
        empty_slots.extend([host]*max(0,empty))
    # A conservative matching potential: one physical loose gem and one empty
    # socket can contribute at most once. Existing socket benefits are retained.
    edges=sorted(((utility(effects(gem,host),host),i,j) for i,gem in enumerate(gems)
                  for j,host in enumerate(empty_slots)),reverse=True)
    used_gems=set();used_slots=set()
    for value,i,j in edges:
        if value>0 and i not in used_gems and j not in used_slots:
            sockets+=value;used_gems.add(i);used_slots.add(j)
    return sum(pressure.get(r,0) for r in supply),sockets
