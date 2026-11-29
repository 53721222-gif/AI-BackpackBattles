"""Memoize construction of identical feature-preview CP models, not solutions."""
from functools import lru_cache
from copy import deepcopy
import inspect,textwrap
from backpack_v2 import shop_solver as original
from ortools.sat.python import cp_model

_source=textwrap.dedent(inspect.getsource(original._bag_subset))
_begin=_source.index('    model=cp_model.CpModel()')
_end=_source.index('solver=cp_model.CpSolver()',_begin)
# The original has construction and the solver on adjacent semicolon clauses.
_build=_source[_begin:_end].rstrip()
# Last line ends model.Maximize(...); before the solver statement.
_namespace=dict(vars(original));_namespace['cp_model']=cp_model
_code='def build(rows):\n    cat=get_catalog();table=get_placement_table()\n'+_build+'\n    return model,[options for entry,options in choices]\n'
exec(compile(_code,__file__,'exec'),_namespace)
_build_model=_namespace['build']

@lru_cache(maxsize=8)
def _model(key):
    rows=[dict(id=k,**(dict(at=list(at),r=r) if at is not None else {})) for k,at,r in key]
    return _build_model(rows)

def prepared(rows):
    key=tuple((e['id'],tuple(e['at']) if 'at' in e else None,e.get('r',0)) for e in rows)
    model,options=_model(key)
    return model,list(zip(rows,options))

# Preserve every source branch, objective coefficient, hint, solver setting,
# layout check and fallback; replace only identical CP-model construction.
_replacement='    model,choices=prepared(rows)\n    '
_namespace['prepared']=prepared
exec(compile(_source[:_begin]+_replacement+_source[_end:],__file__,'exec'),_namespace)
bag_subset_cached=_namespace['_bag_subset']

# The bag selection problem reads only the ordered bag entries and its time
# allowance. Non-bag purchases/sales cannot change that exact problem. The old
# whole-inventory feature cache already treats these seeded previews as stable;
# here we reuse the same preview at the narrower, unchanged bag layer.
_uncached=bag_subset_cached
from collections import OrderedDict
import pickle
_SELECTION=OrderedDict()
def bag_subset_cached(state,seconds):
    cat=original.get_catalog()
    active=[e for e in state['items'] if cat.spec_of(e['id']).is_bag]
    stored=[e for e in state.get('storage',[]) if cat.spec_of(e['id']).is_bag]
    if sum(len(cat.spec_of(e['id']).occ_cells[0]) for e in active+stored)<=63 and not stored:
        return _uncached(state,seconds)
    key=pickle.dumps((active,stored,seconds),protocol=5)
    if key not in _SELECTION:
        working,parked,previous=_uncached(state,seconds)
        _SELECTION[key]=(deepcopy([e for e in working['items'] if cat.spec_of(e['id']).is_bag]),deepcopy(parked),previous is working)
        if len(_SELECTION)>32:_SELECTION.popitem(last=False)
        return working,parked,previous
    _SELECTION.move_to_end(key);selected,parked,same_previous=deepcopy(_SELECTION[key])
    working=dict(state,items=[e for e in state['items'] if not cat.spec_of(e['id']).is_bag]+selected,
                 storage=[e for e in state.get('storage',[]) if not cat.spec_of(e['id']).is_bag])
    if same_previous:return working,parked,working
    seed=dict(working,items=list(selected),storage=list(working['storage']))
    for entry in state['items']:
        if cat.spec_of(entry['id']).is_bag:continue
        if original.is_valid_layout_fast(seed['items']+[entry],[]):seed['items'].append(entry)
        else:seed['storage'].append(original.strip_for_entry(entry,keep_placement=False))
    return working,parked,seed

# Pure geometry order/adjacency tables: no candidate is added or removed.
from backpack_v2 import buy_ppo_geometry as geometry
@lru_cache(maxsize=2048)
def ordered_owned(spec_idx,row,col,rotation):
    return tuple(sorted(original.get_placement_table().get(spec_idx),key=lambda p:(abs(p.r-row)+abs(p.c-col),p.rot_deg!=rotation)))

@lru_cache(maxsize=4096)
def ordered_joint(spec_idx,coverage,at,rotation,is_bag):
    poses=original.get_placement_table().get(spec_idx)
    if is_bag:poses=[p for p in poses if [p.r,p.c]==list(at) and p.rot_deg==rotation]
    else:poses=[p for p in poses if p.occ_mask&coverage==p.occ_mask]
    row,col=at if at is not None else (3,4)
    return tuple(sorted(poses,key=lambda p:([p.r,p.c]!=(list(at) if at is not None else None) or p.rot_deg!=rotation,abs(p.r-row)+abs(p.c-col))))

cached_neighbors=lru_cache(maxsize=8192)(geometry.neighbors)
_ns=dict(vars(geometry));_ns.update(ordered_owned=ordered_owned,ordered_joint=ordered_joint,neighbors=cached_neighbors)
_insert=textwrap.dedent(inspect.getsource(geometry.insert_owned))
_before="poses=sorted(table.get(spec.idx),key=lambda p:(abs(p.r-anchor[0])+abs(p.c-anchor[1]),p.rot_deg!=e.get('r',0)))"
assert _before in _insert
_insert=_insert.replace(_before,"poses=ordered_owned(spec.idx,anchor[0],anchor[1],e.get('r',0))")
exec(compile(_insert,__file__,'exec'),_ns);insert_owned_cached=_ns['insert_owned']
_joint=textwrap.dedent(inspect.getsource(geometry.joint_seed))
_before="poses.sort(key=lambda p:([p.r,p.c]!=e.get('at') or p.rot_deg!=e.get('r',0),abs(p.r-anchor[0])+abs(p.c-anchor[1])))"
assert _before in _joint
_joint=_joint.replace(_before,"poses=ordered_joint(spec.idx,coverage,tuple(e['at']) if 'at' in e else None,e.get('r',0),spec.is_bag)")
exec(compile(_joint,__file__,'exec'),_ns);joint_seed_cached=_ns['joint_seed']
