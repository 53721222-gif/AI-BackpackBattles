"""Equivalent v2 feature channel: cache immutable source graphs, not decisions."""
from contextlib import contextmanager
from copy import copy,deepcopy
import random,pickle
from backpack_v2.live_shop import LiveShopEnv

class EphemeralProbe(LiveShopEnv):
    def sell(self,*args,**kwargs):
        # This child is discarded on any failure; no parent state is shared.
        # Execute the same original sale, without a second rollback snapshot.
        return LiveShopEnv.sell.__wrapped__(self,*args,**kwargs)

def trusted_copy(value):return pickle.loads(pickle.dumps(value,protocol=5))
from backpack_v2 import shop_runtime as runtime
from backpack_v2.buy_ppo_features import FeatureBuilderV2

_OriginalBook=runtime.BookBinding
_TEMPLATES={}

def _shell(cls):return object.__new__(cls)
def _state(obj,values):obj.__dict__.update(values)

def _pickle_book(source):
    # Process-local trusted serialization: immutable source dictionaries are
    # external references; every mutable descriptor/recipe is rebuilt per probe.
    import pickle,io
    shared=[];indices={}
    for d in source.descriptorList:
        for value in (d.raw,d.data,d.info):
            if id(value) not in indices:indices[id(value)]=len(shared);shared.append(value)
    class Writer(pickle.Pickler):
        def persistent_id(self,value):
            if value is source.rt:return ('runtime',0)
            if id(value) in indices:return ('static',indices[id(value)])
            return None
        def reducer_override(self,value):
            if not isinstance(value,type) and hasattr(type(value),'__dict__') and type(value).__module__.startswith('backpack_v2.shop_') and hasattr(value,'__dict__'):
                return (_shell,(type(value),),value.__dict__,None,None,_state)
            return NotImplemented
    buffer=io.BytesIO();Writer(buffer,protocol=5).dump(source.__dict__)
    return buffer.getvalue(),shared

def compile_book(source):
    from backpack_v2.buy_ppo_fast_graph import compile_copy
    try:return compile_copy(source)
    except TypeError:return _pickle_book(source)

def restore_book(template,rt):
    import pickle,io
    if callable(template):return template(rt)
    data,shared=template
    class Reader(pickle.Unpickler):
        def persistent_load(self,key):return rt if key[0]=='runtime' else shared[key[1]]
    return Reader(io.BytesIO(data)).load()

class CachedBook(_OriginalBook):
    def __init__(self,rt):
        key=id(rt.env.catalog)
        if key not in _TEMPLATES:
            _OriginalBook.__init__(self,rt);_TEMPLATES[key]=compile_book(self)
        else:
            self.__dict__=restore_book(_TEMPLATES[key],rt);self.rt=rt;rt.book=self
            self.itemCounter={self.items[k]:v for k,v in getattr(rt.env,'counted_items',{}).items()}

def probe_clone(env,seed=None):
    child=copy(env)
    if type(env) is LiveShopEnv:child.__class__=EphemeralProbe
    # These two lists are append-only audit output, not economic state. A
    # hypothetical sale does not need past messages, and cannot alter its parent.
    child.__dict__={k:([] if k in ('ledger','combat_log') else v if k in ('catalog','rules') else trusted_copy(v)) for k,v in env.__dict__.items()}
    if seed is not None:child.rng=random.Random(seed)
    return child

@contextmanager
def fast_feature_scope():
    prepare_original_predicates()
    prepare_layout_identity()
    bind_available_cache()
    from backpack_v2 import purchase_recipe_preview as preview,buy_ppo_geometry as geometry,buy_ppo_features as original_features
    from backpack_v2.buy_ppo_fast_recipes import match_recipe as fast_match
    from backpack_v2.buy_ppo_fast_geometry import bag_subset_cached,insert_owned_cached,joint_seed_cached
    from backpack_v2 import buy_ppo_v2_actions as budget_module
    old_key=budget_module.stock_key;budget_module.stock_key=direct_stock_key
    old_inventory=LiveShopEnv.inventory_state;LiveShopEnv.inventory_state=inventory_snapshot
    old_match=original_features.match_recipe;original_features.match_recipe=fast_match
    old_cells=runtime.InventoryBinding.getItemsInCells;runtime.InventoryBinding.getItemsInCells=indexed_items_in_cells
    old_subset=geometry._bag_subset;old_insert=geometry.insert_owned;geometry._bag_subset=bag_subset_cached;geometry.insert_owned=insert_owned_cached
    original_book=runtime.BookBinding;original_clone=preview.clone_env
    old_joint=FastFeatureBuilder._observe_fast.__globals__["greedy_fusion"];FastFeatureBuilder._observe_fast.__globals__["greedy_fusion"]=joint_seed_cached
    runtime.BookBinding=CachedBook;preview.clone_env=probe_clone
    try:yield
    finally:LiveShopEnv.inventory_state=old_inventory;budget_module.stock_key=old_key;original_features.match_recipe=old_match;runtime.InventoryBinding.getItemsInCells=old_cells;runtime.BookBinding=original_book;preview.clone_env=original_clone;geometry._bag_subset=old_subset;geometry.insert_owned=old_insert;FastFeatureBuilder._observe_fast.__globals__["greedy_fusion"]=old_joint

class FastFeatureBuilder(FeatureBuilderV2):
    def _scores(self,boards):
        import torch
        # These are frozen placement estimates used as numeric input only.
        # The buying PPO graph is constructed separately after observation.
        with torch.no_grad():return super()._scores(boards)
    def _inventory(self,env):
        cached=getattr(self,'_cycle_inventory',None)
        if cached is not None:return cached
        result=super()._inventory(env)
        self._cycle_inventory=result
        return result
    def observe_v2(self,env,ledger):
        self._cycle_inventory=None
        try:
            with fast_feature_scope():return super().observe_v2(env,ledger)
        finally:self._cycle_inventory=None

_OriginalAdoptLayout=LiveShopEnv.adopt_layout
_identity_prepared=False
def prepare_layout_identity():
    """Reserve explicit instance identities before matching anonymous gems.

    The original adapter's name fallback could claim an already explicitly
    mapped gem a second time. Only that aliasing case changes; item quantities,
    layout, lock intent and recipe matching are otherwise the original code.
    """
    global _identity_prepared
    if _identity_prepared:return
    import inspect,textwrap
    from backpack_v2 import live_shop
    source=textwrap.dedent(inspect.getsource(_OriginalAdoptLayout))
    line="gems={k:[e for e in self.items+self.storage if e['id']==k] for k in socket_catalog()[0]}"
    assert source.count(line)==1
    replacement="reserved={e.get('instance_id') for e in board['items']+board.get('storage',[]) if e.get('instance_id') in old}\n    gems={k:[e for e in self.items+self.storage if e['id']==k and e.get('instance_id') not in reserved] for k in socket_catalog()[0]}"
    source=source.replace(line,replacement)
    returned="return dict(deepcopy(entry),_shop_uid=uid,fusion_locked=(prior or {}).get('fusion_locked',True))"
    assert source.count(returned)==1
    source=source.replace(returned,"result=dict(deepcopy(entry),_shop_uid=uid,fusion_locked=(prior or {}).get('fusion_locked',True))\n        if 'instance_id' in result:result['instance_id']=uid\n        return result")
    # Free gems may acquire a stale public ID in a placement candidate. The
    # owned runtime identity remains authoritative, including its script data;
    # do not expose a different ID to the next recipe action enumerator.
    namespace=dict(vars(live_shop));exec(compile(source,__file__,'exec'),namespace)
    LiveShopEnv.adopt_layout=namespace['adopt_layout'];_identity_prepared=True

# Resolve the original method implementation, rather than naming exceptions.
_PRICE={}
class PriceRuntime:
    def __init__(self,env):self.env=env;self.real=None
    @contextmanager
    def active(self):yield
    def item(self,entry):
        from types import SimpleNamespace
        from pathlib import Path
        from backpack_v2.shop_catalog import ROOT
        from backpack_v2.shop_scripts import compiled_scripts
        import math
        key=(id(self.env.catalog),entry['id'])
        if key not in _PRICE:
            path=self.env.catalog.items[entry['id']].script.replace('res://gd_core_items/','res://Items/')
            cls=runtime.ScriptItem if not (ROOT/'oracle'/path.removeprefix('res://')).exists() else compiled_scripts()[0].C(path)
            fn=cls.getSellPrice
            if set(fn.__code__.co_names)<= {'descriptor','getSellPrice'}:
                descriptor=SimpleNamespace(getSellPrice=lambda:math.ceil(self.env.catalog.items[entry['id']].price*.5))
                _PRICE[key]=fn(SimpleNamespace(descriptor=descriptor))
            else:_PRICE[key]=None
        value=_PRICE[key]
        if value is not None:return SimpleNamespace(getSellPrice=lambda:value)
        # Unrecognized/stateful original pricing remains a full original call.
        if self.real is None:self.real=runtime.ShopRuntime(probe_clone(self.env))
        def original_price():
            with self.real.active():return self.real.item(deepcopy(entry)).getSellPrice()
        return SimpleNamespace(getSellPrice=original_price)

def _original_with_fast_pricing():
    import inspect,textwrap
    from backpack_v2 import buy_ppo_features as original
    source=textwrap.dedent(inspect.getsource(original.FeatureBuilder.observe))
    assert 'price_env=clone_env(env);rt=ShopRuntime(price_env)' in source
    source=source.replace('price_env=clone_env(env);rt=ShopRuntime(price_env)','price_env=env;rt=ShopRuntime(price_env)')
    source=source.replace('after=match_recipe(recipe,stock+[token])','after=match_appended(recipe,stock,token)')
    source=source.replace('x=[*vector,*own,*cost,*[float(extra.get(k,0.)) for k in EXTRA_NAMES]]','x=np.concatenate((vector,own,cost,np.fromiter((float(extra.get(k,0.)) for k in EXTRA_NAMES),dtype=np.float32,count=len(EXTRA_NAMES))))')
    from backpack_v2.buy_ppo_fast_recipes import match_recipe,appended
    namespace=dict(vars(original));namespace.update(ShopRuntime=PriceRuntime,match_recipe=match_recipe,match_appended=appended)
    exec(compile(source,__file__,'exec'),namespace)
    return namespace['observe']

FastFeatureBuilder._observe_fast=_original_with_fast_pricing()

def _base_fast(self,env):
    import pickle,hashlib
    from backpack_v2.buy_ppo_features import KINDS,ITEM_DIM,EXTRA_NAMES
    snapshot=env.observe()
    for offer in snapshot['offers']:
        if offer:offer.pop('locked',None)
    key=hashlib.sha256(pickle.dumps((snapshot,env.rng.getstate(),env.script_data,self.last,self.last_shortage.tolist(),self.contribution),protocol=5)).digest()
    cached=getattr(self,'_observation_cache',None)
    if cached is None or cached[0]!=key:
        base=self._observe_fast(env,0,1,());self._observation_cache=(key,deepcopy(base));self.last_cache_hit=False
        return base
    base=deepcopy(cached[1]);column=len(KINDS)+2*ITEM_DIM+EXTRA_NAMES.index('locked')
    for i,action in enumerate(base.actions):
        if action['type'] in ('buy','lock'):
            locked=env.offers[action['slot']].locked;base.candidates[i,column]=float(locked)
            if action['type']=='lock':
                action['locked']=not locked;base.candidates[i,:len(KINDS)]=0;base.candidates[i,KINDS.index('shop_unlock' if locked else 'shop_lock')]=1
    self.last_cache_hit=True
    return base
FastFeatureBuilder._base_observation=_base_fast

_OriginalCells=runtime.InventoryBinding.getItemsInCells
def indexed_items_in_cells(self,cells):
    cells=list(cells)
    if not cells:return []
    if any(not hasattr(c,'x') or not hasattr(c,'y') for c in cells):return _OriginalCells(self,cells)
    items=self.getItems()
    signature=tuple((id(i.entry),i.entry['id'],tuple(i.entry.get('at',[0,0])),i.entry.get('r',0),i.isBag()) for i in items)
    cached=getattr(self,'_feature_cell_index',None)
    if cached is None or cached[0]!=signature:
        index={}
        for item in items:
            if not item.isBag():
                for c in item.occupiedCells:index.setdefault((c.x,c.y),[]).append(item)
        self._feature_cell_index=(signature,index)
    else:index=cached[1]
    found=[];seen=set()
    for cell in cells:
        for item in index.get((cell.x,cell.y),()):
            if id(item) not in seen:found.append(item);seen.add(id(item))
    return found

_OriginalInventory=LiveShopEnv.inventory_state
def inventory_snapshot(env):
    from backpack_v2.board_ops import strip_for_entry
    # Preserve original metadata generation; avoid deep-copying entries that
    # LiveShopEnv immediately discards and rebuilds with strip_for_entry.
    empty=copy(env);empty.items=[];empty.storage=[]
    state=_OriginalInventory(empty)
    state['items']=[strip_for_entry(e) for e in env.items]
    state['storage']=[strip_for_entry(e,keep_placement=False) for e in env.storage]
    return state

def direct_stock_key(env):
    from backpack_v2.purchase_policy import fingerprint
    from backpack_v2.fusion_protocol import uid
    from backpack_v2.gems import gem_id
    return fingerprint(sorted([((e.get('instance_id') or None),e['id'],tuple((i,gem_id(g)) for i,g in enumerate(e.get('gems',[])) if gem_id(g))) for e in env.items+env.storage],key=str))

_AVAILABILITY={}
def _populate_shop_items_cached(self):
    key=(id(self.rt.env.catalog),self.curShopClasses)
    if key not in _AVAILABILITY:
        groups=[[] for _ in range(6)]
        for name,descriptor in self.items.items():
            if descriptor.isShopItem() and self.isAvailableForClasses(descriptor):groups[descriptor.rarity].append(name)
        _AVAILABILITY[key]=groups
    for target,names in zip(self.curShopItems,_AVAILABILITY[key]):target.extend(self.items[name] for name in names)
CachedBook._populateShopItemsCached=_populate_shop_items_cached

from functools import lru_cache
@lru_cache(maxsize=1)
def bind_available_cache():
    from backpack_v2.shop_scripts import bind_original,original_function
    from backpack_v2.shop_catalog import ROOT
    source=original_function((ROOT/'oracle/Sheets/ItemBook.gd').read_text(),'updateClass')
    source=source[:source.index('\n\tfor itemName in items:')]+'\n\t_populateShopItemsCached()\n'
    bind_original(CachedBook,'Sheets/ItemBook.gd',('updateClass',),fragments={'updateClass':source})

@lru_cache(maxsize=1)
def prepare_original_predicates():
    """Bind missing Item predicates queried by original bag effects, by source.

    Original hasParam groups parameter variants using PARAM_DELIMITER.
    Derive those base keys from exported names, never invent parameter indices.
    """
    import re
    from backpack_v2.shop_scripts import bind_original,original_function
    from backpack_v2.shop_catalog import ROOT
    runtime.setup_bindings()
    if not hasattr(runtime.Descriptor,'hasParam'):
        delimiter=runtime.original_constant('Items/ItemDescriptor.gd','PARAM_DELIMITER')
        runtime.Descriptor.getNativeParamKeys=lambda self:{name.split(delimiter,1)[0] for name in self.data['namedParams']}
        source=original_function((ROOT/'oracle/Items/ItemDescriptor.gd').read_text(),'hasParam')
        bind_original(runtime.Descriptor,'Items/ItemDescriptor.gd',('hasParam',),fragments={'hasParam':source.replace('paramBases_inverted','getNativeParamKeys()')})
    queries=set()
    for path in (ROOT/'oracle/Items').rglob('*.gd'):
        source=path.read_text()
        match=re.search(r'^func canApplyEffect\((\w+)',source,re.M)
        if match:
            body=original_function(source,'canApplyEffect')
            queries.update(re.findall(r'\b'+re.escape(match[1])+r'\.(\w+)\(',body))
    base=(ROOT/'oracle/Items/Item.gd').read_text()
    missing=sorted(name for name in queries if not hasattr(runtime.ScriptItem,name) and re.search(r'^func '+re.escape(name)+r'\(',base,re.M))
    if missing:bind_original(runtime.ScriptItem,'Items/Item.gd',tuple(missing))
    return missing
