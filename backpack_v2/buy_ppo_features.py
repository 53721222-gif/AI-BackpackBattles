"""Original-data features and legal instance actions. No item-ID embeddings."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace
import math,time
import numpy as np
from backpack_v2.semantics import get_catalog,D_ITEM_CONT,D_ITEM_CAT
from backpack_v2.purchase_potential import tables,tokens,match_recipe
from backpack_v2.buy_ppo_geometry import incremental_seed as cheap_place,joint_seed as greedy_fusion
from backpack_v2.fusion_constraints import bodies,satisfied
from backpack_v2.fusion_protocol import uid
from backpack_v2.persistent_effects import resolve_board
from backpack_v2.resource_profiles import RESOURCES
from backpack_v2.gems import gem_id
from backpack_v2.shop_runtime import ShopRuntime
from backpack_v2.purchase_policy import fingerprint

KINDS=('buy','shop_lock','shop_unlock','sell','reroll','fusion_on','fusion_off','end')
BASE_DIM=D_ITEM_CONT+D_ITEM_CAT # broad physical/type properties only; no named-item roles
ITEM_DIM=BASE_DIM+2*len(RESOURCES)+1
EXTRA_NAMES=('price','discount','storage','locked','recipe2_progress','recipe3_progress','completes2','completes3',
 'resource_complement','surrogate_delta','last_damage','last_healing','last_activations','fusion_parts','catalysts','active_fusion','fits_inventory')
ACTION_DIM=len(KINDS)+2*ITEM_DIM+len(EXTRA_NAMES)
GLOBAL_BASE=('round','wins','hearts','gold','decision','free_cells','surrogate','active_count','stored_count',
 'inventory_dps','stamina_demand','static_income','empty_sockets','ready2','ready3','has_log','last_win','last_duration','stamina_failure')
GLOBAL_DIM=len(GLOBAL_BASE)+3*len(RESOURCES)


@dataclass
class Observation:
    global_state: np.ndarray
    candidates: np.ndarray
    mask: np.ndarray
    actions: list
    key: str
    build_s: float


def group_key(g):return (g['center_uid'],tuple(sorted(g['ingredient_uids'])))


class FeatureBuilder:
    def __init__(self,ctx):
        self.ctx=ctx;self.cat=get_catalog();self.table=tables();self.recipes=self.table['recipes'];self.item={};self.cache={}
        for spec in self.cat.specs:
            prod=np.zeros(len(RESOURCES));cons=np.zeros(len(RESOURCES))
            for effect in self.table['resources']['items'][spec.key]['effects']:
                if effect['resource'] not in RESOURCES:continue
                i=RESOURCES.index(effect['resource'])
                if effect['operation']=='Produce' and effect['target']=='self':prod[i]=1.
                if effect['operation']=='Consume' and effect['target']=='self':cons[i]=1.
            self.item[spec.key]=np.asarray([*spec.feat[:BASE_DIM],*prod,*cons,self.table['income'].get(spec.key,0.)/5],dtype=np.float32)
        self.last_shortage=np.zeros(len(RESOURCES));self.last_resources=np.zeros(len(RESOURCES));self.contribution={};self.last={}
    def _scores(self,boards):
        from backpack_v2.lns import score_boards_batch
        return score_boards_batch(boards[0],boards,self.cat,self.ctx.surrogate,self.ctx.surr_device)[0]
    def update_log(self,board,stats,won):
        from backpack_v2.board_ops import assemble_for_sim
        self.last_shortage=np.zeros(len(RESOURCES));observed=max(.01,stats['observed_s'])
        for group in stats['cost_groups']:
            if group['target']=='self':
                for resource,seconds in group['shortage_seconds'].items():self.last_shortage[RESOURCES.index(resource)]=max(self.last_shortage[RESOURCES.index(resource)],seconds/observed)
        final=stats['resources']['self']['final_resources'];self.last_resources=np.asarray([math.tanh(final.get(r,0)/20) for r in RESOURCES])
        entries=assemble_for_sim(board)['items'];self.contribution={uid(e):row for e,row in zip(entries,stats['items'])}
        self.final_stats=stats
        self.last=dict(won=won,duration=stats['observed_s'],stamina=sum(r['stamina_failure_seconds'] for r in stats['items'])/max(1,len(stats['items'])))
    def _inventory(self,env):
        state=resolve_board(env.inventory_state());key=fingerprint([state,[(o.item,o.price,o.data.get('_shop_uid') if o.data else None) if o else None for o in env.offers]])
        if key in self.cache:return self.cache[key]
        # Geometric feature previews only. No native combat or original transaction.
        try:base=cheap_place(SimpleNamespace(inventory_state=lambda:state),1,fill=False)
        except ValueError:base=state
        stock=tokens(state);matches=[match_recipe(r,stock) for r in self.recipes]
        ready=[]
        for recipe,match in zip(self.recipes,matches):
            if len(match)!=len(recipe['parts']):continue
            selected=[stock[match[i]] for i in range(len(recipe['parts']))];ids=[]
            for token in selected:
                e=token['entry'];host=token.get('host')
                ids.append(uid(e) if e is not None else f"gem:{(uid(host),token['slot'],token['key'])}" if host else None)
            if all(ids) and len(ids)==len(set(ids)):ready.append((dict(center_uid=ids[0],ingredient_uids=ids[1:]),recipe))
        projections=[base];buy_boards={}
        for i,offer in enumerate(env.offers):
            if not offer:continue
            from backpack_v2.board_ops import strip_for_entry
            entry=strip_for_entry(offer.data,keep_placement=False) if offer.data else dict(id=offer.item,gems=[],instance_id=f'offer:{i}',fusion_locked=True)
            projected=dict(state,items=list(state['items']),storage=list(state.get('storage',[]))+[entry])
            try:b=cheap_place(SimpleNamespace(inventory_state=lambda:projected),1,fill=False)
            except ValueError:continue
            buy_boards[i]=len(projections);projections.append(b)
        values=self._scores([resolve_board(b) for b in projections]);score=float(values[0]);buy_delta={i:float(values[index])-score for i,index in buy_boards.items()}
        data=dict(state=state,board=base,stock=stock,matches=matches,ready=ready,score=score,buy_delta=buy_delta)
        if len(self.cache)>64:self.cache.clear()
        self.cache[key]=data;return data
    def observe(self,env,step,max_actions,touched=()):
        start=time.monotonic();info=self._inventory(env);state=info['state'];board=info['board'];stock=info['stock'];matches=info['matches'];actions=[];vectors=[];legal=[]
        zero=np.zeros(ITEM_DIM,dtype=np.float32);supply=np.zeros(len(RESOURCES));demand=np.zeros(len(RESOURCES));empty=0;bag_mask=0;occupied=0
        from backpack_v2.board_ops import item_occ_mask
        for e in state['items']:
            spec=self.cat.spec_of(e['id']);mask=item_occ_mask(spec,*e['at'],e.get('r',0))
            if spec.is_bag:bag_mask|=mask
            else:occupied|=mask
            supply+=self.item[e['id']][BASE_DIM:BASE_DIM+len(RESOURCES)];demand+=self.item[e['id']][BASE_DIM+len(RESOURCES):BASE_DIM+2*len(RESOURCES)]
            empty+=max(0,spec.sockets-sum(bool(gem_id(g)) for g in e.get('gems',[])))
        ready2=sum(len(r['parts'])==2 for g,r in info['ready']);ready3=sum(len(r['parts'])>=3 for g,r in info['ready'])
        g=np.asarray([env.progress.round/18,env.progress.wins/18,env.progress.hearts/5,env.progress.gold/(20+env.progress.gold),step/max_actions,
           (bag_mask&~occupied).bit_count()/63,math.tanh(info['score']/5),len(state['items'])/64,len(state.get('storage',[]))/64,
           math.tanh(sum(self.cat.spec_of(e['id']).dps for e in state['items'])/20),math.tanh(sum(self.cat.spec_of(e['id']).sps for e in state['items'])/5),
           sum(self.table['income'].get(e['id'],0) for e in state['items'])/10,empty/20,ready2/8,ready3/8,float(bool(self.last)),float(self.last.get('won',False)),self.last.get('duration',0)/60,self.last.get('stamina',0)/15,
           *np.tanh(supply/5),*np.tanh(demand/5),*self.last_shortage],dtype=np.float32)
        assert len(g)==GLOBAL_DIM
        def add(action,kind,item=None,spent=None,valid=True,**extra):
            vector=np.zeros(len(KINDS),dtype=np.float32);vector[KINDS.index(kind)]=1
            own=self.item[item] if item else zero;cost=spent if spent is not None else zero
            extra.setdefault('resource_complement',float(np.dot(own[BASE_DIM:BASE_DIM+len(RESOURCES)],self.last_shortage))/len(RESOURCES))
            x=[*vector,*own,*cost,*[float(extra.get(k,0.)) for k in EXTRA_NAMES]]
            actions.append(action);vectors.append(x);legal.append(bool(valid and (step<max_actions or kind=='end')))
        add(dict(type='end'),'end')
        runtime=env.catalog.runtime
        for i,offer in enumerate(env.offers):
            if not offer:continue
            key=offer.item;token=dict(key=key,types=set(runtime['items'][key]['descr']['types']));progress2=progress3=complete2=complete3=0.
            for recipe,matched in zip(self.recipes,matches):
                if not any(part.get('key')==key or part.get('key') is None and part['type'] in token['types'] for part in recipe['parts']):continue
                after=match_recipe(recipe,stock+[token]);delta=(len(after)-len(matched))/len(recipe['parts'])
                if len(recipe['parts'])==2:progress2+=delta;complete2+=len(after)==2 and len(matched)<2
                else:progress3+=delta;complete3+=len(after)==len(recipe['parts']) and len(matched)<len(recipe['parts'])
            extra=dict(price=offer.price/(20+env.progress.gold),discount=float(offer.sale),locked=float(offer.locked),recipe2_progress=math.tanh(progress2),recipe3_progress=math.tanh(progress3),completes2=math.tanh(complete2),completes3=math.tanh(complete3),surrogate_delta=math.tanh(info['buy_delta'].get(i,0)/3),fits_inventory=float(i in info['buy_delta']))
            add(dict(type='buy',slot=i),'buy',key,valid=offer.price<=env.progress.gold,**extra)
            desired=not offer.locked;name='shop_lock' if desired else 'shop_unlock'
            add(dict(type='lock',slot=i,locked=desired),name,key,valid=not env.special and (offer.data.get('_shop_uid') if offer.data else key,desired) not in touched,**extra)
        from backpack_v2.purchase_recipe_preview import clone_env
        price_env=clone_env(env);rt=ShopRuntime(price_env)
        with rt.active():
            for location in ('items','storage'):
                for i,e in enumerate(getattr(price_env,location)):
                    obj=rt.item(e);price=obj.getSellPrice();row=self.contribution.get(uid(e),{})
                    valid=True
                    if env.active_fusions:
                        # Intent must be explicitly cancelled before selling a member.
                        _,socket_hosts=bodies(state)
                        participants={socket_hosts.get(u,u) for gr in env.active_fusions for u in [gr['center_uid']]+gr['ingredient_uids']}
                        valid=uid(e) not in participants
                        if valid:
                            probe=clone_env(env);probe.sell(location,i)
                            try:valid=greedy_fusion(cheap_place(probe,1,fill=False),env.active_fusions,seconds=.025) is not None
                            except ValueError:valid=False
                    add(dict(type='sell',location=location,index=i),'sell',e['id'],spent=self.item[e['id']],valid=valid,price=price/(20+env.progress.gold),storage=float(location=='storage'),
                        last_damage=math.tanh(row.get('damage',0)/100),last_healing=math.tanh(row.get('healing',0)/100),last_activations=math.tanh(row.get('activations',0)/20),
                        active_fusion=float(any(uid(e) in [gr['center_uid']]+gr['ingredient_uids'] for gr in env.active_fusions)))
        add(dict(type='reroll'),'reroll',price=env.reroll_cost()/(20+env.progress.gold),valid=env.progress.gold>=env.reroll_cost())
        active={group_key(gr):gr for gr in env.active_fusions};seen=set();rows,sockets=bodies(board)
        for group,recipe in info['ready']:
            key=group_key(group)
            if key in seen:continue
            seen.add(key);is_active=key in active
            if is_active:
                groups=[gr for gr in env.active_fusions if group_key(gr)!=key];valid=True;kind='fusion_off'
            else:
                groups=env.active_fusions+[group];used=set();valid=True
                for gr in groups:
                    members=[gr['center_uid']]+gr['ingredient_uids'];physical={sockets.get(u,u) for u in members}
                    if physical&used:valid=False;break
                    used|=physical
                if valid:valid=greedy_fusion(board,groups,seconds=.012) is not None
                kind='fusion_on'
            consumed=[self.item[stock[matches[self.recipes.index(recipe)][j]]['key']] for j,p in enumerate(recipe['parts']) if not p.get('catalyst')]
            add(dict(type='active_fusions',active_fusions=groups),kind,recipe['fused'],spent=np.mean(consumed,axis=0),valid=valid and env.progress.round<18,
                fusion_parts=len(recipe['parts'])/8,catalysts=sum(p.get('catalyst',False) for p in recipe['parts'])/8,active_fusion=float(is_active))
        # A stale intent can always be turned off, even after its parts were sold.
        for key,group in active.items():
            if key not in seen:add(dict(type='active_fusions',active_fusions=[g for g in env.active_fusions if group_key(g)!=key]),'fusion_off',active_fusion=1.)
        a=np.asarray(vectors,dtype=np.float32);mask=np.asarray(legal,dtype=np.bool_)
        assert a.shape==(len(actions),ACTION_DIM) and mask.any() and np.isfinite(g).all() and np.isfinite(a).all()
        return Observation(g,a,mask,actions,info['state'].get('name',''),time.monotonic()-start)


# Versioned schema: old FeatureBuilder / GLOBAL_DIM remain reproducible for v1.
GLOBAL_V2_EXTRA=('reroll_cost_raw','reroll_cost_normalized','rerolls_this_round','rerolls_until_price_rise',
                 'has_next_price_rise','original_reroll_progress','complete_recipes','one_missing_recipes',
                 'switch_budget_used','total_budget_used')
GLOBAL_V2_DIM=GLOBAL_DIM+len(GLOBAL_V2_EXTRA)


def reroll_economy(env):
    """Read original thresholds; never invent a refresh schedule."""
    from backpack_v2.shop_runtime import original_constant
    a=original_constant('Core/Shop.gd','REROLL_THRESHOLD1');b=original_constant('Core/Shop.gd','REROLL_THRESHOLD2')
    count=env.rerolls;price=env.reroll_cost();next_threshold=next((t for t in (a,b) if count<t),None)
    distance=None if next_threshold is None else next_threshold-count
    progress=count/a if count<=a else (count-a)/(b-a) if count<=b else 1.
    return dict(cost=price,count=count,next_threshold=next_threshold,distance=distance,progress=progress)


class FeatureBuilderV2(FeatureBuilder):
    def _base_observation(self,env):
        snapshot=env.observe()
        for offer in snapshot['offers']:
            if offer:offer.pop('locked',None)
        # Typed internal state can contain anonymous-gem None keys. Serialize
        # for hashing only (never unpickle external input or feed RNG to MLP).
        import pickle,hashlib
        key=hashlib.sha256(pickle.dumps((snapshot,env.rng.getstate(),env.script_data,self.last,self.last_shortage.tolist(),self.contribution),protocol=5)).digest()
        cached=getattr(self,'_observation_cache',None)
        if cached is None or cached[0]!=key:
            base=super().observe(env,0,1,());self._observation_cache=(key,deepcopy(base));self.last_cache_hit=False
            return base
        # Only the offer lock booleans can differ for this exact state/RNG key.
        # Recompute those columns and action directions; masks/budgets follow below.
        base=deepcopy(cached[1]);locked_column=len(KINDS)+2*ITEM_DIM+EXTRA_NAMES.index('locked')
        for i,action in enumerate(base.actions):
            if action['type'] in ('buy','lock'):
                locked=env.offers[action['slot']].locked;base.candidates[i,locked_column]=float(locked)
                if action['type']=='lock':
                    action['locked']=not locked;base.candidates[i,:len(KINDS)]=0
                    base.candidates[i,KINDS.index('shop_unlock' if locked else 'shop_lock')]=1
        self.last_cache_hit=True
        return base
    def _inventory(self,env):
        # Fusion locks are shop intent, not geometric/Surrogate input. Their
        # changes must not invalidate the expensive immutable inventory cache.
        state=deepcopy(env.inventory_state())
        for entry in state['items']+state.get('storage',[]):entry.pop('fusion_locked',None)
        return super()._inventory(SimpleNamespace(inventory_state=lambda:state,offers=env.offers))
    def observe_v2(self,env,ledger):
        ledger.sync(env);start=time.monotonic()
        base=self._base_observation(env)
        g=base.global_state.copy();g[4]=ledger.economic/ledger.economic_limit
        info=self._inventory(env);complete=len(info['ready'])
        one_missing=sum(len(recipe['parts'])-len(matched)==1 for recipe,matched in zip(self.recipes,info['matches']))
        economy=reroll_economy(env);distance=economy['distance'];threshold=economy['next_threshold']
        extra=[economy['cost'],economy['cost']/(1+economy['cost']),economy['count']/(1+economy['count']),
               0. if distance is None else distance/(1+threshold),float(threshold is not None),economy['progress'],
               complete/(1+complete),one_missing/(1+one_missing),ledger.switches/ledger.switch_limit,ledger.total/ledger.total_limit]
        mask=base.mask.copy()
        for i,action in enumerate(base.actions):mask[i]&=ledger.switch_legal(env,action)
        before_budget=mask.copy()
        for i,action in enumerate(base.actions):mask[i]&=ledger.budget_legal(action)
        self.last_budget=dict(ledger.counters(),economic_cap=ledger.economic>=ledger.economic_limit,switch_cap=ledger.switches>=ledger.switch_limit,
            hard_cap=ledger.total>=ledger.total_limit,forced_by_budget=bool(before_budget[1:].any() and not mask[1:].any()))
        result=Observation(np.concatenate([g,np.asarray(extra,dtype=np.float32)]),base.candidates.copy(),mask,base.actions,base.key,time.monotonic()-start)
        if result.global_state.shape!=(GLOBAL_V2_DIM,) or not mask.any():raise AssertionError('Invalid v2 feature schema/mask')
        return result
