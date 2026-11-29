"""Actual shop-action previews raced on common native opponents and seeds."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import math
import random
import time
import traceback

from backpack_v2.board_ops import assemble_for_sim
from backpack_v2.gems import check_gem_inventory
from backpack_v2.persistent_effects import resolve_board
from backpack_v2.purchase_policy import fingerprint
from backpack_v2.purchase_pool import seed_for
from backpack_v2.purchase_recipe_preview import clone_env,recipe_geometry,fused_preview
from backpack_v2.purchase_potential import tables,recipe_metrics,economy,bag_space,complement,resource_pressure
from backpack_v2.shop_solver import place_inventory
from backpack_v2.shop_runtime import ShopRuntime
from backpack_v2.semantics import get_catalog

FEATURES=('delta_wr','delta_surrogate','conditional_fusion_wr','recipe_closeness','ready_recipes',
          'resource_supply','future_static_gold','bag_capacity','discount','socket_support','liquidity',
          'low_hearts_wr','late_round_wr','shop_option')


@dataclass(frozen=True)
class MacroWeights:
    values: tuple
    def __post_init__(self):
        if len(self.values)!=len(FEATURES) or not all(math.isfinite(x) for x in self.values):raise ValueError('Invalid macro weights')
    @property
    def identifier(self):return fingerprint(self.values)[:20]
    def to_record(self):return dict(identifier=self.identifier,features=list(FEATURES),values=list(self.values))
    @classmethod
    def from_record(cls,row):
        if row['features']!=list(FEATURES):raise ValueError('Macro feature schema changed')
        weights=cls(tuple(row['values']))
        if weights.identifier!=row['identifier']:raise ValueError('Macro parameter checksum mismatch')
        return weights
    @classmethod
    def pure(cls):return cls((1.,0.,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.))
    @classmethod
    def initial(cls):return cls((1.,.015,.6,.04,.05,.08,.025,.12,.025,.05,.015,.8,.2,.03))
    def child(self,other,rng):
        values=[]
        for i,(a,b) in enumerate(zip(self.values,other.values)):
            value=a if rng.random()<.5 else b
            if rng.random()<.4:value+=rng.gauss(0,max(.015,abs(value)*.4))
            values.append(max(0,value))
        values[0]=1. # Normalize the scale; no redundant overall multiplier.
        return MacroWeights(tuple(values))


@dataclass(frozen=True)
class LookaheadConfig:
    quick_budget_s: float = .25
    final_budget_s: float = 3.
    fights: int = 16
    max_actions: int = 12
    refresh_samples: int = 2
    max_refreshes: int = 3
    sale_targets: int = 2
    recipe_proposals: int = 1
    def __post_init__(self):
        if not .15<=self.quick_budget_s<=1.5 or self.fights<12 or self.fights>64 or self.final_budget_s<.3:
            raise ValueError('Invalid lookahead evaluation budget')


class NativePanel:
    def __init__(self,panel,ctx,seed,round_no,fights):
        from native_sim.sim import get_simulator
        self.sim=get_simulator();self.ctx=ctx;self.round=round_no;self.calls=0
        self.opponents=[self.sim.pack_side(assemble_for_sim(resolve_board(o.board if hasattr(o,'board') else o))) for o in panel]
        self.plan=[(self.opponents[i%len(self.opponents)],seed_for('shopping-race',seed,round_no,i)) for i in range(fights)]
    def evaluate(self,boards):
        pairs=[]
        for board in boards:
            player=self.sim.pack_side(assemble_for_sim(resolve_board(board)))
            pairs.extend((player,opp,self.sim.make_options(seed=seed,round_id=self.round,
                live_deferred=True,formal_ev_gate=500000)) for opp,seed in self.plan)
        results=self.sim.run_batch(pairs,n_threads=self.ctx.n_threads);out=[];n=len(self.plan)
        self.calls+=len(results)
        for i in range(len(boards)):
            rows=results[i*n:(i+1)*n]
            if any(r.timed_out or r.formal_ev_capped for r in rows):raise RuntimeError('Incomplete buying preview battle')
            out.append(dict(wr=sum(bool(r.player_wins) for r in rows)/n,
                margin=sum((r.player_hp-r.opponent_hp)/max(1,r.player_max_hp+r.opponent_max_hp) for r in rows)/n))
        return out


class LookaheadBuyer:
    def __init__(self,*,weights=None,config=LookaheadConfig(),pure=False):
        self.weights=weights or MacroWeights.pure();self.config=config;self.pure=pure
        self.decisions=[];self.preview_errors=[];self.refreshes=0;self.locks=set();self.round=None

    def _arrangements(self,env,panel,ctx,seed):
        result=place_inventory(env,[o.board for o in panel],ctx=ctx,seed=seed,speed='quick',budget_s=self.config.quick_budget_s)
        arrangements=[(env,result['shop_placement'])]
        _,_,recipes=recipe_metrics(env.inventory_state())
        for recipe,matched in recipes[:self.config.recipe_proposals]:
            board=recipe_geometry(env.inventory_state(),matched,seed=seed)
            if board:
                child=clone_env(env);child.adopt_layout(board)
                arrangements.append((child,dict(recipe_geometry=recipe['fused'])))
        return arrangements

    def _prepare(self,env,actions,panel,ctx,seed):
        child=clone_env(env,seed_for('unknown-shop-outcomes',seed))
        for action in actions:child.step(action)
        return self._arrangements(child,panel,ctx,seed)

    def _scores(self,arrangements,race,panel,ctx,seed):
        current=[env.inventory_state() for env,_ in arrangements];scores=race.evaluate(current)
        from backpack_v2.lns import score_boards_batch
        resolved=[resolve_board(board) for board in current]
        values,_=score_boards_batch(resolved[0],resolved,get_catalog(),ctx.surrogate,ctx.surr_device)
        futures=[];indices=[]
        for i,(env,meta) in enumerate(arrangements):
            future,names=fused_preview(env,seed=seed_for('conditional-fusion',seed))
            if future is not None:
                place_inventory(future,[o.board for o in panel],ctx=ctx,seed=seed,speed='quick',budget_s=self.config.quick_budget_s)
                futures.append(future.inventory_state());indices.append(i);meta['future_fusions']=names
            scores[i]['surr']=float(values[i]);scores[i]['fusion']=0.
        if futures:
            after=race.evaluate(futures)
            for i,value in zip(indices,after):
                env=arrangements[i][0]
                survival=scores[i]['wr'] if env.progress.hearts==1 else 1.
                scores[i]['fusion']=max(0,value['wr']-scores[i]['wr'])*survival
        return scores

    def _features(self,before,after,score,base,pressure,actions):
        a,b=before.inventory_state(),after.inventory_state();delta=score['wr']-base['wr']
        values=[delta,(score['surr']-base['surr'])/10,score['fusion']-base['fusion']]+[0.]*11
        if self.pure:return values
        pa,ra,_=recipe_metrics(a);pb,rb,_=recipe_metrics(b)
        sa,ga=complement(a,pressure);sb,gb=complement(b,pressure)
        remaining=(18-before.progress.round)/18
        values[3:8]=[(pb-pa)/5,(rb-ra)/3,(sb-sa)/5,(economy(b)-economy(a))*remaining/5,bag_space(b)-bag_space(a)]
        for action in actions:
            if action['type']=='buy':
                offer=before.offers[action['slot']]
                if offer:values[8]+=(before.catalog.items[offer.item].price-offer.price)/max(1,before.catalog.items[offer.item].price)
        values[9]=(gb-ga)/5
        values[10]=(after.progress.gold-before.progress.gold)/max(1,before.progress.gold+before.reroll_cost())
        values[11]=(5/max(1,before.progress.hearts)-1)*delta
        values[12]=before.progress.round/18*delta
        return values

    def decide(self,env,panel,*,ctx,run_seed,step):
        env._shop();rnd=env.progress.round
        if self.round!=rnd:self.round=rnd;self.refreshes=0;self.locks=set()
        start=time.monotonic();seed=seed_for('buying-preview',run_seed,rnd,step)
        race=NativePanel(panel,ctx,run_seed,rnd,self.config.fights)
        baseline=self._prepare(env,[],panel,ctx,seed);base_scores=self._scores(baseline,race,panel,ctx,seed)
        k=max(range(len(baseline)),key=lambda i:(base_scores[i]['wr']+base_scores[i]['fusion'],base_scores[i]['margin']))
        base_env=baseline[k][0];base=base_scores[k]
        # Only actual-owned pre-fusion inventory can be committed.
        env.adopt_layout(base_env.inventory_state())
        pressure={}
        if not self.pure:
            from backpack_v2.combat_diagnostics import diagnose
            logs=[diagnose(resolve_board(env.inventory_state()),resolve_board(o.board),seed=seed_for(seed,i),horizon_s=15,table=tables()['resources'])['telemetry']
                  for i,o in enumerate(panel[:3])]
            pressure=resource_pressure(logs)
        proposals=[]
        def add(actions,origin):
            try:
                arrangements=self._prepare(env,actions,panel,ctx,seed)
                for child,meta in arrangements:proposals.append(dict(env=child,meta=meta,actions=actions,origin=origin))
            except Exception as error:
                self.preview_errors.append(dict(round=rnd,actions=actions,error=repr(error),traceback=traceback.format_exc()))
        for i,offer in enumerate(env.offers):
            if offer and offer.price<=env.progress.gold:add([dict(type='buy',slot=i)],'buy')
        # Sell idle objects only as a joint funding action for a currently seen
        # purchase. This avoids inventing a reward for selling the inventory.
        rt=ShopRuntime(env)
        with rt.active():
            sales=sorted([(rt.item(e).getSellPrice(),i) for i,e in enumerate(env.storage)],reverse=True)
            from backpack_v2.shop_runtime import ScriptItem
            effects=[i for _,i in sales if type(rt.item(env.storage[i])).onSold is not ScriptItem.onSold]
        for i in effects[:self.config.sale_targets]:add([dict(type='sell',location='storage',index=i)],'sale_effect')
        for price,index in sales[:self.config.sale_targets]:
            if price<=0:continue
            for i,offer in enumerate(env.offers):
                if offer and env.progress.gold<offer.price<=env.progress.gold+price:
                    add([dict(type='sell',location='storage',index=index),dict(type='buy',slot=i)],'funded_buy')
        arrangements=[(p['env'],p['meta']) for p in proposals]
        scores=self._scores(arrangements,race,panel,ctx,seed) if arrangements else []
        best=None
        for proposal,score in zip(proposals,scores):
            features=self._features(env,proposal['env'],score,base,pressure,proposal['actions'])
            value=sum(a*b for a,b in zip(features,self.weights.values))
            proposal.update(score=score,features=features,value=value)
            key=(value,score['margin']-base['margin'],-len(proposal['actions']))
            if best is None or key>best[0]:best=(key,proposal)
        best_value=best[0][0] if best else 0.
        # A refresh is valued over independent hidden draws, never by reading
        # the actual future RNG/offer stream. Commit only the refresh itself.
        refresh=None
        if self.refreshes<self.config.max_refreshes and env.progress.gold>=env.reroll_cost() and any(o is None or not o.locked for o in env.offers):
            expected=[]
            for j in range(self.config.refresh_samples):
                child=clone_env(env,seed_for('unknown-refresh',seed,j));child.reroll()
                branches=[]
                for i,o in enumerate(child.offers):
                    if o and o.price<=child.progress.gold:
                        try:branches.extend(self._prepare(child,[dict(type='buy',slot=i)],panel,ctx,seed))
                        except Exception as error:self.preview_errors.append(dict(round=rnd,origin='refresh-preview',
                            sample=j,slot=i,seed=seed,error=repr(error),traceback=traceback.format_exc()))
                rs=self._scores(branches,race,panel,ctx,seed) if branches else []
                expected.append(max([0.]+[r['wr']-base['wr']+r['fusion']-base['fusion'] for r in rs]))
            advantage=sum(expected)/len(expected) if expected else 0.
            # Charge the generic observed win-rate-per-gold opportunity cost.
            efficiency=max([0.]+[max(0,p['score']['wr']-base['wr'])/max(1,env.progress.gold-p['env'].progress.gold) for p in proposals])
            value=advantage-efficiency*env.reroll_cost()
            if value>max(0,best_value)+1e-9:refresh=dict(actions=[dict(type='reroll')],value=value,expected=expected)
        chosen=refresh if refresh else best[1] if best and (best[0][0]>1e-9 or abs(best[0][0])<1e-9 and best[0][1]>1e-8) else None
        if chosen is None and not self.pure:
            # Optional reservation uses only current public discount/recipe
            # information. Each offer can be reserved once, no free lock loop.
            for i,o in enumerate(env.offers):
                if not o or o.locked or env.special or o.price<=env.progress.gold:continue
                key=(i,o.data.get('_shop_uid') if o.data else o.item)
                if key in self.locks:continue
                discount=(env.catalog.items[o.item].price-o.price)/max(1,env.catalog.items[o.item].price)
                option=self.weights.values[13]*discount*(18-rnd)/18*env.progress.hearts/5
                if option>0:
                    chosen=dict(actions=[dict(type='lock',slot=i,locked=True)],value=option);self.locks.add(key);break
        actions=chosen['actions'] if chosen else [dict(type='end')]
        decision=dict(round=rnd,step=step,actions=deepcopy(actions),baseline=base,
            candidates=[dict(actions=p['actions'],origin=p['origin'],score=p['score'],features=dict(zip(FEATURES,p['features'])),value=p['value'],meta=p['meta']) for p in proposals],
            refresh=refresh,chosen_value=chosen.get('value',0) if chosen else 0,native_fights=race.calls,
            scalars=[env.progress.round,env.progress.wins,env.progress.hearts,env.progress.gold],wall_s=time.monotonic()-start)
        self.decisions.append(decision)
        if actions[0]['type']=='end':return actions
        for action in actions:env.step(action)
        if refresh:self.refreshes+=1
        if chosen and 'env' in chosen:
            try:
                board=chosen['env'].inventory_state();check_gem_inventory(board,env.inventory_state());env.adopt_layout(board)
                decision['committed_pre_fusion_layout']=True
            except ValueError:
                place_inventory(env,[o.board for o in panel],ctx=ctx,seed=seed,speed='quick',budget_s=self.config.quick_budget_s)
                decision['committed_pre_fusion_layout']=False
        return actions
