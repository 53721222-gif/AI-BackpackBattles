"""Two-stage buying: frozen static shortlist, common native race, explicit fusions.

All item/recipe/economy features are read from original data. Parameters here
are fixed engineering choices; no policy or value network is updated.
"""
from copy import deepcopy
from dataclasses import dataclass
import math,time,traceback
import numpy as np
from backpack_v2.purchase_recipe_preview import clone_env,fused_preview
from backpack_v2.purchase_fast_placement import cheap_place,greedy_fusion,complete_intents,coarse_product,coarse_actions
from backpack_v2.purchase_potential import recipe_metrics,economy,bag_space,tables
from backpack_v2.purchase_lookahead import NativePanel
from backpack_v2.purchase_pool import seed_for
from backpack_v2.persistent_effects import resolve_board
from backpack_v2.fusion_protocol import uid
from backpack_v2.fusion_constraints import satisfied
from backpack_v2.gems import check_gem_inventory
from backpack_v2.shop_solver import physical_legal,place_inventory
from backpack_v2.semantics import get_catalog


@dataclass(frozen=True)
class FastBuyingConfig:
    top_k: int = 3
    fights: int = 8
    final_budget_s: float = 2.
    max_actions: int = 12
    max_refreshes: int = 2
    refresh_samples: int = 2
    fusion_discount: float = .65
    geometry_s: float = .02
    def __post_init__(self):
        if self.top_k not in (2,3) or not 8<=self.fights<=12 or not 2<=self.final_budget_s<=3:
            raise ValueError('Invalid two-stage buying budget')
        if not 0<=self.fusion_discount<=1:raise ValueError('Invalid conditional future discount')


def static_value(board,env):
    """Small, data-derived tie signals, not a replacement fitness/reward."""
    closeness,ready,_=recipe_metrics(board);remaining=(18-env.progress.round)/18
    return dict(recipe=closeness,ready=ready,economy=economy(board)*remaining,space=bag_space(board),gold=env.progress.gold)


def select_actions(rows,base,k):
    """Shortlist distinct actions, so variants/sales cannot crowd out all buys."""
    import json
    best={}
    for row in rows:
        if row is base:continue
        key=json.dumps(row['actions'],sort_keys=True)
        if key not in best or row['coarse']>best[key]['coarse']:best[key]=row
    ranked=sorted(best.values(),key=lambda r:r['coarse'],reverse=True)
    acquisitions=[r for r in ranked if any(a['type']=='buy' for a in r['actions'])]
    selected=acquisitions[:min(2,k)]
    for row in ranked:
        if len(selected)>=k:break
        if all(row is not old for old in selected):selected.append(row)
    return selected


class FastLookaheadBuyer:
    def __init__(self,config=FastBuyingConfig()):
        self.config=config;self.decisions=[];self.preview_errors=[];self.round=None;self.refreshes=0;self.finished_state=None
    def _error(self,rnd,origin,error):
        self.preview_errors.append(dict(round=rnd,origin=origin,error=repr(error),traceback=traceback.format_exc()))
    def _arrangements(self,env,actions,seed,origin,*,allow_fusions=True):
        child=coarse_actions(env,actions,seed_for('fast-hidden-outcomes',seed),getattr(self,'sale_prices',{}))
        bare=cheap_place(child,seed,fill=False)
        from backpack_v2.warm_start import fill_empty_sockets
        locked=dict(env=child,source_env=env,action_seed=seed,board=fill_empty_sockets(bare),actions=actions,groups=[],origin=origin,locked=None)
        rows=[locked]
        if child.progress.round>=18 or not allow_fusions:return rows
        options=complete_intents(child,bare)
        if actions and getattr(self,'before_intents',None) is not None:
            options=[(g,r) for g,r in options if (g['center_uid'],tuple(sorted(g['ingredient_uids'])),r['fused']) not in self.before_intents]
        sets=[[group] for group,recipe in options]
        used=set();combined=[]
        for group,recipe in sorted(options,key=lambda x:(-len(x[0]['ingredient_uids']),x[1]['fused'])):
            members={group['center_uid'],*group['ingredient_uids']}
            if not members&used:combined.append(group);used|=members
        if len(combined)>1:sets.append(combined)
        # Every full original formula is offered; no ingredient-count/item-name filter.
        for groups in sets:
            board=greedy_fusion(bare,groups,seed=seed,seconds=self.config.geometry_s)
            if board is not None:
                formulas=[next(recipe for group,recipe in options if group==g) for g in groups]
                rows.append(dict(env=child,source_env=env,action_seed=seed,board=board,actions=actions,groups=groups,formulas=formulas,origin=origin+'_fusion',locked=locked))
        return rows
    def _coarse(self,rows,ctx,base,scale=None):
        from backpack_v2.lns import score_boards_batch
        resolved=[resolve_board(r['board']) for r in rows]
        scores,_=score_boards_batch(resolved[0],resolved,get_catalog(),ctx.surrogate,ctx.surr_device)
        for row,value in zip(rows,scores):
            signals=static_value(row['board'],row['env'])
            discount=0.
            for action in row['actions']:
                if action['type']=='buy':
                    offer=base.offers[action['slot']]
                    if offer:discount+=(base.catalog.items[offer.item].price-offer.price)/max(1,base.catalog.items[offer.item].price)
            row.update(surr=float(value),signals=signals,discount=discount)
        # Scales come from this decision's scores, never from held-out outcomes.
        scale=max(.25,float(np.std(scores))) if scale is None else scale
        for row in rows:
            s=row['signals'];row['coarse']=row['surr']/scale+.30*math.log1p(s['recipe'])+.02*s['economy']+.20*s['space']+.03*row['discount']+.002*s['gold']
        return scale
    def _prepare_fine(self,row,seed):
        if 'fine_board' in row:return row
        child=clone_env(row['source_env'],seed_for('fast-hidden-outcomes',row['action_seed']))
        child.set_active_fusions([])
        for action in row['actions']:child.step(action)
        board=row['board']
        try:check_gem_inventory(board,resolve_board(child.inventory_state()))
        except ValueError:
            board=cheap_place(child,seed,fill=not bool(row['groups']))
            if row['groups']:
                board=greedy_fusion(board,row['groups'],seed=seed,seconds=self.config.geometry_s)
                if board is None:raise ValueError('Original callback changed the proposed fusion inventory')
        child.adopt_layout(board);child.set_active_fusions(row['groups'])
        board=resolve_board(child.inventory_state())
        if not satisfied(board,row['groups']):raise ValueError('Fine candidate lost fusion adjacency')
        row['fine_env']=child;row['fine_board']=board;row['future']=None;row['env']=child
        row['signals']=static_value(board,child)
        if row['groups']:
            future,names=fused_preview(child,seed=seed_for('fast-future',seed))
            if future is not None:
                row['future']=resolve_board(cheap_place(future,seed));row['future_names']=names
                row['future_economy_gain']=(economy(row['future'])-economy(board))*(18-child.progress.round)/18
        return row
    def _fine(self,rows,race,seed):
        boards=[];mapping=[]
        for row in rows:
            try:self._prepare_fine(row,seed)
            except Exception as error:self._error(race.round,'fine_placement',error);continue
            mapping.append((row,'current'));boards.append(row['fine_board'])
            if row['future'] is not None:mapping.append((row,'after'));boards.append(row['future'])
        scores=race.evaluate(boards) if boards else []
        for (row,kind),score in zip(mapping,scores):row[kind]=score
        for row in rows:
            if 'current' not in row:continue
            current=row['current'];survival=current['wr'] if row['env'].progress.hearts==1 else 1.
            current_quality=current['wr']+.04*current['margin']
            delta=(row['after']['wr']+.04*row['after']['margin']-current_quality) if 'after' in row else 0.
            risk=.25 if row['env'].progress.hearts<=2 else 1.
            row['conditional_gain']=self.config.fusion_discount*survival*delta+.01*risk*survival*row.get('future_economy_gain',0.)
            # At a tied binary estimate the shared native health margin resolves ties.
            row['value']=current_quality+row['conditional_gain']
        return [r for r in rows if 'value' in r]
    def decide(self,env,panel,*,ctx,run_seed,step,fusion_only=False):
        env._shop();rnd=env.progress.round;start=time.monotonic();seed=seed_for('fast-buying',run_seed,rnd,step)
        if self.round!=rnd:self.round=rnd;self.refreshes=0
        self.before_intents={(g['center_uid'],tuple(sorted(g['ingredient_uids'])),r['fused']) for g,r in complete_intents(env)}
        from backpack_v2.shop_runtime import ShopRuntime
        rt=ShopRuntime(env)
        with rt.active():
            sales=[(rt.item(e).getSellPrice(),i) for i,e in enumerate(env.storage)] if not fusion_only else []
            self.sale_prices={uid(env.storage[i]):price for price,i in sales}
        rows=[]
        def add(actions,origin):
            try:rows.extend(self._arrangements(env,actions,seed,origin))
            except Exception as error:self._error(rnd,origin,error)
        add([],'hold')
        for i,offer in enumerate(env.offers if not fusion_only else []):
            if offer and offer.price<=env.progress.gold:add([dict(type='buy',slot=i)],'buy')
        for price,index in sales:
            add([dict(type='sell',location='storage',index=index)],'idle_sale')
        for price,index in sorted(sales,reverse=True)[:2]:
            for i,offer in enumerate(env.offers):
                if offer and env.progress.gold<offer.price<=env.progress.gold+price:
                    add([dict(type='sell',location='storage',index=index),dict(type='buy',slot=i)],'funded_buy')
        if not rows:raise RuntimeError('No legal two-stage incumbent')
        scale=self._coarse(rows,ctx,env);coarse_rows=len(rows)
        layout_finished=time.monotonic()
        # Conditional product scores help shortlist full formulas without battles.
        # Only complete, geometrically placed original recipes can receive it.
        for row in rows:
            if not row['groups']:continue
            try:
                row['coarse_future']=coarse_product(row['board'],row['groups'],row['formulas'],seed)
            except Exception as error:self._error(rnd,'coarse_fusion',error)
        future_rows=[r for r in rows if r.get('coarse_future') is not None]
        if future_rows:
            from backpack_v2.lns import score_boards_batch
            scores,_=score_boards_batch(future_rows[0]['coarse_future'],[r['coarse_future'] for r in future_rows],get_catalog(),ctx.surrogate,ctx.surr_device)
            for row,value in zip(future_rows,scores):row.update(future_surr=float(value));row['coarse']+=self.config.fusion_discount*(float(value)-row['surr'])/scale+.04*(economy(row['coarse_future'])-economy(row['board']))*(18-row['env'].progress.round)/18
        # Refresh forecasts are independent draws; commit only the refresh action.
        refresh=None
        base=next(r for r in rows if r['origin']=='hold' and not r['groups'])
        if not fusion_only and self.refreshes<self.config.max_refreshes and env.progress.gold>=env.reroll_cost() and any(o is None or not o.locked for o in env.offers):
            visible=max(r['coarse'] for r in rows)-base['coarse']
            empty=sum(o is None for o in env.offers)
            reserve=env.progress.gold-env.reroll_cost()
            refresh=dict(env=clone_env(env),board=base['board'],groups=[],actions=[dict(type='reroll')],origin='refresh',locked=None,
                coarse=base['coarse']+.03*empty-.06*env.reroll_cost()-max(0,visible)-(.2 if reserve<=0 else 0),surr=base['surr'],signals=base['signals'])
            rows.append(refresh)
        base=next(r for r in rows if r['origin']=='hold' and not r['groups'])
        chosen_coarse=select_actions(rows,base,self.config.top_k)
        fine=[base]
        for row in chosen_coarse:
            if all(r is not row for r in fine):fine.append(row)
            if row.get('locked') is not None and all(r is not row['locked'] for r in fine):fine.append(row['locked'])
        refresh_in=refresh is not None and any(r is refresh for r in fine)
        actual_fine=[r for r in fine if r is not refresh]
        if refresh_in:
            branches=[]
            for sample in range(self.config.refresh_samples):
                hidden=clone_env(env,seed_for('fast-refresh',seed,sample));hidden.reroll();options=[]
                for i,offer in enumerate(hidden.offers):
                    if offer and offer.price<=hidden.progress.gold:
                        try:options.extend(self._arrangements(hidden,[dict(type='buy',slot=i)],seed_for(seed,sample),'hidden_buy',allow_fusions=False))
                        except Exception as error:self._error(rnd,'refresh',error)
                if options:
                    self._coarse(options,ctx,hidden,scale=scale);branches.append(max(options,key=lambda r:r['coarse']))
            refresh['branches']=branches;actual_fine.extend(branches)
        coarse_finished=time.monotonic()
        race=NativePanel(panel,ctx,run_seed,rnd,self.config.fights)
        valid=self._fine(actual_fine,race,seed)
        if base not in valid:raise RuntimeError('Native incumbent preview failed')
        if refresh_in:
            scored=[r for r in refresh['branches'] if 'value' in r]
            if scored:refresh['value']=sum(r['value'] for r in scored)/len(scored)-.02*env.reroll_cost();refresh['current']=base['current'];valid.append(refresh)
        # Small universal investment terms can break a tied immediate estimate;
        # actual episode quality remains terminal real wins, never these signals.
        b=base['signals'];risk=.25 if env.progress.hearts<=2 else 1.
        for row in valid:
            a=row['signals'];spent=max(0,env.progress.gold-row['env'].progress.gold)
            row['investment']=risk*(.015*(a['recipe']-b['recipe'])+.006*(a['economy']-b['economy'])+.04*(a['space']-b['space'])+.008*row.get('discount',0))
            row['value']+=row['investment']
        # Hidden refresh branches may inform the refresh forecast only.
        # They must never become a directly executable visible-shop purchase.
        valid=[r for r in valid if any(r is public for public in fine)]
        base_value=base['value'];eligible=[]
        for row in valid:
            if row is base:continue
            if row['groups'] and 'value' in row['locked'] and row['value']<=row['locked']['value']+1e-9:continue
            if row['value']>base_value+1e-9 or abs(row['value']-base_value)<1e-9 and row['current']['margin']>base['current']['margin']+1e-6:
                eligible.append(row)
        chosen=max(eligible,key=lambda r:(r['value'],r['current']['margin'],r['coarse'])) if eligible else base
        actions=chosen['actions'] or [dict(type='end')]
        decision=dict(round=rnd,step=step,actions=deepcopy(actions),active_fusions=deepcopy(chosen['groups']),
          coarse_candidates=coarse_rows,shortlisted=len(chosen_coarse),fine_candidates=len(actual_fine),native_fights=race.calls,
          baseline=dict(wr=base['current']['wr'],value=base_value),chosen=dict(origin=chosen['origin'],wr=chosen['current']['wr'],value=chosen['value'],conditional_gain=chosen.get('conditional_gain',0.),investment=chosen.get('investment',0.)),
          fusion_candidates=sum(bool(r['groups']) for r in rows),fusion_pairs=[dict(groups=r['groups'],locked_value=r['locked'].get('value'),unlocked_value=r.get('value'),after_wr=r.get('after',{}).get('wr')) for r in valid if r['groups']],
          candidate_scores=[dict(actions=r['actions'],origin=r['origin'],groups=r['groups'],coarse=r['coarse'],surrogate=r['surr'],future_surrogate=r.get('future_surr'),native_wr=r.get('current',{}).get('wr'),value=r.get('value')) for r in rows],
          coarse_layout_s=layout_finished-start,coarse_score_s=coarse_finished-layout_finished,fine_s=time.monotonic()-coarse_finished,
          wall_s=time.monotonic()-start,scalars=[rnd,env.progress.wins,env.progress.hearts,env.progress.gold])
        self.decisions.append(decision);self.finished_state=None
        if chosen is refresh:
            env.set_active_fusions([]);env.step(actions[0]);self.refreshes+=1;return actions
        env.set_active_fusions([])
        if actions[0]['type']!='end':
            for action in actions:env.step(action)
        try:
            check_gem_inventory(chosen['fine_board'],resolve_board(env.inventory_state()))
            env.adopt_layout(chosen['fine_board']);env.set_active_fusions(chosen['groups']);decision['committed_pre_fusion_layout']=True
        except ValueError as error:
            env.set_active_fusions([]);cheap_place(env,seed,adopt=True);decision['committed_pre_fusion_layout']=False;decision['unknown_outcome_mismatch']=str(error)
        if actions[0]['type']=='end':
            from backpack_v2.purchase_policy import fingerprint
            self.finished_state=fingerprint(dict(board=env.inventory_state(),gold=env.progress.gold,groups=env.active_fusions))
        return actions
    def finish_round(self,env,panel,*,ctx,run_seed):
        # Re-evaluate the final owned inventory even when the shopping action cap fired.
        from backpack_v2.purchase_policy import fingerprint
        current=fingerprint(dict(board=env.inventory_state(),gold=env.progress.gold,groups=env.active_fusions))
        if self.finished_state!=current:
            self.decide(env,panel,ctx=ctx,run_seed=run_seed,step=self.config.max_actions,fusion_only=True)
        return place_inventory(env,[o.board for o in panel],ctx=ctx,seed=seed_for('placement',run_seed,env.progress.round),
            speed='round',budget_s=self.config.final_budget_s,active_fusions=env.active_fusions)
