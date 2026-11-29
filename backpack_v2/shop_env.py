"""Verified life-rule lifecycle plus an uncertified shop-core prototype.

Offer generation and special-item shop callbacks are NOT fully ported. The
purchase-evaluation readiness gate deliberately rejects this prototype. See the
stage3_1 design/coverage report before using it to evaluate any buying policy.
This module never chooses a build, trains a model, or changes the simulator.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass,replace,asdict
from functools import wraps
import math
import random

from backpack_v2.run_rules import RunProgress,RunRules,settle_battle,terminal_score
from backpack_v2.shop_catalog import shop_catalog
from backpack_v2.board_ops import is_valid_layout_fast,item_occ_mask,assemble_for_sim
from backpack_v2.gems import gem_id,socket_catalog,check_gem_inventory
from backpack_v2.semantics import get_catalog


@dataclass
class Offer:
    item: str
    price: int
    sale: bool = False
    locked: bool = False


class UnsupportedShopMechanic(RuntimeError):pass


def atomic_action(fn):
    """A refused mechanic or invalid layout must not consume money/a round."""
    @wraps(fn)
    def wrapped(self,*args,**kwargs):
        saved={k:deepcopy(v) for k,v in self.__dict__.items() if k not in ('catalog','rules')}
        try:return fn(self,*args,**kwargs)
        except Exception:
            for key in list(self.__dict__):
                if key not in ('catalog','rules'):del self.__dict__[key]
            self.__dict__.update(saved)
            raise
    return wrapped


class ShopEnv:
    required_policy_fields=('round','wins','hearts','gold')
    fidelity_gaps=('treasure_capacity_and_rolls','gated_item_and_roll_callbacks',
                   'class_shop_expansion','special_item_shop_and_purchase_effects',
                   'persistent_battle_to_shop_state','full_socketed_gem_crafting')

    def __init__(self,character='Reaper',*,seed=0,loadout=0,clear_bonus=0.):
        self.catalog=shop_catalog();self.rules=RunRules(clear_bonus=clear_bonus)
        self.character=character;self.seed=seed;self.loadout=loadout
        self.reset()

    def reset(self):
        self.rng=random.Random(self.seed);self.counter=0;self.ledger=[];self.coverage_gaps=[]
        base=self.catalog.character(self.character,self.loadout)
        self.progress=RunProgress(gold=base['gold']);self.base_health=base['health'];self.base_stamina=base['stamina']
        self.items=[];self.storage=[]
        for e in base['items']:
            e=deepcopy(e);e.update(self._identity(e['id']));self.items.append(e)
        if not is_valid_layout_fast(self.items,[]):raise ValueError('Invalid original starting loadout')
        self.phase='shop';self.offers=[None]*5;self.special=None;self.subclass='';self.stashed=None
        self.rerolls=0;self.rolls=0;self.encountered={};self.sale_acc=0.;self.unique_acc=0.;self.bag_pity=0
        self.pending_fusions=[];self.results=[];self.rewards=[];self.combat_log=[];self._open_shop(first=True)
        return self.observe()

    def _identity(self,item):
        if item in socket_catalog()[0]:return {}
        self.counter+=1;return dict(instance_id=f'{self.seed}:{self.counter}')

    def _shop(self):
        if self.progress.terminated:raise ValueError('Run ended: shop and rewards are closed')
        if self.phase!='shop':raise ValueError('Action requires shopping phase')

    def _gold(self,amount,reason):
        before=self.progress.gold
        if before+amount<0:raise ValueError('Not enough gold')
        self.progress=replace(self.progress,gold=before+amount)
        self.ledger.append(dict(round=self.progress.round,event=reason,gold_before=before,gold_delta=amount,gold_after=before+amount))

    def observe(self):
        return dict(**self.progress.observation(),phase=self.phase,character=self.character,subclass=self.subclass,
            offers=[asdict(o) if o else None for o in self.offers],inventory=self.inventory_state(),
            reroll_cost=self.reroll_cost(),special_shop=self.special,
            policy_scalar_schema=list(self.required_policy_fields),
            policy_scalars=[getattr(self.progress,k) for k in self.required_policy_fields],
            objective=self.objective_spec(),coverage_gaps=deepcopy(self.coverage_gaps),
            purchase_evaluation_ready=False,shop_fidelity_gaps=list(self.fidelity_gaps))

    def objective_spec(self):
        return dict(metric='actual_total_wins',discount=1.,clear_bonus=self.rules.clear_bonus,
                    initial_hearts=5,max_hearts=5,max_rounds=18,death_is_absorbing=True)

    def require_purchase_evaluation_ready(self):
        # This boundary remains closed until the full shop script audit passes.
        # Passing the life-rule tests alone must not authorize policy evaluation
        # with missing economic/generation callbacks or altered offer odds.
        raise UnsupportedShopMechanic('Shop parity audit incomplete; not a buying-policy evaluator')

    def inventory_state(self):
        return dict(schema=2,version=2,game_version='1.1.9',run=f'shop:{self.character}:{self.seed}',
            name=f'shop:{self.seed}:r{self.progress.round}',group=f'shop:{self.seed}',split='train',
            character=self.character,round=self.progress.round,board=[7,9],rating=400,
            health_override=self.base_health,base_max_stamina=self.base_stamina,
            class_modifiers={'stamina':self.base_stamina},prior_wins=self.progress.wins,
            items=deepcopy(self.items),storage=deepcopy(self.storage),gem_pool=[])

    @atomic_action
    def adopt_layout(self,board):
        self._shop();source=self.inventory_state();check_gem_inventory(board,source)
        # Bag storage is a real inventory location; mandatory_static in the
        # placement search is its construction constraint, not a storage ban.
        nonbags=[e for e in board.get('storage',[]) if not get_catalog().spec_of(e['id']).is_bag]
        if not is_valid_layout_fast(board['items'],nonbags):raise ValueError('Illegal physical layout')
        self.items=deepcopy(board['items']);self.storage=deepcopy(board.get('storage',[]))
        self.storage += [dict(id=g,gems=[]) for g in board.get('gem_pool',[])]

    def owned(self):
        result=Counter()
        for e in self.items+self.storage:
            result[e['id']]+=1
            result.update(gem_id(g) for g in e.get('gems',[]) if gem_id(g))
        return result

    def rarity_odds(self):return list(self.catalog.odds[min(self.progress.round-1,len(self.catalog.odds)-1)])

    def reroll_cost(self):return 1 if self.rerolls<self.catalog.reroll_threshold else 2

    def lock(self,index,locked=True):
        self._shop()
        if self.special:raise ValueError('Cannot reserve a choose-one offer')
        if not 0<=index<5 or self.offers[index] is None:raise ValueError('Empty/invalid offer')
        self.offers[index].locked=bool(locked)

    def _weighted(self,values,weights):
        if not values or not any(w>0 for w in weights):raise ValueError('Empty probability pool')
        pick=self.rng.random()*sum(weights);acc=0.
        for item,w in zip(values,weights):
            acc+=w
            if pick<=acc:return item
        return values[-1]

    def _rarity(self):return self._weighted(list(range(5)),self.rarity_odds())

    def _sale(self,index,item,forced=()):
        sale_price=math.ceil(item.price*.5)
        if sale_price>=item.price:return False
        if index in forced:return True
        if self.rng.random()<self.catalog.sale_chance:
            self.sale_acc=0.;return True
        self.sale_acc+=self.catalog.sale_chance
        if self.sale_acc>1.3:self.sale_acc=0.;return True
        return False

    def _roll(self,*,first=False):
        self.rolls+=1;excluded=set();owned=self.owned()
        owned.update(o.item for o in self.offers if o and o.locked)
        forced=self.rng.sample(range(5),2) if first else []
        rolled=[]
        for i,old in enumerate(self.offers):
            if old and old.locked:continue
            rarity=self._rarity();pool=self.catalog.regular_pool(self.character,rarity)
            if first:
                pool=[p for p in pool if 'bag' not in p.types]
                if i==4 and not any('weapon' in self.catalog.items[k].types and k not in self.catalog.starting_weapon_excluded for k in rolled):
                    pool=[p for p in pool if 'weapon' in p.types and p.key not in self.catalog.starting_weapon_excluded]
            elif self.bag_pity>=self.catalog.bag_pity:
                bags=[p for p in pool if 'bag' in p.types]
                if not bags:bags=[p for p in self.catalog.regular_pool(self.character,0) if 'bag' in p.types]
                pool=bags
            pool=[p for p in pool if not p.singular or not owned[p.key]]
            unique=[p for p in pool if p.key not in excluded]
            if unique:pool=unique
            if not pool:raise ValueError('No valid shop candidate; do not invent an item')
            weights=[]
            for p in pool:
                count=owned[p.key];over=count-p.threshold
                factor=1 if over<0 else (.4 if over==0 else .2 if over==1 else .1 if over==2 else .02)
                seen=self.encountered.get(p.key)
                repeat=2.3 if seen is None else 1.4 if self.rolls-seen>5 and factor>=1 else .1 if self.rolls-seen<3 and 'bag' not in p.types else 1.
                weights.append(p.weight*factor*repeat)
            item=self._weighted(pool,weights);sale=self._sale(i,item,forced)
            self.offers[i]=Offer(item.key,math.ceil(item.price*.5) if sale else item.price,sale)
            self.encountered[item.key]=self.rolls;excluded.add(item.key);rolled.append(item.key)
            if not first:
                self.bag_pity=self.rng.choice((0,1,2)) if 'bag' in item.types else self.bag_pity+1

    def _open_shop(self,first=False):
        self.rerolls=0
        if not first:
            self.offers=[o if o and o.locked else None for o in self.offers]
        rnd=self.progress.round
        if rnd==self.rules.subclass_round:
            self.stashed=deepcopy(self.offers);self.special='subclass'
            choices=self.catalog.subclass_items(self.character)
            self.offers=[None]*5
            for i,item in zip((0,4,2,3,1),choices):self.offers[i]=Offer(item.key,item.price)
        elif self.catalog.skills_enabled and rnd in self.catalog.skill_rounds:
            self.stashed=deepcopy(self.offers);self.special='skill'
            stage=1+self.catalog.skill_rounds.index(rnd)
            choices=self.catalog.skill_pool(self.character,stage,self.owned());selected=[]
            for _ in range(min(3,len(choices))):
                p=self._weighted(choices,[x.weight for x in choices]);selected.append(p);choices.remove(p)
            self.offers=[None]*5
            for i,item in zip((0,4,2),selected):self.offers[i]=Offer(item.key,item.price)
            alias='justStatsDescriptor' if stage==1 else 'moreStatsDescriptor'
            for i,key in ((1,self.catalog.aliases.get(alias)),(3,self.catalog.aliases.get('unidentifiedSkillDescriptor'))):
                if key in self.catalog.items:self.offers[i]=Offer(key,self.catalog.items[key].price)
        else:self.special=None;self._roll(first=first)

    def _leave_special(self):
        self.special=None;self.offers=self.stashed or [None]*5;self.stashed=None

    @atomic_action
    def buy(self,index):
        self._shop()
        if not 0<=index<5 or self.offers[index] is None:raise ValueError('Empty/invalid offer')
        offer=self.offers[index];item=self.catalog.items[offer.item]
        if self.progress.gold<offer.price:raise ValueError('Not enough gold')
        self._gold(-offer.price,'buy');entry=dict(id=item.key,gems=[],**self._identity(item.key));self.storage.append(entry)
        special=self.special
        if special:
            if special=='subclass':self.subclass=item.subclass
            self._leave_special();self._roll()
        else:self.offers[index]=None
        return deepcopy(entry)

    @atomic_action
    def sell(self,location,index):
        self._shop()
        if location not in ('items','storage'):raise ValueError('Invalid inventory location')
        entries=getattr(self,location)
        if not 0<=index<len(entries):raise ValueError('Invalid inventory index')
        item=entries[index]
        remaining=entries[:index]+entries[index+1:]
        if location=='items' and not is_valid_layout_fast(remaining,[]):raise ValueError('Remove unsupported items before selling their bag')
        entries.pop(index)
        self.storage.extend(dict(id=gem_id(g),gems=[]) for g in item.get('gems',[]) if gem_id(g))
        self._gold(math.ceil(self.catalog.items[item['id']].price*.5),'sell')

    @atomic_action
    def reroll(self):
        self._shop();cost=self.reroll_cost()
        self._gold(-cost,'reroll');self.rerolls+=1
        if self.special:self._leave_special()
        self._roll()

    def _adjacent(self,a,b):
        cat=get_catalog();ma=item_occ_mask(cat.spec_of(a['id']),*a['at'],a.get('r',0));mb=item_occ_mask(cat.spec_of(b['id']),*b['at'],b.get('r',0))
        if cat.spec_of(a['id']).is_bag or cat.spec_of(b['id']).is_bag:return bool(ma&mb)
        cells=[divmod(i,9) for i in range(63) if ma>>i&1]
        return any(abs(r-rr)+abs(c-cc)==1 for r,c in cells for rr,cc in (divmod(i,9) for i in range(63) if mb>>i&1))

    def fusion_candidates(self):
        options=[]
        for i,base in enumerate(self.items):
            for recipe in self.catalog.recipes:
                if recipe['base']!=base['id']:continue
                used={i};ingredients=[]
                for ingredient in recipe['ingredients']:
                    candidates=[j for j,e in enumerate(self.items) if j not in used and self._adjacent(base,e)
                        and (e['id']==ingredient or ingredient.lower() in self.catalog.items[e['id']].types)]
                    if not candidates:break
                    j=candidates[0];used.add(j);ingredients.append(j)
                if len(ingredients)==len(recipe['ingredients']):options.append(dict(base=i,ingredients=ingredients,recipe=recipe))
        return options

    def _fuse_pending(self):
        consumed=set();new=[];gem_ids,counts=socket_catalog()
        for plan in self.pending_fusions:
            indices=[plan['base']]+plan['ingredients']
            if any(i in consumed for i in indices):continue
            recipe=plan['recipe'];base=self.items[plan['base']]
            consume=[plan['base']]+[i for i,cat in zip(plan['ingredients'],recipe['catalysts']) if not cat]
            gems=[gem_id(g) for i in consume for g in self.items[i].get('gems',[]) if gem_id(g)]
            made=dict(id=recipe['fused'],gems=gems[:counts.get(recipe['fused'],0)],crafted=True,**self._identity(recipe['fused']))
            if recipe['fused'] in gem_ids:made.pop('crafted',None)
            self.storage += [dict(id=g,gems=[]) for g in gems[counts.get(recipe['fused'],0):]]
            consumed.update(consume);new.append(made)
            self.ledger.append(dict(round=self.progress.round,event='fusion',base=base['id'],fused=recipe['fused']))
        self.items=[e for i,e in enumerate(self.items) if i not in consumed]
        self.storage.extend(new);self.pending_fusions=[]

    @atomic_action
    def end_shop(self):
        self._shop()
        if not is_valid_layout_fast(self.items,[]):raise ValueError('Illegal combat layout')
        used=set();self.pending_fusions=[]
        for plan in self.fusion_candidates():
            need={plan['base'],*plan['ingredients']}
            if need&used:continue
            used |= need;self.pending_fusions.append(plan)
        self.phase='combat';return self.inventory_state()

    @atomic_action
    def settle(self,won):
        if self.phase!='combat':raise ValueError('Battle result requires combat phase')
        progress,reward,events=settle_battle(self.progress,won,rules=self.rules)
        self.progress=progress;self.results.append(won);self.rewards.append(reward)
        self.ledger.append(dict(round=progress.rounds_played,event='battle_result',won=won,hearts=progress.hearts,wins=progress.wins,events=events))
        if progress.terminated:
            self.phase='terminal';return self.observe(),reward,True
        self.phase='shop';rnd=progress.round
        income=self.catalog.income[rnd-1]+(10 if rnd==self.rules.subclass_round else 0)
        if self.catalog.skills_enabled and rnd in self.catalog.skill_rounds:income+=5
        self._gold(income,'round_income')
        self.base_health+=30 if rnd>=15 else 20 if rnd>=10 else 15 if rnd>=5 else 10
        for entry in list(self.items):
            for effect in self.catalog.effects.get(entry['id'],[]):
                if not effect['resolved']:
                    gap=dict(item=entry['id'],mechanic=effect['expression'],round=rnd)
                    self.coverage_gaps.append(gap)
                    raise UnsupportedShopMechanic(str(gap))
                else:self._gold(int(effect['amount']),'item_income')
        self._fuse_pending();self._open_shop();return self.observe(),reward,False

    @atomic_action
    def fight_against(self,opponent,*,seed=0):
        if self.phase!='combat':raise ValueError('End shopping before combat')
        from native_sim.sim import get_simulator
        fought_round=self.progress.round
        result=get_simulator().run_one(assemble_for_sim(self.inventory_state()),assemble_for_sim(opponent),
            seed=seed,round_id=self.progress.round,live_deferred=True,formal_ev_gate=500000)
        if result.timed_out or result.formal_ev_capped:raise RuntimeError('Incomplete fight is not a win/loss')
        outcome=self.settle(bool(result.player_wins))
        self.combat_log.append(dict(round=fought_round,seed=seed,live_deferred=True,
            opponent=opponent.get('name'),won=bool(result.player_wins),combat_time=float(result.combat_time),
            player_hp=float(result.player_hp),opponent_hp=float(result.opponent_hp),
            hearts_after=self.progress.hearts,wins_after=self.progress.wins,
            terminated=self.progress.terminated))
        return outcome

    def score(self):return terminal_score(self.progress,self.rules)
