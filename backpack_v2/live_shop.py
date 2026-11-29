"""Original-script shop environment; the placement/search models stay frozen."""
from copy import deepcopy
from dataclasses import dataclass, replace
import random
import ast
import re

from backpack_v2.board_ops import is_valid_layout_fast, strip_for_entry, item_occ_mask
from backpack_v2.gems import socket_catalog, check_gem_inventory
from backpack_v2.run_rules import RunProgress, settle_battle
from backpack_v2.shop_catalog import constant, ROOT
from backpack_v2.shop_env import ShopEnv, Offer, atomic_action,UnsupportedShopMechanic
from backpack_v2.shop_runtime import ShopRuntime, ScriptItem
from backpack_v2.semantics import get_catalog


@dataclass
class LiveOffer(Offer):
    data: dict | None = None


class LiveShopEnv(ShopEnv):
    """All item identifiers are supplied by original metadata/script data."""
    fidelity_gaps=()

    def require_purchase_evaluation_ready(self):
        if self.character!='Reaper' or self.loadout!=0 or self.coverage_gaps:
            raise UnsupportedShopMechanic('Acceptance currently covers the standard Reaper loadout and default arena rules')
        return True
    def _new_uid(self):
        self.counter+=1
        return f'{self.character}:{self.seed}:{self.counter}'

    def _entry(self,key):
        uid=self._new_uid();entry=dict(id=key,gems=[],_shop_uid=uid,fusion_locked=True)
        entry['instance_id']=uid
        return entry

    def reset(self):
        self.rng=random.Random(self.seed);self.counter=0;self.ledger=[];self.coverage_gaps=[]
        self.script_data={};self.sold_rolls={};self.script_events=[];self.counted_items={};self.trade_record=None;self.item_data={}
        base=self.catalog.character(self.character,self.loadout)
        self.progress=RunProgress(gold=base['gold']);self.base_health=base['health'];self.base_stamina=base['stamina']
        self.items=[dict(self._entry(e['id']),**{k:v for k,v in e.items() if k!='id'}) for e in base['items']]
        self.storage=[];self.phase='shop';self.offers=[None]*5;self.special=None;self.subclass='';self.stashed=None
        self.rerolls=0;self.rolls=0;self.sale_acc=0.;self.unique_acc=0.;self.bag_pity=0;self.sale_slots=[]
        never=constant((ROOT/'oracle/Sheets/ItemBook.gd').read_text(),'NOT_ENCOUNTERED')
        self.encountered=[never]*len(self.catalog.items)
        self.active_fusions=[];self.gem_fusion_locks={};self.pending_fusions=[];self.results=[];self.rewards=[];self.combat_log=[];self.previous_board=None
        if not is_valid_layout_fast(self.items,[]):raise ValueError('Invalid original initial layout')
        self._open_live(first=True)
        return self.observe()

    def inventory_state(self):
        state=super().inventory_state()
        state['items']=[strip_for_entry(e) for e in self.items]
        state['storage']=[strip_for_entry(e,keep_placement=False) for e in self.storage]
        return state

    def reroll_cost(self):
        from backpack_v2.shop_runtime import original_constant
        return 1 if self.rerolls<original_constant('Core/Shop.gd','REROLL_THRESHOLD1') else 2 if self.rerolls<original_constant('Core/Shop.gd','REROLL_THRESHOLD2') else 3

    def observe(self):
        obs=super().observe()
        record=self.trade_record
        obs['active_fusions']=deepcopy(self.active_fusions)
        obs['trade']=None if not record or not record['active'] else dict(
            want=strip_for_entry(record['want'],keep_placement=False),
            give=strip_for_entry(record['give'],keep_placement=False))
        owned={e.get('_shop_uid') for e in self.items+self.storage}
        obs['persistent_item_data']={k:deepcopy(v) for k,v in self.item_data.items() if k in owned}
        ready=self.character=='Reaper' and self.loadout==0 and not self.coverage_gaps
        obs['purchase_evaluation_ready']=ready
        obs['shop_fidelity_gaps']=[] if ready else ['outside_verified_reaper_default_arena_scope']
        obs['shop_fidelity_scope']='Reaper/default loadout/default arena, source economy rules; independent deterministic shop RNG'
        return obs

    @atomic_action
    def set_active_fusions(self,active_fusions):
        """Replace this turn's explicit intent and unlock exactly its participants."""
        from backpack_v2.fusion_protocol import normalize,objects,match_original
        self._shop();groups=normalize(active_fusions);rt=ShopRuntime(self)
        with rt.active():
            rows=objects(rt)
            for group in groups:
                members=[group['center_uid']]+group['ingredient_uids']
                if any(u not in rows for u in members):raise ValueError('Fusion UID is not owned')
                if match_original(rows[members[0]],[rows[u] for u in members[1:]]) is None:
                    raise ValueError('Instances do not match an original recipe')
            enabled={u for g in groups for u in [g['center_uid']]+g['ingredient_uids']}
            self.gem_fusion_locks={}
            for u,item in rows.items():
                item.entry['fusion_locked']=u not in enabled;item.locked=u not in enabled
                if '_socket_host' in item.entry:self.gem_fusion_locks[u]=u not in enabled
            self.active_fusions=groups

    @atomic_action
    def set_fusion_locked(self,uid,locked=True):
        from backpack_v2.fusion_protocol import objects
        self._shop();rt=ShopRuntime(self)
        with rt.active():
            rows=objects(rt)
            if uid not in rows:raise ValueError('Fusion UID is not owned')
            rows[uid].entry['fusion_locked']=bool(locked)
            if '_socket_host' in rows[uid].entry:self.gem_fusion_locks[uid]=bool(locked)

    def _set_offer(self,rt,index,item,sale_mode=None):
        mode=rt.game.SaleMode.Roll if sale_mode is None else sale_mode
        # The original sale decision needs the new slot item already attached.
        self.offers[index]=LiveOffer(item.entry['id'],item.getPrice(),False,False,item.entry)
        sale=False
        if mode==rt.game.SaleMode.Free:price=0
        else:
            if mode==rt.game.SaleMode.Roll:
                sale=item.getSalePrice()<item.getPrice() and rt.shop.rollSale(rt.shop.slots[index])
            else:sale=mode==rt.game.SaleMode.Sale
            price=item.getSalePrice() if sale else item.getPrice()
        self.offers[index].price=int(price);self.offers[index].sale=bool(sale)

    def _roll_live(self,rt,trigger=None,uniques=True):
        self.offers=[o if o and o.locked else None for o in self.offers]
        rt.book.updateClass()
        rt.shop.rollItems(rt.shop.getHighRollBuckets(),rt.shop.getUniqueSlots() if uniques else [],trigger)

    def _open_live(self,first=False):
        self.rerolls=0;self.offers=[o if o and o.locked else None for o in self.offers]
        self.sale_slots=[]
        if first:
            indices=list(range(5));self.rng.shuffle(indices);self.sale_slots=indices[:2]
        rt=ShopRuntime(self)
        with rt.active():
            rt.book.updateClass();rt.book.countItems()
            rnd=self.progress.round
            if rnd==self.rules.subclass_round:
                self.stashed=deepcopy(self.offers);self.special='subclass';self.offers=[None]*5
                choices=[rt.book.getDescriptor(k) for k,row in self.catalog.raw.items() if row['shop'].startswith(self.character+'>')]
                for i,d in zip((0,4,2,3,1),choices):rt.shop.slots[i].setItem(rt.book.instantiateItem(d))
                rt.shop.emit_signal('shop_refreshed')
            elif self.catalog.skills_enabled and rnd in self.catalog.skill_rounds:
                self.stashed=deepcopy(self.offers);self.special='skill';self.offers=[None]*5
                selected=rt.book.getRandomSkills()
                for i,d in zip((0,4,2),selected):rt.shop.slots[i].setItem(rt.book.instantiateItem(d))
                fixed=rt.book.justStatsDescriptor if rnd==self.catalog.skill_rounds[0] else rt.book.moreStatsDescriptor
                rt.shop.slots[1].setItem(rt.book.instantiateItem(fixed))
                rt.shop.slots[3].setItem(rt.book.instantiateItem(rt.book.unidentifiedSkillDescriptor))
                rt.shop.emit_signal('shop_refreshed')
            else:
                self.special=None;self._roll_live(rt)
            rt.game.emit_signal('shop_opened')
            rt.flush()

    @atomic_action
    def reroll(self):
        self._shop();self._gold(-self.reroll_cost(),'reroll');self.rerolls+=1
        if self.special:self._leave_special()
        rt=ShopRuntime(self)
        with rt.active():self._roll_live(rt);rt.flush()

    @atomic_action
    def buy(self,index):
        self._shop()
        if not 0<=index<5 or self.offers[index] is None:raise ValueError('Empty/invalid offer')
        offer=self.offers[index]
        if self.progress.gold<offer.price:raise ValueError('Not enough gold')
        rt=ShopRuntime(self)
        with rt.active():
            item=rt.shop.slots[index].item
            self._gold(-offer.price,'buy');self.offers[index]=None;rt.store(item)
            if item.has_method('onDropped'):item.onDropped(ScriptItem.DropResult.AddedToStorageBox)
            item.onBought()
            if self.special:
                if self.special=='subclass':self.subclass=item.descriptor.startsSubclass
                self._leave_special();self._roll_live(rt,item)
            else:rt.shop.onItemBought(item,rt.shop.slots[index])
            rt.flush()
        return strip_for_entry(item.entry,keep_placement=False)

    @atomic_action
    def sell(self,location,index):
        self._shop()
        if location not in ('items','storage'):raise ValueError('Invalid inventory location')
        entries=getattr(self,location)
        if not 0<=index<len(entries):raise ValueError('Invalid inventory index')
        rt=ShopRuntime(self)
        with rt.active():
            item=rt.item(entries[index]);rt.remove(item);item.onSold()
            if item.isBag():
                cat=get_catalog();coverage=0
                for other in self.items:
                    spec=cat.spec_of(other['id'])
                    if spec.is_bag:coverage|=item_occ_mask(spec,*other['at'],other.get('r',0))
                for other in list(self.items):
                    spec=cat.spec_of(other['id'])
                    if not spec.is_bag and item_occ_mask(spec,*other['at'],other.get('r',0))&~coverage:
                        rt.store(rt.item(other))
            self.sold_rolls[item.entry['id']]=self.rolls
            for gem in item.entry.get('gems',[]):
                if gem:self.storage.append(self._entry(gem))
            item.entry['gems']=[]
            merchant=rt.game.SELLBOX.tradeNode
            if merchant.isTradable(item):
                given=rt.book.generateAndStorageItem(merchant.giveItem.descriptor)
                if rt.book.isRing(given):given.copyFrom(merchant.giveItem)
                merchant.endTrade()
                self.ledger.append(dict(round=self.progress.round,event='merchant_trade',given=item.entry['id'],received=given.entry['id']))
            else:
                self._gold(item.getSellPrice(),'sell');rt.game.emit_signal('item_sold',item)
            rt.flush()

    @atomic_action
    def adopt_layout(self,board):
        from backpack_v2.persistent_effects import resolve_board
        self._shop();board=resolve_board(board);check_gem_inventory(board,resolve_board(self.inventory_state()))
        nonbags=[e for e in board.get('storage',[]) if not get_catalog().spec_of(e['id']).is_bag]
        if not is_valid_layout_fast(board['items'],nonbags):raise ValueError('Illegal physical layout')
        old={e.get('instance_id'):e for e in self.items+self.storage if e.get('instance_id')}
        gems={k:[e for e in self.items+self.storage if e['id']==k] for k in socket_catalog()[0]}
        def adopt(entry):
            key=entry['id'];prior=old.get(entry.get('instance_id'))
            if prior is None and key in gems and gems[key]:prior=gems[key].pop(0)
            uid=prior['_shop_uid'] if prior else self._new_uid()
            return dict(deepcopy(entry),_shop_uid=uid,fusion_locked=(prior or {}).get('fusion_locked',True))
        rt=ShopRuntime(self)
        with rt.active():
            for item in rt.inventory.getItems():item.onRemoveFromInventory()
            rt.flush()
        self.items=[adopt(e) for e in board['items']]
        self.storage=[adopt(e) for e in board.get('storage',[])]+[self._entry(g) for g in board.get('gem_pool',[])]
        rt=ShopRuntime(self)
        with rt.active():
            for item in rt.inventory.getItems():item.addToInventory(rt.inventory,item.occupiedCells,True)
            for item in rt.storage.getItems():item.onAddedToStorageBox()
            rt.flush()

    def _adjacent_cells(self,cells):
        points=[(int(c.x),int(c.y)) for c in cells]
        from gd_core_py._rt import Vector2
        result=[]
        for x,y in points:
            for dx,dy in ((1,0),(-1,0),(0,-1),(0,1)):
                other=(x+dx,y+dy)
                if other not in points and other not in result:result.append(other)
        return [Vector2(x,y) for x,y in result]

    def _place_generated(self,entry,cells=None):
        spec=get_catalog().spec_of(entry['id'])
        positions=[(int(c.y),int(c.x)) for c in cells] if cells else [(r,c) for r in range(7) for c in range(9)]
        for row,col in positions:
            trial=dict(entry,at=[row,col],r=0)
            if is_valid_layout_fast(self.items+[trial],[]):
                if entry in self.storage:self.storage.remove(entry)
                entry.update(at=[row,col],r=0);self.items.append(entry);return True
        return False

    def _replace_entry(self,old,new,item=None):
        if old in self.items:
            at=old['at'];rotation=old.get('r',0);self.items.remove(old)
            self.storage.append(new)
            self._place_fused(new,at,rotation,item)
        elif old in self.storage:self.storage[self.storage.index(old)]=new

    def step(self,action):
        """Shopping actions never manufacture combat outcomes or rewards."""
        self._shop();kind=action['type'];info={}
        if kind=='buy':info['receipt']=self.buy(int(action['slot']))
        elif kind=='sell':self.sell(action['location'],int(action['index']))
        elif kind=='lock':self.lock(int(action['slot']),action.get('locked',True))
        elif kind=='reroll':self.reroll()
        elif kind=='active_fusions':self.set_active_fusions(action['active_fusions'])
        elif kind=='fusion_lock':self.set_fusion_locked(action['uid'],action.get('locked',True))
        elif kind=='end':info['board']=self.end_shop();info['combat_required']=True
        else:raise ValueError('Unsupported shopping action')
        return self.observe(),0.,self.progress.terminated,info

    def fight_against(self,opponent,*,seed=0):
        from backpack_v2.persistent_effects import resolve_board
        return super().fight_against(resolve_board(opponent),seed=seed)

    def _place_fused(self,entry,at,rotation,item=None):
        from gd_core_py._rt import Vector2
        source=(ROOT/'oracle/Core/Inventory.gd').read_text()
        raw=re.search(r'^const aroundOffsets = (.*)$',source,re.M).group(1)
        # Trusted original vector literals; the namespace contains no builtins.
        offsets=eval(compile(ast.parse(raw,mode='eval'),'<original inventory offsets>','eval'),{'__builtins__':{},'Vector2':Vector2})
        correction=item.getCraftingOffset(rotation//90) if item else Vector2(0,0)
        for offset in offsets:
            row=at[0]+int(offset.y+correction.y);col=at[1]+int(offset.x+correction.x)
            trial=dict(entry,at=[row,col],r=rotation)
            if is_valid_layout_fast(self.items+[trial],[]):
                if entry in self.storage:self.storage.remove(entry)
                entry.update(at=[row,col],r=rotation);self.items.append(entry);return True
        return False

    @atomic_action
    def end_shop(self):
        self._shop()
        if not is_valid_layout_fast(self.items,[]):raise ValueError('Illegal combat layout')
        from backpack_v2.shop_crafting import plan_record
        rt=ShopRuntime(self)
        with rt.active():
            rt.crafting.resolve()
            self.pending_fusions=[plan_record(p) for p in rt.crafting.plans()]
            rt.game.emit_signal('switching_to_combat');rt.game.SELLBOX.tradeNode.endTrade();rt.flush()
        self.previous_board=deepcopy(self.inventory_state());self.phase='combat'
        return self.inventory_state()

    @atomic_action
    def settle(self,won):
        if self.phase!='combat':raise ValueError('Battle result requires combat phase')
        progress,reward,events=settle_battle(self.progress,won,rules=self.rules)
        self.progress=progress;self.results.append(won);self.rewards.append(reward)
        self.ledger.append(dict(round=progress.rounds_played,event='battle_result',won=won,hearts=progress.hearts,wins=progress.wins,events=events))
        if progress.terminated:self.phase='terminal';return self.observe(),reward,True
        self.phase='shop';rnd=progress.round
        self._gold(self.catalog.income[rnd-1]+(10 if rnd==8 else 0)+(5 if self.catalog.skills_enabled and rnd in self.catalog.skill_rounds else 0),'round_income')
        self.base_health+=30 if rnd>=15 else 20 if rnd>=10 else 15 if rnd>=5 else 10
        rt=ShopRuntime(self)
        with rt.active():
            from backpack_v2.shop_crafting import apply_plans,plan_record
            rt.book.countItems();rt.crafting.resolve();plans=rt.crafting.plans()
            if [plan_record(p) for p in plans]!=self.pending_fusions:raise ValueError('Pending recipe changed across combat')
            items=rt.inventory.getItems()
            items.sort(key=lambda i:-i.getShopPriority())
            craft=rt.game.automaticCraftingEnabled()
            for item in items:
                for gem in item.getGemsNoNull():gem.shopEntered(craft)
                item.shopEntered(craft)
            if craft:apply_plans(rt,plans)
            rt.flush()
        self.pending_fusions=[];self.active_fusions=[];self.gem_fusion_locks={}
        for entry in self.items+self.storage:entry['fusion_locked']=True
        self._open_live()
        return self.observe(),reward,False
