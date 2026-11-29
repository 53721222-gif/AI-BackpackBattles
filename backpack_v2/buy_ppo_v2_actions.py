"""Generic per-turn action accounting; no inventory preferences or reward shaping."""
from dataclasses import dataclass,field
from backpack_v2.purchase_policy import fingerprint
from backpack_v2.fusion_protocol import uid
from backpack_v2.gems import gem_id

ECONOMIC=frozenset(('buy','sell','reroll'))
SWITCHES=frozenset(('lock','active_fusions'))

def fusion_key(group):return (group['center_uid'],tuple(sorted(group['ingredient_uids'])))
def fusion_set(groups):return frozenset(fusion_key(g) for g in groups)
def stock_key(env):
    # Position/lock changes are NOT inventory changes. Socket identities are physical.
    return fingerprint(sorted([(uid(e),e['id'],tuple((i,gem_id(g)) for i,g in enumerate(e.get('gems',[])) if gem_id(g)))
        for e in env.inventory_state()['items']+env.inventory_state().get('storage',[])],key=str))
def offer_key(env,slot):
    offer=env.offers[slot]
    return (slot,uid(offer.data) if offer.data else fingerprint([offer.item,offer.price,env.rolls]))

def changed_fusion(env,action):
    difference=fusion_set(env.active_fusions)^fusion_set(action['active_fusions'])
    if len(difference)!=1:raise ValueError('A fusion toggle must change exactly one owned group')
    return next(iter(difference))

@dataclass
class TurnBudget:
    economic_limit: int = 12
    switch_limit: int = 16
    total_limit: int = 32
    economic: int = 0
    switches: int = 0
    total: int = 0
    epoch: int = 0
    stock: str | None = None
    shop_seen: set = field(default_factory=set)
    fusion_seen: set = field(default_factory=set)
    def __post_init__(self):
        if min(self.economic_limit,self.switch_limit)<=0 or self.total_limit<self.economic_limit+self.switch_limit:
            raise ValueError('Switches must not consume economic capacity')
    def sync(self,env):
        current=stock_key(env)
        if self.stock is not None and current!=self.stock:self.epoch+=1;self.fusion_seen.clear()
        self.stock=current
    def switch_legal(self,env,action):
        if action['type']=='lock':return offer_key(env,action['slot']) not in self.shop_seen
        if action['type']=='active_fusions':return changed_fusion(env,action) not in self.fusion_seen
        return True
    def budget_legal(self,action):
        kind=action['type']
        if kind=='end':return True
        if self.total>=self.total_limit:return False
        if kind in ECONOMIC:return self.economic<self.economic_limit
        if kind in SWITCHES:return self.switches<self.switch_limit
        raise ValueError('Unknown buying action')
    def record(self,env,action):
        self.sync(env)
        if not self.switch_legal(env,action) or not self.budget_legal(action):raise ValueError('Action violates turn ledger')
        kind=action['type']
        if kind=='end':return
        if kind in ECONOMIC:self.economic+=1
        else:
            self.switches+=1
            if kind=='lock':self.shop_seen.add(offer_key(env,action['slot']))
            else:self.fusion_seen.add(changed_fusion(env,action))
        self.total+=1
    def counters(self):return dict(economic=self.economic,switches=self.switches,total=self.total,inventory_epoch=self.epoch)
