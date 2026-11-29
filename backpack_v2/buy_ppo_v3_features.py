"""General space, stock quality and instance age. Appended to unchanged v2 inputs."""
import time,math
import numpy as np
from backpack_v2.buy_ppo_fast import FastFeatureBuilder
from backpack_v2.buy_ppo_features import GLOBAL_V2_DIM,ACTION_DIM,Observation
from backpack_v2.board_ops import item_occ_mask
from backpack_v2.fusion_protocol import uid

GLOBAL_EXTRA=('bag_coverage','expandable_cells','parked_bags','has_parked_bags','placed_count','warehouse_count','warehouse_area_load',
 'owned_mean_price','owned_mean_rarity','owned_low_rarity_fraction','board_mean_price','board_mean_rarity','board_low_rarity_fraction')
ACTION_EXTRA=('buy_bag_space_warning','buy_price_vs_owned','buy_rarity_vs_owned','sell_age','sell_rarity','sell_original_price','sell_area')
GLOBAL_V3_DIM=GLOBAL_V2_DIM+len(GLOBAL_EXTRA)
ACTION_V3_DIM=ACTION_DIM+len(ACTION_EXTRA)

def summary(state,cat,shop):
    items=state['items'];stored=state.get('storage',[]);coverage=0
    for entry in items:
        spec=cat.spec_of(entry['id'])
        if spec.is_bag:coverage|=item_occ_mask(spec,*entry['at'],entry.get('r',0))
    def quality(entries):
        rows=[shop.items[e['id']] for e in entries if not cat.spec_of(e['id']).is_bag]
        return (sum(r.price for r in rows)/len(rows),sum(r.rarity for r in rows)/len(rows),sum(r.rarity<=1 for r in rows)/len(rows)) if rows else (0.,0.,0.)
    return dict(coverage=coverage.bit_count(),parked=sum(cat.spec_of(e['id']).is_bag for e in stored),placed=len(items),stored=len(stored),
        stored_area=sum(len(cat.spec_of(e['id']).occ_cells[0]) for e in stored),owned_quality=quality(items+stored),board_quality=quality(items))

class FeatureBuilderV3(FastFeatureBuilder):
    def __init__(self,ctx):super().__init__(ctx);self.birth={}
    def track(self,env):
        for entry in env.items+env.storage:self.birth.setdefault(uid(entry),env.progress.round)
    def _inventory(self,env):
        result=super()._inventory(env);self.current_inventory=result
        return result
    def observe_v2(self,env,ledger):
        # Same entry point lets the unchanged rollout control flow use this schema.
        start=time.monotonic();self.track(env);old=super().observe_v2(env,ledger)
        state=self.current_inventory['state'];s=summary(state,self.cat,env.catalog);price,rarity,low=s['owned_quality'];bp,br,bl=s['board_quality']
        extra=[s['coverage']/63,(63-s['coverage'])/63,s['parked']/(1+s['parked']),float(s['parked']>0),s['placed']/64,s['stored']/64,
            s['stored_area']/(63+s['stored_area']),price/(20+price),rarity/5,low,bp/(20+bp),br/5,bl]
        candidates=np.zeros((len(old.actions),ACTION_V3_DIM),dtype=np.float32);candidates[:,:ACTION_DIM]=old.candidates
        for i,action in enumerate(old.actions):
            if action['type']=='buy':
                key=env.offers[action['slot']].item;spec=self.cat.spec_of(key);item=env.catalog.items[key]
                candidates[i,ACTION_DIM:ACTION_DIM+3]=[float(spec.is_bag and (s['coverage']/63>=.9 or s['parked']>0)),(item.price-price)/(20+price),(item.rarity-rarity)/5]
            elif action['type']=='sell':
                entry=getattr(env,action['location'])[action['index']];item=env.catalog.items[entry['id']];spec=self.cat.spec_of(entry['id'])
                candidates[i,ACTION_DIM+3:]=[(env.progress.round-self.birth[uid(entry)])/18,item.rarity/5,item.price/(20+item.price),len(spec.occ_cells[0])/63]
        self.spatial=s
        return Observation(np.concatenate([old.global_state,np.asarray(extra,np.float32)]),candidates,old.mask,old.actions,old.key,time.monotonic()-start)
