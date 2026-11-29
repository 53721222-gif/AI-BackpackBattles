"""Instance tokens from generic attributes only; no identifiers reach the model."""
import time
from dataclasses import dataclass
import numpy as np
from backpack_v2.buy_ppo_v3_features import FeatureBuilderV3,GLOBAL_V3_DIM,ACTION_V3_DIM
from backpack_v2.buy_ppo_features import Observation,ITEM_DIM
from backpack_v2.fusion_protocol import uid
from backpack_v2.gems import gem_id

TOKEN_EXTRA=('original_price','rarity','area','on_board','in_storage','age','is_bag','fusion_locked','active_fusion',
 'ready_recipe_memberships','empty_sockets','socket_fill','is_socketed','last_damage','last_healing','last_activations',
 'original_speed_param','original_block_param','dummy')
# The frozen legacy feature column 21 includes a name-based bag heuristic.
# Keep the authorized v3 main branch unchanged, but exclude that column from
# every NEW inventory token. Use original named numeric properties instead.
TOKEN_BASE_DIM=ITEM_DIM-1
TOKEN_DIM=TOKEN_BASE_DIM+len(TOKEN_EXTRA)
@dataclass
class TokenObservation(Observation):
    tokens: np.ndarray
    token_mask: np.ndarray

class FeatureBuilderV4(FeatureBuilderV3):
    def __init__(self,ctx):
        super().__init__(ctx)
        self.token_item={k:np.concatenate([v[:21],v[22:]]) for k,v in self.item.items()}
    def observe_v2(self,env,ledger):
        start=time.monotonic();old=super().observe_v2(env,ledger);ready={};active={u for g in env.active_fusions for u in [g['center_uid']]+g['ingredient_uids']}
        for group,recipe in self.current_inventory['ready']:
            for u in [group['center_uid']]+group['ingredient_uids']:ready[u]=ready.get(u,0)+1
        rows=[]
        def append(key,u,entry,onboard,stored,socketed):
            spec=self.cat.spec_of(key);item=env.catalog.items[key];slots=max(0,spec.sockets);filled=sum(bool(gem_id(g)) for g in entry.get('gems',[]));contrib=self.contribution.get(u,{})
            age=max(0,env.progress.round-self.birth.setdefault(u,env.progress.round))
            extra=[item.price/(20+item.price),item.rarity/5,len(spec.occ_cells[0])/63,float(onboard),float(stored),age/18,
                float(spec.is_bag),float(entry.get('fusion_locked',True)),float(u in active),ready.get(u,0)/8,max(0,slots-filled)/8,
                filled/max(1,slots),float(socketed),np.tanh(contrib.get('damage',0)/100),np.tanh(contrib.get('healing',0)/100),np.tanh(contrib.get('activations',0)/20)]
            descr=env.catalog.runtime['items'][key]['descr'];params=descr.get('namedParams') or {}
            extra.extend([float(params.get('speed',0))/100,float(descr.get('block',0))/30,0.])
            rows.append(np.concatenate([self.token_item[key],np.asarray(extra,np.float32)]))
        for location in ('items','storage'):
            for entry in getattr(env,location):
                u=uid(entry);append(entry['id'],u,entry,location=='items',location=='storage',False)
                for index,g in enumerate(entry.get('gems',[])):
                    key=gem_id(g)
                    if key:
                        gu=f'gem:{(u,index,key)}';append(key,gu,dict(gems=[],fusion_locked=env.gem_fusion_locks.get(gu,True)),location=='items',location=='storage',True)
        if not rows:
            dummy=np.zeros(TOKEN_DIM,np.float32);dummy[-1]=1.;rows=[dummy]
        tokens=np.stack(rows).astype(np.float32,copy=False);mask=np.ones(len(tokens),bool)
        if tokens.shape[1]!=TOKEN_DIM or not np.isfinite(tokens).all():raise AssertionError('Invalid generic inventory tokens')
        return TokenObservation(old.global_state,old.candidates,old.mask,old.actions,old.key,time.monotonic()-start,tokens,mask)
