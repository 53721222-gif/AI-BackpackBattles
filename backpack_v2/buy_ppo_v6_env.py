"""V6 sampling: unchanged tokens/actions/life, outcome ladder and larger placement budgets."""
from copy import deepcopy
from dataclasses import dataclass
import time,traceback
import numpy as np
import torch
from backpack_v2.live_shop_v5 import MultiLoadoutShopEnv as LiveShopEnv
from backpack_v2.buy_ppo_env import SamplingConfig,apply_action,finish_shop,battle_step,snapshot_weights
from backpack_v2.buy_ppo_v4_features import FeatureBuilderV4 as FeatureBuilderV2
from backpack_v2.buy_ppo_v4_model import BuyingModelV4 as BuyingModelV3
from backpack_v2.buy_ppo_v6_train import terminal_reward
from types import SimpleNamespace
from backpack_v2.buy_ppo_model import CandidateActorCritic
from backpack_v2.buy_ppo_v2_actions import TurnBudget,offer_key,changed_fusion
from backpack_v2.fusion_constraints import satisfied
from backpack_v2.purchase_pool import seed_for

@dataclass(frozen=True)
class SamplingConfigV6(SamplingConfig):
    placement_s: float = .35
    late_placement_s: float = .60
    switch_actions: int = 16
    hard_actions: int = 32
    def __post_init__(self):
        TurnBudget(self.max_actions,self.switch_actions,self.hard_actions)
        if not 1<=self.max_actions<=24:raise ValueError('Invalid finite shop horizon')
        if self.mode not in ('rollout','evaluation'):raise ValueError('Unknown sampling mode')
        if self.mode=='evaluation' and self.placement_s!=2.:raise ValueError('Formal evaluation requires two seconds')
        if self.mode=='rollout' and (self.placement_s,self.late_placement_s) not in ((.2,.5),(.35,.6)):raise ValueError('Unsupported placement budget pair')
    def budget(self,rnd):return 2. if self.mode=="evaluation" else self.placement_s if rnd<=10 else self.late_placement_s

def action_target(env,action):
    if action['type']=='lock':return dict(kind='shop',object=offer_key(env,action['slot']))
    if action['type']=='active_fusions':return dict(kind='fusion',group=changed_fusion(env,action))
    return None

def action_context(env,builder,action):
    kind=action['type']
    if kind in ('buy','lock'):
        offer=env.offers[action['slot']];spec=builder.cat.spec_of(offer.item);item=env.catalog.items[offer.item]
        return dict(item=offer.item,is_bag=spec.is_bag,original_price=item.price,rarity=item.rarity,price=offer.price,
            coverage=builder.spatial['coverage'],parked_bags=builder.spatial['parked'])
    if kind=='sell':
        from backpack_v2.fusion_protocol import uid
        entry=getattr(env,action['location'])[action['index']];item=env.catalog.items[entry['id']]
        return dict(item=entry['id'],uid=uid(entry),held_rounds=env.progress.round-builder.birth[uid(entry)],original_price=item.price,rarity=item.rarity,is_bag=builder.cat.spec_of(entry['id']).is_bag)
    return None

def run_episode(model,scenario,*,ctx,config=SamplingConfigV6(),deterministic=False,retain_transitions=True,purpose='training'):
    start=time.monotonic();native_start=_NATIVE_S;early_placement_s=0.;late_placement_s=0.;placement_s=0.;battle_s=0.;transaction_s=0.;env=LiveShopEnv(seed=scenario.seed,loadout=scenario.loadout);env.require_purchase_evaluation_ready();builder=FeatureBuilderV2(ctx)
    generator=torch.Generator().manual_seed(seed_for('ppo-action',scenario.seed));transitions=[];turns=[];forward_times=[];features_s=0.;actions_count={};last_core='__none__';contrib={}
    record=dict(seed=scenario.seed,loadout=scenario.loadout,purpose=purpose,mode=config.mode,turns=turns,error=None,terminated=False)
    try:
        while not env.progress.terminated:
            rnd=env.progress.round;actual=scenario.actual[rnd-1];panel=scenario.search[rnd-1];before=env.progress.observation();touched=set();trace=[];ledger=TurnBudget(config.max_actions,config.switch_actions,config.hard_actions)
            if any(o.group==actual.group or o.identifier==actual.identifier for o in panel):raise AssertionError('Actual opponent leaked into search')
            for step in range(config.hard_actions+1):
                observation=builder.observe_v2(env,ledger)
                features_s+=observation.build_s;t0=time.perf_counter()
                index,logp,value,entropy=model.choose(observation.global_state,observation.candidates,observation.mask,observation.tokens,observation.token_mask,rng=generator,deterministic=deterministic)
                forward_times.append(time.perf_counter()-t0);action=observation.actions[index]
                if not observation.mask[index]:raise AssertionError('Policy sampled a masked action')
                actions_count[action['type']]=actions_count.get(action['type'],0)+1
                transition=dict(g=observation.global_state,a=observation.candidates,mask=observation.mask,index=index,logp=logp,value=value,reward=0.,done=False,round=rnd,tokens=observation.tokens,token_mask=observation.token_mask)
                transitions.append(transition);trace.append(dict(action=deepcopy(action),legal_count=int(observation.mask.sum()),entropy=entropy,step=step,ledger=deepcopy(builder.last_budget),target=action_target(env,action),context=action_context(env,builder,action),reward=0.,done=False))
                if action['type']=='end':
                    phase_start=time.perf_counter();placement=finish_shop(env,panel,ctx,seed_for('placement',scenario.seed,rnd),SimpleNamespace(mode=config.mode,placement_s=config.budget(rnd)))
                    duration=time.perf_counter()-phase_start;placement_s+=duration
                    if rnd<=10:early_placement_s+=duration
                    else:late_placement_s+=duration
                    groups=deepcopy(env.active_fusions);board=env.end_shop();plans=deepcopy(env.pending_fusions)
                    if not satisfied(board,groups) or len(groups)!=len(plans):raise AssertionError('Active fusion does not match actual original ready plans')
                    phase_start=time.perf_counter();combat,reward,done,fusions=battle_step(env,actual.board,seed_for('battle',scenario.seed,rnd),builder)
                    battle_s+=time.perf_counter()-phase_start
                    battle_reward=float(reward);bonus=terminal_reward(env.progress.rounds_played,env.progress.wins,env.progress.hearts) if done else 0.;reward=battle_reward+bonus
                    transition.update(reward=reward,done=done);trace[-1].update(reward=reward,done=done)
                    turns.append(dict(round=rnd,before=before,combat=combat,reward=reward,battle_reward=battle_reward,terminal_bonus=bonus,placement_budget_s=config.budget(rnd),actions=trace,placement=placement['shop_placement'],
                        active_fusions=groups,pending_fusions=plans,successful_fusions=fusions,board=deepcopy(board),resource_shortage=builder.last_shortage.tolist(),stamina_failure=builder.last.get('stamina',0.),budget=deepcopy(builder.last_budget),
                        opponent=actual.identifier,opponent_group=actual.group,search_opponents=[o.identifier for o in panel],search_groups=[o.group for o in panel]))
                    contrib=builder.contribution
                    break
                ledger.record(env,action);phase_start=time.perf_counter();apply_action(env,action,touched);transaction_s+=time.perf_counter()-phase_start
            else:raise AssertionError('Turn ledger did not terminate shopping')
        if sum(t['reward'] for t in transitions)!=env.progress.wins+terminal_reward(env.progress.rounds_played,env.progress.wins,env.progress.hearts) or sum(env.rewards)!=env.progress.wins:raise AssertionError('Real rank reward audit failed')
        successes=[e for t in turns for e in t['successful_fusions'] if e['generated']]
        from backpack_v2.purchase_rollout import niche_evidence
        evidence=niche_evidence(board,builder.final_stats)
        from backpack_v2.semantics import get_catalog
        cat=get_catalog();candidates=[(row['damage']+row['healing'],key) for key,row in contrib.items() if key is not None]
        if candidates:
            best_uid=max(candidates)[1];last_core=next((e['id'] for e in board['items'] if e.get('instance_id')==best_uid),'__none__')
        record.update(terminated=True,wins=env.progress.wins,rounds=env.progress.rounds_played,hearts=env.progress.hearts,score=env.score(),
           reward=sum(t['reward'] for t in transitions),reason=env.progress.termination_reason,wall_s=time.monotonic()-start,
           r18_survived=env.progress.rounds_played==18 and env.progress.hearts>0,placement_s=placement_s,placement_early_s=early_placement_s,placement_late_s=late_placement_s,native_diagnostic_s=_NATIVE_S-native_start,battle_and_settlement_s=battle_s,transaction_s=transaction_s,terminal_bonus=terminal_reward(env.progress.rounds_played,env.progress.wins,env.progress.hearts),
           feature_s=features_s,forward_mean_ms=1000*float(np.mean(forward_times)),forward_p95_ms=1000*float(np.quantile(forward_times,.95)),decisions=len(transitions),
           fusion_two=sum(len(e['ingredients'])==1 for e in successes),fusion_three_plus=sum(len(e['ingredients'])>=2 for e in successes),core=evidence['core'],core_family=evidence['family'],
           actions=actions_count,entropy_mean=float(np.mean([a['entropy'] for t in turns for a in t['actions']])),outer_shopping_battles=0)
    except Exception:
        record.update(error=traceback.format_exc(),failed_state=env.inventory_state(),failed_raw_inventory=deepcopy(dict(items=env.items,storage=env.storage)),failed_progress=env.progress.observation(),failed_actions=trace if 'trace' in locals() else [],wall_s=time.monotonic()-start)
    if retain_transitions:record['_transitions']=transitions
    return record


_CTX=None;_MODEL=None;_NATIVE_S=0.;_INSTRUMENTED=False

def worker_setup(threads=1,ready=None):
    global _CTX,_MODEL,_INSTRUMENTED
    from backpack_v2 import purchase_lookahead_run as legacy
    legacy.worker_setup(threads);_CTX=legacy._CTX
    _MODEL=BuyingModelV3();_MODEL.eval()
    if not _INSTRUMENTED:
        from native_sim.sim import get_simulator
        sim=get_simulator();original=sim.run_diagnostic
        def timed(*args,**kwargs):
            global _NATIVE_S
            start=time.perf_counter()
            try:return original(*args,**kwargs)
            finally:_NATIVE_S+=time.perf_counter()-start
        sim.run_diagnostic=timed;_INSTRUMENTED=True
    if ready is not None:
        import os
        ready.put(os.getpid())

def worker_episode(job):
    scenario,weights,config,deterministic,retain,purpose=job
    if weights is None:
        return run_episode(RandomBuyFour(),scenario,ctx=_CTX,config=config,deterministic=False,retain_transitions=retain,purpose=purpose)
    _MODEL.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    return run_episode(_MODEL,scenario,ctx=_CTX,config=config,deterministic=deterministic,retain_transitions=retain,purpose=purpose)

class RandomBuyFour:
    """Evaluation control: uniformly buy up to four affordable offers, then end."""
    def __init__(self):
        self.round = None
        self.bought = 0
    def choose(self,g,a,mask,tokens,token_mask,*,rng=None,deterministic=False):
        from backpack_v2.buy_ppo_features import KINDS
        if self.round != float(g[0]):
            self.round = float(g[0]);self.bought = 0
        choices=np.flatnonzero(mask & (a[:,KINDS.index('buy')]>.5))
        if self.bought<4 and len(choices):
            index=int(choices[int(torch.randint(len(choices),(1,),generator=rng))]);self.bought+=1
            return index, -float(np.log(len(choices))), 0., float(np.log(len(choices)))
        index=int(np.flatnonzero(mask & (a[:,KINDS.index('end')]>.5))[0])
        return index,0.,0.,0.
