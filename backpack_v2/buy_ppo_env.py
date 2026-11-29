"""Real-life PPO sampling channel; actions have no outer combat lookahead."""
from copy import deepcopy
from dataclasses import dataclass
import time,traceback
import numpy as np
import torch
from backpack_v2.live_shop import LiveShopEnv
from backpack_v2.buy_ppo_features import FeatureBuilder,group_key
from backpack_v2.buy_ppo_model import CandidateActorCritic
from backpack_v2.buy_ppo_geometry import incremental_seed as cheap_place,joint_seed as greedy_fusion
from backpack_v2.fusion_constraints import satisfied,bodies
from backpack_v2.fusion_protocol import objects,match_original
from backpack_v2.gems import check_gem_inventory
from backpack_v2.shop_runtime import ShopRuntime
from backpack_v2.shop_solver import place_inventory,physical_legal
from backpack_v2.board_ops import assemble_for_sim
from backpack_v2.persistent_effects import resolve_board
from backpack_v2.purchase_pool import seed_for
from backpack_v2.run_rules import settle_battle


@dataclass(frozen=True)
class SamplingConfig:
    mode: str = 'rollout'
    placement_s: float = .20
    max_actions: int = 12
    def __post_init__(self):
        if self.mode not in ('rollout','evaluation'):raise ValueError('Unknown sampling mode')
        if self.mode=='rollout' and not .15<=self.placement_s<=.30:raise ValueError('Rollout placement must use .15-.30 seconds')
        if self.mode=='evaluation' and self.placement_s!=2.:raise ValueError('Formal evaluation uses the pinned 2-second placement')
        if not 1<=self.max_actions<=24:raise ValueError('Invalid finite shop horizon')


def reconcile_intents(env):
    """Selling or an original transformation can invalidate an old intention."""
    if not env.active_fusions:return
    rt=ShopRuntime(env);keep=[]
    with rt.active():
        rows=objects(rt)
        for group in env.active_fusions:
            ids=[group['center_uid']]+group['ingredient_uids']
            if all(u in rows for u in ids) and match_original(rows[ids[0]],[rows[u] for u in ids[1:]]) is not None:keep.append(group)
    if keep!=env.active_fusions:env.set_active_fusions(keep)


def apply_action(env,action,touched):
    if action['type']=='lock':
        offer=env.offers[action['slot']];touched.add((offer.data.get('_shop_uid') if offer.data else offer.item,action['locked']))
    if action['type']=='active_fusions':
        before=resolve_board(env.inventory_state());bare=cheap_place(env,1,fill=False)
        board=greedy_fusion(bare,action['active_fusions'],seconds=.025)
        if board is None:raise ValueError('Masked fusion became geometrically unavailable')
        check_gem_inventory(board,before);env.adopt_layout(board);env.set_active_fusions(action['active_fusions'])
    else:
        env.step(action);reconcile_intents(env)
        if env.active_fusions:
            before=resolve_board(env.inventory_state())
            if not physical_legal(before) or not satisfied(before,env.active_fusions):
                planned=greedy_fusion(cheap_place(env,1,fill=False),env.active_fusions,seconds=.04)
                if planned is None:raise ValueError('Transaction invalidated an active fusion')
                check_gem_inventory(planned,before);env.adopt_layout(planned)


def finish_shop(env,panel,ctx,seed,config):
    before=resolve_board(env.inventory_state())
    protected=deepcopy(before) if env.active_fusions and physical_legal(before) and satisfied(before,env.active_fusions) else cheap_place(env,seed,fill=not bool(env.active_fusions))
    if env.active_fusions:
        planned=greedy_fusion(protected,env.active_fusions,seed=seed,seconds=.04)
        if planned is None:raise ValueError('Chosen fusion has no preserved geometric seed')
        protected=planned
    check_gem_inventory(protected,before);env.adopt_layout(protected)
    result=place_inventory(env,[o.board for o in panel],ctx=ctx,seed=seed,speed='quick' if config.mode=='rollout' else 'round',
                           budget_s=config.placement_s,active_fusions=env.active_fusions)
    guard=False
    if env.active_fusions and not satisfied(env.inventory_state(),env.active_fusions):
        check_gem_inventory(protected,resolve_board(env.inventory_state()));env.adopt_layout(protected);guard=True
    if not physical_legal(env.inventory_state()):raise AssertionError('Illegal PPO terminal shop layout')
    result['shop_placement']['fusion_seed_guard']=guard
    return result


def battle_step(env,opponent,seed,builder):
    """One actual diagnostic fight, followed by unchanged original life/shop rules."""
    from native_sim.sim import get_simulator
    from native_sim.diagnostics import MAX_GROUPS
    board=resolve_board(env.inventory_state());player=assemble_for_sim(board);groups=[]
    for index,entry in enumerate(player['items']):
        profile=builder.table['resources']['items'][entry['id']];context='loose' if profile['is_gem'] else 'equipped'
        groups.extend(dict(g,item_index=index) for g in profile['consume_groups'] if g['context']==context)
    if len(groups)>MAX_GROUPS:raise ValueError('Resource diagnosis group ABI overflow')
    result,stats=get_simulator().run_diagnostic(player,assemble_for_sim(resolve_board(opponent)),groups=groups,horizon_s=15,
        seed=seed,round_id=env.progress.round,live_deferred=True,formal_ev_gate=500000,record_per_item=True)
    if result.timed_out or result.formal_ev_capped or stats['truncated_items']:raise RuntimeError('Incomplete actual PPO combat')
    before=env.progress;expected,reward,events=settle_battle(before,bool(result.player_wins));ledger_start=len(env.ledger)
    obs,actual_reward,done=env.settle(bool(result.player_wins))
    from dataclasses import replace
    if replace(env.progress,gold=expected.gold)!=expected or actual_reward!=float(result.player_wins):raise AssertionError('Real life/reward conservation failed')
    combat=dict(round=before.round,seed=seed,live_deferred=True,won=bool(result.player_wins),combat_time=float(result.combat_time),
        player_hp=float(result.player_hp),opponent_hp=float(result.opponent_hp),hearts_after=env.progress.hearts,wins_after=env.progress.wins,terminated=done)
    env.combat_log.append(combat);builder.update_log(board,stats,bool(result.player_wins))
    fusions=[deepcopy(e) for e in env.ledger[ledger_start:] if e['event']=='fusion']
    return combat,actual_reward,done,fusions


def snapshot_weights(model):return {k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}


def run_episode(model,scenario,*,ctx,config=SamplingConfig(),deterministic=False,retain_transitions=True,purpose='training'):
    env=LiveShopEnv(seed=scenario.seed);env.require_purchase_evaluation_ready();builder=FeatureBuilder(ctx)
    generator=torch.Generator().manual_seed(seed_for('ppo-action',scenario.seed));start=time.monotonic();transitions=[];turns=[];forward_times=[];features_s=0.;actions_count={};last_core='__none__';contrib={}
    record=dict(seed=scenario.seed,purpose=purpose,mode=config.mode,turns=turns,error=None,terminated=False)
    try:
        while not env.progress.terminated:
            rnd=env.progress.round;actual=scenario.actual[rnd-1];panel=scenario.search[rnd-1];before=env.progress.observation();touched=set();trace=[]
            if any(o.group==actual.group or o.identifier==actual.identifier for o in panel):raise AssertionError('Actual opponent leaked into search')
            for step in range(config.max_actions+1):
                observation=builder.observe(env,step,config.max_actions,touched)
                features_s+=observation.build_s;t0=time.perf_counter()
                index,logp,value,entropy=model.choose(observation.global_state,observation.candidates,observation.mask,rng=generator,deterministic=deterministic)
                forward_times.append(time.perf_counter()-t0);action=observation.actions[index]
                if not observation.mask[index]:raise AssertionError('Policy sampled a masked action')
                actions_count[action['type']]=actions_count.get(action['type'],0)+1
                transition=dict(g=observation.global_state,a=observation.candidates,mask=observation.mask,index=index,logp=logp,value=value,reward=0.,done=False)
                transitions.append(transition);trace.append(dict(action=deepcopy(action),legal_count=int(observation.mask.sum()),entropy=entropy,step=step))
                if action['type']=='end':
                    placement=finish_shop(env,panel,ctx,seed_for('placement',scenario.seed,rnd),config)
                    groups=deepcopy(env.active_fusions);board=env.end_shop();plans=deepcopy(env.pending_fusions)
                    if not satisfied(board,groups) or len(groups)!=len(plans):raise AssertionError('Active fusion does not match actual original ready plans')
                    combat,reward,done,fusions=battle_step(env,actual.board,seed_for('battle',scenario.seed,rnd),builder)
                    transition.update(reward=float(reward),done=done)
                    turns.append(dict(round=rnd,before=before,combat=combat,reward=reward,actions=trace,placement=placement['shop_placement'],
                        active_fusions=groups,pending_fusions=plans,successful_fusions=fusions,board=deepcopy(board),
                        opponent=actual.identifier,opponent_group=actual.group,search_opponents=[o.identifier for o in panel],search_groups=[o.group for o in panel]))
                    contrib=builder.contribution
                    break
                apply_action(env,action,touched)
            else:raise AssertionError('Shop action cap did not force a real end')
        if sum(t['reward'] for t in transitions)!=env.progress.wins or sum(env.rewards)!=env.progress.wins:raise AssertionError('Reward is not win-only undiscounted total')
        successes=[e for t in turns for e in t['successful_fusions'] if e['generated']]
        from backpack_v2.purchase_rollout import niche_evidence
        evidence=niche_evidence(board,builder.final_stats)
        from backpack_v2.semantics import get_catalog
        cat=get_catalog();candidates=[(row['damage']+row['healing'],key) for key,row in contrib.items() if key is not None]
        if candidates:
            best_uid=max(candidates)[1];last_core=next((e['id'] for e in board['items'] if e.get('instance_id')==best_uid),'__none__')
        record.update(terminated=True,wins=env.progress.wins,rounds=env.progress.rounds_played,hearts=env.progress.hearts,score=env.score(),
           reward=sum(t['reward'] for t in transitions),reason=env.progress.termination_reason,wall_s=time.monotonic()-start,
           feature_s=features_s,forward_mean_ms=1000*float(np.mean(forward_times)),forward_p95_ms=1000*float(np.quantile(forward_times,.95)),decisions=len(transitions),
           fusion_two=sum(len(e['ingredients'])==1 for e in successes),fusion_three_plus=sum(len(e['ingredients'])>=2 for e in successes),core=evidence['core'],core_family=evidence['family'],
           actions=actions_count,entropy_mean=float(np.mean([a['entropy'] for t in turns for a in t['actions']])),outer_shopping_battles=0)
    except Exception:
        record.update(error=traceback.format_exc(),failed_state=env.inventory_state(),failed_progress=env.progress.observation(),failed_actions=trace if 'trace' in locals() else [],wall_s=time.monotonic()-start)
    if retain_transitions:record['_transitions']=transitions
    return record


_CTX=None;_MODEL=None
def worker_setup(threads=1,ready=None):
    global _CTX,_MODEL
    from backpack_v2 import purchase_lookahead_run as legacy
    from backpack_v2.buy_ppo_features import GLOBAL_DIM,ACTION_DIM
    legacy.worker_setup(threads);_CTX=legacy._CTX
    _MODEL=CandidateActorCritic(GLOBAL_DIM,ACTION_DIM);_MODEL.eval()
    if ready is not None:
        import os
        ready.put(os.getpid())

def worker_episode(job):
    scenario,weights,config,deterministic,retain,purpose=job
    _MODEL.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    return run_episode(_MODEL,scenario,ctx=_CTX,config=config,deterministic=deterministic,retain_transitions=retain,purpose=purpose)
