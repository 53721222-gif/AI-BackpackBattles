"""Complete native-combat buying episodes and generic observed niches."""
from collections import Counter,defaultdict
from copy import deepcopy
from dataclasses import dataclass
import random
import statistics
import time
import traceback

from backpack_v2.board_ops import assemble_for_sim
from backpack_v2.live_shop import LiveShopEnv
from backpack_v2.persistent_effects import resolve_board
from backpack_v2.purchase_policy import EvolutionPolicy
from backpack_v2.purchase_pool import epoch_of,seed_for
from backpack_v2.semantics import get_catalog
from backpack_v2.shop_solver import place_inventory,physical_legal


@dataclass(frozen=True)
class RolloutConfig:
    max_actions: int = 12
    placement_budget_s: float = .6
    diagnostic: bool = True

    def __post_init__(self):
        if not 1<=self.max_actions<=64 or not .3<=self.placement_budget_s<=1.5:
            raise ValueError('Invalid bounded buying/placement budget')


def niche_evidence(board,diagnostic):
    """A descriptor, never a quality/reward term or a build classifier.

Direct damage is measured. Opponent poison-time integral is labelled pressure,
not claimed as precisely attributed tick damage. Bags cannot monopolize the
equipment-core axis; bag effects still contribute to the source-family axis.
"""
    entries=assemble_for_sim(board)['items'];rows=diagnostic['items'];cat=get_catalog()
    direct=sum(row['damage'] for row in rows)
    poison=diagnostic['resources']['opponent']['time_integral'].get('poison',0.)
    family='poison_pressure' if poison>direct and poison>0 else 'direct' if direct>0 else 'attrition'
    candidates=[]
    for entry,row in zip(entries,rows):
        if cat.spec_of(entry['id']).is_bag:continue
        value=row['produced'].get('poison',0.) if family=='poison_pressure' else row['damage'] if family=='direct' else row['healing']+row['activations']
        candidates.append((value,entry['id']))
    core=max(candidates,key=lambda pair:(pair[0],pair[1]))[1] if candidates else '__no_equipment__'
    return dict(core=core,family=family,direct_damage=direct,poison_pressure=poison,
                note='poison pressure is an integral, not exact indirect damage attribution')


def run_episode(policy,scenario,*,ctx,config=RolloutConfig(),purpose='fitness',retain_turns=True):
    env=LiveShopEnv(seed=scenario.seed);env.require_purchase_evaluation_ready()
    start=time.monotonic();turns=[];actions=Counter();last=None
    record=dict(seed=scenario.seed,purpose=purpose,turns=turns,error=None,terminated=False)
    try:
        while not env.progress.terminated:
            rnd=env.progress.round;before=env.progress.observation();trace=[]
            for step in range(config.max_actions):
                obs=env.observe()
                action=policy.choose(obs,rng=random.Random(seed_for('actions',scenario.seed,rnd,step)),
                    step=step,max_actions=config.max_actions)
                trace.append(dict(action=deepcopy(action),scalars=list(obs['policy_scalars'])))
                actions[action['type']]+=1
                if action['type']=='end':break
                env.step(action)
            else:
                trace.append(dict(action=dict(type='end'),reason='finite_action_budget',scalars=list(env.observe()['policy_scalars'])))
                actions['end']+=1
            panel=scenario.search[rnd-1];opponent=scenario.actual[rnd-1]
            if opponent.identifier in {o.identifier for o in panel} or opponent.group in {o.group for o in panel}:
                raise AssertionError('Actual opponent leaked into the placement panel')
            placement=place_inventory(env,[o.board for o in panel],ctx=ctx,
                seed=seed_for('placement',scenario.seed,rnd),speed='quick',budget_s=config.placement_budget_s)
            if not physical_legal(env.inventory_state()):raise AssertionError('Illegal live buying board')
            board=env.end_shop();battle_seed=seed_for('battle',scenario.seed,rnd)
            env.fight_against(opponent.board,seed=battle_seed)
            combat=deepcopy(env.combat_log[-1])
            turn=dict(round=rnd,before=before,actions=trace,combat=combat,
                opponent=opponent.identifier,opponent_group=opponent.group,opponent_source=opponent.source,
                search_opponents=[o.identifier for o in panel],search_sources=[o.source for o in panel],
                placement=placement['shop_placement'],board=deepcopy(board))
            turns.append(turn);last=(board,opponent.board,battle_seed,combat)
        if sum(env.rewards)!=env.progress.wins:raise AssertionError('Fitness is not actual undiscounted total wins')
        record.update(terminated=True,wins=env.progress.wins,hearts=env.progress.hearts,
            rounds=env.progress.rounds_played,reason=env.progress.termination_reason,
            score=env.score(),reward=sum(env.rewards),gold=env.progress.gold,
            actions=dict(actions),wall_s=time.monotonic()-start)
        if config.diagnostic:
            from native_sim.sim import get_simulator
            board,opponent,battle_seed,combat=last
            result,log=get_simulator().run_diagnostic(assemble_for_sim(resolve_board(board)),
                assemble_for_sim(resolve_board(opponent)),seed=battle_seed,round_id=board['round'],
                live_deferred=True,formal_ev_gate=500000,horizon_s=180)
            if result.timed_out or result.formal_ev_capped or log['truncated_items']:
                raise RuntimeError('Incomplete source-family diagnostic')
            if bool(result.player_wins)!=combat['won'] or abs(result.combat_time-combat['combat_time'])>1e-8:
                raise AssertionError('Passive niche diagnostic changed the real battle')
            record['niche_evidence']=niche_evidence(board,log)
    except Exception:
        record.update(error=traceback.format_exc(),wall_s=time.monotonic()-start)
        record['failed_state']=env.inventory_state()
        record['failed_progress']=env.progress.observation()
        record['failed_actions']=trace if 'trace' in locals() else []
    if not retain_turns:record.pop('turns')
    return record


def evaluate(genome,scenarios,*,ctx,config=RolloutConfig(),purpose='fitness'):
    if not config.diagnostic:raise ValueError('MAP-Elites evaluation requires observed source-family diagnostics')
    runs=[run_episode(EvolutionPolicy(genome),s,ctx=ctx,config=config,purpose=purpose) for s in scenarios]
    errors=[dict(seed=r['seed'],error=r['error']) for r in runs if r['error']]
    terminal=not errors and all(r['terminated'] for r in runs)
    if not terminal:return dict(epoch=epoch_of(scenarios),errors=errors,all_terminal=False,runs=runs)
    counts=Counter((r['niche_evidence']['core'],r['niche_evidence']['family']) for r in runs)
    niche=min(counts,key=lambda k:(-counts[k],k))
    return dict(epoch=epoch_of(scenarios),quality=statistics.mean(r['score'] for r in runs),
        niche=list(niche),errors=[],all_terminal=True,runs=runs,
        quality_definition='mean terminal actual total wins, no gold/heart/novelty term')
