"""Complete real-life buying rollouts. No optimizer, archive update or training."""
from copy import deepcopy
import time,traceback
from backpack_v2.live_shop import LiveShopEnv
from backpack_v2.purchase_fast import FastLookaheadBuyer,FastBuyingConfig
from backpack_v2.purchase_pool import seed_for
from backpack_v2.shop_solver import physical_legal


def run_fast(scenario,*,ctx,config=FastBuyingConfig(),purpose='fitness',progress=None):
    env=LiveShopEnv(seed=scenario.seed);env.require_purchase_evaluation_ready();actor=FastLookaheadBuyer(config);start=time.monotonic()
    run=dict(seed=scenario.seed,label='fast_fusion',purpose=purpose,turns=[],error=None,terminated=False)
    try:
        while not env.progress.terminated:
            rnd=env.progress.round;panel=scenario.search[rnd-1];actual=scenario.actual[rnd-1];before=env.progress.observation();trace_start=len(actor.decisions)
            if any(o.identifier==actual.identifier or o.group==actual.group for o in panel):raise AssertionError('Actual opponent leaked into search')
            for step in range(config.max_actions):
                actions=actor.decide(env,panel,ctx=ctx,run_seed=scenario.seed,step=step)
                if actions[0]['type']=='end':break
            placement=actor.finish_round(env,panel,ctx=ctx,run_seed=scenario.seed)
            if not physical_legal(env.inventory_state()):raise AssertionError('Illegal fast buying board')
            groups=deepcopy(env.active_fusions);board=env.end_shop();plans=deepcopy(env.pending_fusions);ledger_start=len(env.ledger)
            env.fight_against(actual.board,seed=seed_for('battle',scenario.seed,rnd))
            successes=[e for e in env.ledger[ledger_start:] if e['event']=='fusion']
            if len(successes)!=len(plans) and not env.progress.terminated:
                # Original manual-crafting mode can postpone a ready recipe.
                if successes:raise AssertionError('Unexpected fusion settlement count')
            run['turns'].append(dict(round=rnd,before=before,decisions=deepcopy(actor.decisions[trace_start:]),placement=placement['shop_placement'],
                active_fusions=groups,pending_fusions=plans,successful_fusions=deepcopy(successes),board=deepcopy(board),combat=deepcopy(env.combat_log[-1]),
                opponent=actual.identifier,opponent_group=actual.group,opponent_source=actual.source,search_opponents=[o.identifier for o in panel],search_groups=[o.group for o in panel]))
            if progress:progress(run)
        if sum(env.rewards)!=env.progress.wins:raise AssertionError('Objective is not actual real wins')
        from native_sim.sim import get_simulator
        from backpack_v2.board_ops import assemble_for_sim
        from backpack_v2.persistent_effects import resolve_board
        result,log=get_simulator().run_diagnostic(assemble_for_sim(resolve_board(board)),assemble_for_sim(resolve_board(actual.board)),
            seed=seed_for('battle',scenario.seed,rnd),round_id=rnd,live_deferred=True,formal_ev_gate=500000,horizon_s=180)
        if result.timed_out or result.formal_ev_capped or bool(result.player_wins)!=env.combat_log[-1]['won']:
            raise AssertionError('Final passive diagnostic differs from actual combat')
        successes=[e for turn in run['turns'] for e in turn['successful_fusions']]
        run.update(terminated=True,wins=env.progress.wins,score=env.score(),reward=sum(env.rewards),hearts=env.progress.hearts,rounds=env.progress.rounds_played,
          reason=env.progress.termination_reason,wall_s=time.monotonic()-start,preview_errors=actor.preview_errors,
          fusion_successes=len(successes),fusion_two=sum(len(e['ingredients'])==1 for e in successes),fusion_three_plus=sum(len(e['ingredients'])>=2 for e in successes),
          fusion_catalyst=sum(bool(e['catalysts']) for e in successes),unlock_groups=sum(len(t['active_fusions']) for t in run['turns']),
          final_diagnostic_passed=True,native_preview_fights=sum(d['native_fights'] for d in actor.decisions))
    except Exception:
        run.update(error=traceback.format_exc(),failed_state=env.inventory_state(),failed_progress=env.progress.observation(),preview_errors=actor.preview_errors,wall_s=time.monotonic()-start)
    if progress:progress(run)
    return run


_CTX=None
def worker_setup(threads=2):
    global _CTX
    from backpack_v2 import purchase_lookahead_run as legacy
    legacy.worker_setup(threads);_CTX=legacy._CTX

def worker_fast(job):
    scenario,config,purpose,path=job
    def progress(run):
        if path:
            import json
            from pathlib import Path
            p=Path(path);tmp=p.with_suffix('.writing');tmp.write_text(json.dumps(run,ensure_ascii=False)+'\n');tmp.replace(p)
    return run_fast(scenario,ctx=_CTX,config=config,purpose=purpose,progress=progress)
