"""Complete-game lookahead evaluation, exact saved confirmation scenarios."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import time
import traceback

from backpack_v2.live_shop import LiveShopEnv
from backpack_v2.purchase_pool import OpponentRepository,Opponent,Scenario,seed_for
from backpack_v2.purchase_lookahead import LookaheadBuyer,MacroWeights,LookaheadConfig
from backpack_v2.purchase_policy import load_archived_buyer
from backpack_v2.purchase_rollout import niche_evidence
from backpack_v2.board_ops import assemble_for_sim
from backpack_v2.persistent_effects import resolve_board
from backpack_v2.shop_solver import place_inventory,physical_legal

ROOT=Path(__file__).resolve().parents[1]


def repository():
    repo=OpponentRepository(json.loads((ROOT/'output/backpack_v2/late119b/frozen/search-train.json').read_text()))
    repo.restore_history(json.loads((ROOT/'output/backpack_v2/stage3_2/prototype-v3/history-opponents.json').read_text()))
    return repo


def saved_confirmation(repo):
    rows=json.loads((ROOT/'output/backpack_v2/stage3_2/prototype-v3/confirmation-opponents.json').read_text())
    mapping={o.identifier:o for role in repo.human.values() for data in role.values() for o in data}
    mapping.update({o.identifier:o for data in repo.past.values() for o in data})
    scenarios=[]
    for row in rows:
        actual=tuple(mapping[key] for key in row['actual'])
        search=tuple(tuple(mapping[key] for key in panel) for panel in row['search'])
        scenarios.append(Scenario(row['seed'],actual,search))
    return tuple(scenarios)


def expand_panels(repo,scenarios,size=16):
    """Preserve saved fights and searches, adding distinct search-only cases."""
    expanded=[]
    for scenario in scenarios:
        panels=[]
        for rnd,(actual,panel) in enumerate(zip(scenario.actual,scenario.search),1):
            rows=list(panel);seen={o.identifier for o in rows}
            candidates=[o for o in repo.human['search'][rnd]
                        if o.identifier not in seen and o.group!=actual.group]
            rng=random.Random(seed_for('lookahead-panel-extension',scenario.seed,rnd))
            rows.extend(rng.sample(candidates,min(max(0,size-len(rows)),len(candidates))))
            panels.append(tuple(rows))
        expanded.append(Scenario(scenario.seed,scenario.actual,tuple(panels)))
    return tuple(expanded)


def run_game(label,scenario,*,ctx,config=LookaheadConfig(),weights=None,purpose='fitness',progress=None):
    from tools.purchase_baselines import BuyFourBaseline
    from native_sim.sim import get_simulator
    env=LiveShopEnv(seed=scenario.seed);env.require_purchase_evaluation_ready();start=time.monotonic()
    lookahead=label in ('pure','macro')
    actor=LookaheadBuyer(weights=weights,config=config,pure=label=='pure') if lookahead else BuyFourBaseline() if label=='random_buy4' else load_archived_buyer(
        ROOT/'output/backpack_v2/stage3_2/prototype-v3/frozen-archive.json',run_seed=scenario.seed,mode='champion')
    run=dict(seed=scenario.seed,label=label,purpose=purpose,weights=weights.identifier if weights else None,
             turns=[],error=None,terminated=False)
    try:
        while not env.progress.terminated:
            rnd=env.progress.round;panel=scenario.search[rnd-1];opponent=scenario.actual[rnd-1]
            if opponent.identifier in {o.identifier for o in panel}:raise AssertionError('Actual fight leaked into search')
            before=env.progress.observation();trace=[]
            for step in range(config.max_actions):
                if lookahead:
                    actions=actor.decide(env,panel,ctx=ctx,run_seed=scenario.seed,step=step)
                    trace.append(actor.decisions[-1])
                    if actions[0]['type']=='end':break
                else:
                    action=actor.choose(env.observe(),rng=random.Random(seed_for('actions',scenario.seed,rnd,step)),step=step,max_actions=config.max_actions)
                    trace.append(dict(actions=[action]))
                    if action['type']=='end':break
                    env.step(action)
            # The same final-placement interface/budget applies to all buyers.
            placement=place_inventory(env,[o.board for o in panel],ctx=ctx,seed=seed_for('placement',scenario.seed,rnd),
                speed='round',budget_s=config.final_budget_s)
            if not physical_legal(env.inventory_state()):raise AssertionError('Illegal final buying layout')
            board=env.end_shop();battle_seed=seed_for('battle',scenario.seed,rnd)
            env.fight_against(opponent.board,seed=battle_seed)
            run['turns'].append(dict(round=rnd,before=before,decisions=trace,placement=placement['shop_placement'],
                board=deepcopy(board),combat=deepcopy(env.combat_log[-1]),opponent=opponent.identifier,
                opponent_group=opponent.group,opponent_source=opponent.source,
                search_opponents=[o.identifier for o in panel],search_sources=[o.source for o in panel]))
            if progress:progress(run)
        if sum(env.rewards)!=env.progress.wins:raise AssertionError('Non-win reward entered the objective')
        result,log=get_simulator().run_diagnostic(assemble_for_sim(resolve_board(board)),assemble_for_sim(resolve_board(opponent.board)),
            seed=battle_seed,round_id=rnd,live_deferred=True,formal_ev_gate=500000,horizon_s=180)
        if result.timed_out or result.formal_ev_capped or bool(result.player_wins)!=env.combat_log[-1]['won']:
            raise RuntimeError('Passive final diagnostic did not match real battle')
        run.update(terminated=True,wins=env.progress.wins,score=env.score(),reward=sum(env.rewards),hearts=env.progress.hearts,
            rounds=env.progress.rounds_played,reason=env.progress.termination_reason,niche_evidence=niche_evidence(board,log),
            preview_errors=actor.preview_errors if lookahead else [],wall_s=time.monotonic()-start)
    except Exception:
        run.update(error=traceback.format_exc(),failed_state=env.inventory_state(),failed_progress=env.progress.observation(),
            failed_decisions=trace if 'trace' in locals() else [],wall_s=time.monotonic()-start)
    if progress:progress(run)
    return run


_CTX=None
def worker_setup(threads=2):
    global _CTX
    import torch
    from backpack_v2.solver import load_solver_context
    from backpack_v2.shop_solver import prepare_shop_solver
    from backpack_v2.purchase_potential import tables
    torch.set_num_threads(1)
    _CTX=load_solver_context(surrogate_ckpt=ROOT/'output/backpack_v2/checkpoints/surrogate_v4_best.pt',
        policy_ckpt=ROOT/'output/backpack_v2/checkpoints/policy_v4.pt',device='cpu',n_threads=threads,allow_missing=False)
    prepare_shop_solver();tables()


def worker_game(job):
    label,scenario,config,weights,purpose,path=job
    def progress(run):
        if path:
            p=Path(path);tmp=p.with_suffix('.writing');tmp.write_text(json.dumps(run,ensure_ascii=False)+'\n');tmp.replace(p)
    return run_game(label,scenario,ctx=_CTX,config=config,weights=weights,purpose=purpose,progress=progress)
