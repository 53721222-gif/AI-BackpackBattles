"""V7 sampling: unchanged v6 tokens/actions/rules, plus dual-potential PBRS & R8 subclass flagging."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch

from backpack_v2.buy_ppo_env import SamplingConfig, apply_action, battle_step, finish_shop, snapshot_weights
from backpack_v2.buy_ppo_v2_actions import TurnBudget
from backpack_v2.buy_ppo_v4_features import FeatureBuilderV4
from backpack_v2.buy_ppo_v4_model import BuyingModelV4
from backpack_v2.buy_ppo_v6_env import SamplingConfigV6, action_context, action_target
from backpack_v2.buy_ppo_v6_train import terminal_reward
from backpack_v2.fusion_constraints import satisfied
from backpack_v2.human_prior_data import PRIOR_DIR
from backpack_v2.human_prior_model import HumanPriorNet, PriorCatalog
from backpack_v2.live_shop_v5 import MultiLoadoutShopEnv
from backpack_v2.lns import score_boards_batch
from backpack_v2.persistent_effects import resolve_board
from backpack_v2.purchase_pool import seed_for


def _dual_potential(prior: HumanPriorNet, pcat: PriorCatalog, ctx, board: dict, *, rnd: int, prior_wins: int, hearts: int) -> tuple[float, float, float]:
    """Compute bounded dual potential Phi(B) = 0.6 * V_human(B) + 0.4 * sigmoid(surrogate_v4(B) / 3)."""
    if prior is None or pcat is None:
        return 0.0, 0.0, 0.0
    g, tok, _ = pcat.encode_board(
        board.get("items") or [],
        storage=(),
        round_no=rnd,
        prior_wins=prior_wins,
        hearts=hearts,
        stamina=float(board.get("snapshot_stamina", 5.0)),
        rating_norm=0.90,
    )
    with torch.no_grad():
        v_hum = float(
            prior.potential(
                torch.from_numpy(g).unsqueeze(0),
                torch.from_numpy(tok).unsqueeze(0),
                torch.ones((1, len(tok)), dtype=torch.bool),
            )[0]
        )
    resolved = resolve_board(board)
    surr_vals, _ = score_boards_batch(resolved, [resolved], pcat.sem, ctx.surrogate, ctx.surr_device)
    v_surr = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, float(surr_vals[0]) / 3.0))))
    phi = 0.6 * v_hum + 0.4 * v_surr
    return float(phi), float(v_hum), float(v_surr)


def run_episode(
    model,
    scenario,
    *,
    ctx,
    config: SamplingConfigV6 = SamplingConfigV6(),
    deterministic: bool = False,
    retain_transitions: bool = True,
    purpose: str = "training",
    prior: HumanPriorNet | None = None,
    pcat: PriorCatalog | None = None,
):
    start = time.monotonic()
    native_start = _NATIVE_S
    early_placement_s = 0.0
    late_placement_s = 0.0
    placement_s = 0.0
    battle_s = 0.0
    transaction_s = 0.0
    env = MultiLoadoutShopEnv(seed=scenario.seed, loadout=scenario.loadout)
    env.require_purchase_evaluation_ready()
    builder = FeatureBuilderV4(ctx)
    generator = torch.Generator().manual_seed(seed_for("ppo-action", scenario.seed))
    transitions = []
    turns = []
    forward_times = []
    features_s = 0.0
    actions_count = {}
    last_core = "__none__"
    contrib = {}
    prev_phi = None
    record = dict(
        seed=scenario.seed,
        loadout=scenario.loadout,
        purpose=purpose,
        mode=config.mode,
        turns=turns,
        error=None,
        terminated=False,
    )
    try:
        while not env.progress.terminated:
            rnd = env.progress.round
            actual = scenario.actual[rnd - 1]
            panel = scenario.search[rnd - 1]
            before = env.progress.observation()
            touched = set()
            trace = []
            ledger = TurnBudget(config.max_actions, config.switch_actions, config.hard_actions)
            if any(o.group == actual.group or o.identifier == actual.identifier for o in panel):
                raise AssertionError("Actual opponent leaked into search")
            for step in range(config.hard_actions + 1):
                observation = builder.observe_v2(env, ledger)
                features_s += observation.build_s
                t0 = time.perf_counter()
                index, logp, value, entropy = model.choose(
                    observation.global_state,
                    observation.candidates,
                    observation.mask,
                    observation.tokens,
                    observation.token_mask,
                    rng=generator,
                    deterministic=deterministic,
                )
                forward_times.append(time.perf_counter() - t0)
                action = observation.actions[index]
                if not observation.mask[index]:
                    raise AssertionError("Policy sampled a masked action")
                actions_count[action["type"]] = actions_count.get(action["type"], 0) + 1
                transition = dict(
                    g=observation.global_state,
                    a=observation.candidates,
                    mask=observation.mask,
                    index=index,
                    logp=logp,
                    value=value,
                    reward=0.0,
                    shaping_reward=0.0,
                    done=False,
                    round=rnd,
                    tokens=observation.tokens,
                    token_mask=observation.token_mask,
                    is_subclass=bool(env.special == "subclass"),
                )
                transitions.append(transition)
                trace.append(
                    dict(
                        action=deepcopy(action),
                        legal_count=int(observation.mask.sum()),
                        entropy=entropy,
                        step=step,
                        ledger=deepcopy(builder.last_budget),
                        target=action_target(env, action),
                        context=action_context(env, builder, action),
                        reward=0.0,
                        done=False,
                    )
                )
                if action["type"] == "end":
                    phase_start = time.perf_counter()
                    placement = finish_shop(
                        env,
                        panel,
                        ctx,
                        seed_for("placement", scenario.seed, rnd),
                        SimpleNamespace(mode=config.mode, placement_s=config.budget(rnd)),
                    )
                    duration = time.perf_counter() - phase_start
                    placement_s += duration
                    if rnd <= 10:
                        early_placement_s += duration
                    else:
                        late_placement_s += duration
                    groups = deepcopy(env.active_fusions)
                    board = env.end_shop()
                    plans = deepcopy(env.pending_fusions)
                    if not satisfied(board, groups) or len(groups) != len(plans):
                        raise AssertionError("Active fusion does not match actual original ready plans")

                    phi_t, v_hum_t, v_surr_t = _dual_potential(
                        prior,
                        pcat,
                        ctx,
                        board,
                        rnd=rnd,
                        prior_wins=before["wins"],
                        hearts=before["hearts"],
                    )
                    shaping = 0.0 if (prev_phi is None or prior is None) else (phi_t - prev_phi)
                    prev_phi = phi_t

                    phase_start = time.perf_counter()
                    combat, reward, done, fusions = battle_step(
                        env, actual.board, seed_for("battle", scenario.seed, rnd), builder
                    )
                    battle_s += time.perf_counter() - phase_start
                    battle_reward = float(reward)
                    bonus = (
                        terminal_reward(env.progress.rounds_played, env.progress.wins, env.progress.hearts)
                        if done
                        else 0.0
                    )
                    reward = battle_reward + bonus
                    transition.update(reward=reward, shaping_reward=float(shaping), done=done)
                    trace[-1].update(reward=reward, done=done)
                    turns.append(
                        dict(
                            round=rnd,
                            before=before,
                            combat=combat,
                            reward=reward,
                            battle_reward=battle_reward,
                            terminal_bonus=bonus,
                            shaping_reward=float(shaping),
                            dual_phi=phi_t,
                            v_human=v_hum_t,
                            v_surr=v_surr_t,
                            placement_budget_s=config.budget(rnd),
                            actions=trace,
                            placement=placement["shop_placement"],
                            active_fusions=groups,
                            pending_fusions=plans,
                            successful_fusions=fusions,
                            board=deepcopy(board),
                            resource_shortage=builder.last_shortage.tolist(),
                            stamina_failure=builder.last.get("stamina", 0.0),
                            budget=deepcopy(builder.last_budget),
                            opponent=actual.identifier,
                            opponent_group=actual.group,
                            search_opponents=[o.identifier for o in panel],
                            search_groups=[o.group for o in panel],
                        )
                    )
                    contrib = builder.contribution
                    break
                ledger.record(env, action)
                phase_start = time.perf_counter()
                apply_action(env, action, touched)
                transaction_s += time.perf_counter() - phase_start
            else:
                raise AssertionError("Turn ledger did not terminate shopping")

        if (
            sum(t["reward"] for t in transitions)
            != env.progress.wins + terminal_reward(env.progress.rounds_played, env.progress.wins, env.progress.hearts)
            or sum(env.rewards) != env.progress.wins
        ):
            raise AssertionError("Real rank reward audit failed")
        successes = [e for t in turns for e in t["successful_fusions"] if e["generated"]]
        from backpack_v2.purchase_rollout import niche_evidence

        evidence = niche_evidence(board, builder.final_stats)
        candidates = [(row["damage"] + row["healing"], key) for key, row in contrib.items() if key is not None]
        if candidates:
            best_uid = max(candidates)[1]
            last_core = next((e["id"] for e in board["items"] if e.get("instance_id") == best_uid), "__none__")
        record.update(
            terminated=True,
            wins=env.progress.wins,
            rounds=env.progress.rounds_played,
            hearts=env.progress.hearts,
            score=env.score(),
            reward=sum(t["reward"] for t in transitions),
            shaping_total=sum(t["shaping_reward"] for t in transitions),
            reason=env.progress.termination_reason,
            wall_s=time.monotonic() - start,
            r18_survived=env.progress.rounds_played == 18 and env.progress.hearts > 0,
            placement_s=placement_s,
            placement_early_s=early_placement_s,
            placement_late_s=late_placement_s,
            native_diagnostic_s=_NATIVE_S - native_start,
            battle_and_settlement_s=battle_s,
            transaction_s=transaction_s,
            terminal_bonus=terminal_reward(env.progress.rounds_played, env.progress.wins, env.progress.hearts),
            feature_s=features_s,
            forward_mean_ms=1000 * float(np.mean(forward_times)),
            forward_p95_ms=1000 * float(np.quantile(forward_times, 0.95)),
            decisions=len(transitions),
            fusion_two=sum(len(e["ingredients"]) == 1 for e in successes),
            fusion_three_plus=sum(len(e["ingredients"]) >= 2 for e in successes),
            core=evidence["core"],
            core_family=evidence["family"],
            actions=actions_count,
            entropy_mean=float(np.mean([a["entropy"] for t in turns for a in t["actions"]])),
            outer_shopping_battles=0,
        )
    except Exception:
        record.update(
            error=traceback.format_exc(),
            failed_state=env.inventory_state(),
            failed_raw_inventory=deepcopy(dict(items=env.items, storage=env.storage)),
            failed_progress=env.progress.observation(),
            failed_actions=trace if "trace" in locals() else [],
            wall_s=time.monotonic() - start,
        )
    if retain_transitions:
        record["_transitions"] = transitions
    return record


_CTX = None
_MODEL = None
_PRIOR = None
_PCAT = None
_NATIVE_S = 0.0
_INSTRUMENTED = False


def worker_setup(threads: int = 1, ready=None, prior_ckpt: str = "") -> None:
    global _CTX, _MODEL, _PRIOR, _PCAT, _INSTRUMENTED
    torch.set_num_threads(threads)
    from backpack_v2 import purchase_lookahead_run as legacy

    legacy.worker_setup(threads)
    _CTX = legacy._CTX
    _MODEL = BuyingModelV4()
    _MODEL.eval()
    ckpt_path = Path(prior_ckpt) if prior_ckpt else (PRIOR_DIR / "human_prior_v2.pt")
    if ckpt_path.exists():
        _PCAT = PriorCatalog()
        _PRIOR = HumanPriorNet()
        _PRIOR.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"])
        _PRIOR.eval()
    if not _INSTRUMENTED:
        from native_sim.sim import get_simulator

        sim = get_simulator()
        original = sim.run_diagnostic

        def timed(*args, **kwargs):
            global _NATIVE_S
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                _NATIVE_S += time.perf_counter() - start

        sim.run_diagnostic = timed
        _INSTRUMENTED = True
    if ready is not None:
        import os

        ready.put(os.getpid())


def worker_episode(job):
    scenario, weights, config, deterministic, retain, purpose = job
    _MODEL.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    return run_episode(
        _MODEL,
        scenario,
        ctx=_CTX,
        config=config,
        deterministic=deterministic,
        retain_transitions=retain,
        purpose=purpose,
        prior=_PRIOR,
        pcat=_PCAT,
    )
