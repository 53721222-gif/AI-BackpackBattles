"""HumanPrior-guided Teacher & Behavioral Cloning warm-start for BuyingModelV4 (zero hardcoding)."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import random
import time
import traceback
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from backpack_v2.buy_ppo_env import apply_action, battle_step, finish_shop
from backpack_v2.buy_ppo_features import ACTION_DIM, EXTRA_NAMES, ITEM_DIM, KINDS
from backpack_v2.buy_ppo_geometry import incremental_seed as cheap_place, joint_seed as greedy_fusion
from backpack_v2.buy_ppo_v2_actions import TurnBudget, changed_fusion, offer_key
from backpack_v2.buy_ppo_v2_checkpoint import save as save_ckpt
from backpack_v2.buy_ppo_v4_features import FeatureBuilderV4
from backpack_v2.buy_ppo_v4_metrics import action_audit, metrics as base_metrics
from backpack_v2.buy_ppo_v4_model import BuyingModelV4
from backpack_v2.buy_ppo_v5_data import scenarios
from backpack_v2.buy_ppo_v6_env import SamplingConfigV6, action_context, action_target
from backpack_v2.buy_ppo_v6_train import terminal_reward
from backpack_v2.fusion_constraints import satisfied
from backpack_v2.fusion_protocol import uid
from backpack_v2.human_prior_data import PRIOR_DIR, ROOT
from backpack_v2.human_prior_model import PRIOR_GLOBAL_DIM, PRIOR_TOKEN_DIM, HumanPriorNet, PriorCatalog
from backpack_v2.live_shop_v5 import MultiLoadoutShopEnv
from backpack_v2.lns import score_boards_batch
from backpack_v2.persistent_effects import resolve_board
from backpack_v2.purchase_pool import seed_for
from backpack_v2.shop_runtime import ShopRuntime

OUT_M1 = ROOT / "output" / "backpack_v2" / "stage3_3a_v7_m1"
V6_PROTOCOL = ROOT / "output" / "backpack_v2" / "stage3_3a_v6" / "protocol.json"
V4_CKPT = ROOT / "output" / "backpack_v2" / "stage3_3a_v4" / "checkpoints" / "update-211.pt"

_EXTRA_BASE = len(KINDS) + 2 * ITEM_DIM
_IDX_R2_PROG = _EXTRA_BASE + EXTRA_NAMES.index("recipe2_progress")
_IDX_R3_PROG = _EXTRA_BASE + EXTRA_NAMES.index("recipe3_progress")
_IDX_COMP2 = _EXTRA_BASE + EXTRA_NAMES.index("completes2")
_IDX_COMP3 = _EXTRA_BASE + EXTRA_NAMES.index("completes3")
_IDX_SURR_DELTA = _EXTRA_BASE + EXTRA_NAMES.index("surrogate_delta")
_IDX_FITS = _EXTRA_BASE + EXTRA_NAMES.index("fits_inventory")
_IDX_BAG_WARN = ACTION_DIM


@dataclass(frozen=True)
class TeacherConfig:
    w_v4_early: float = 0.80
    w_v4_late: float = 0.30   # Temper v4's collapsed logit bias in mid/late game
    w_v4_pacing: float = 0.90 # Keep v4's reroll/lock/end pacing
    w_surr: float = 2.20      # Real surrogate_v4 delta on buy, sell, and fusion
    w_pot_logit: float = 1.80 # HumanPriorNet Master logit potential delta
    w_add: float = 0.15       # HumanPriorNet S_add z-score
    rating_norm: float = 0.90
    force_balanced_subclass: bool = True
    temperature: float = 0.08


class PriorTeacher:
    """Zero-hardcoding fast Teacher: tempered v4 pacing + surrogate_v4 (buy/sell/fusion) + HumanPriorNet."""

    def __init__(
        self,
        prior_ckpt: Path = PRIOR_DIR / "human_prior_v1.pt",
        v4_ckpt: Path = V4_CKPT,
        cfg: TeacherConfig = TeacherConfig(),
    ) -> None:
        self.cfg = cfg
        self.pcat = PriorCatalog()
        self.prior = HumanPriorNet()
        bundle = torch.load(prior_ckpt, map_location="cpu", weights_only=False)
        self.prior.load_state_dict(bundle["state_dict"])
        self.prior.eval()
        self.v4 = BuyingModelV4()
        v4_bundle = torch.load(v4_ckpt, map_location="cpu", weights_only=False)
        self.v4.load_state_dict(v4_bundle["buying_state_dict"])
        self.v4.eval()
        self._round_cand_cache: Dict[int, torch.Tensor] = {}
        for rnd in range(1, 19):
            pool = self.pcat.reaper_buyable_by_round[rnd]
            self._round_cand_cache[rnd] = torch.from_numpy(
                np.stack([self.pcat.static_vec[k] for k in pool])
            )

    def _encode_with_entry_map(self, env: MultiLoadoutShopEnv, items: Sequence[dict], storage: Sequence[dict]) -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[str, int], int]]:
        g, tok, _ = self.pcat.encode_board(
            items,
            storage=storage,
            round_no=env.progress.round,
            prior_wins=env.progress.wins,
            hearts=env.progress.hearts,
            stamina=env.base_stamina,
            rating_norm=self.cfg.rating_norm,
        )
        # Replicate token index mapping from PriorCatalog.encode_board order
        entry_map: Dict[Tuple[str, int], int] = {}
        cursor = 0
        for loc_name, loc_list in (("items", items), ("storage", storage)):
            for idx, e in enumerate(loc_list):
                entry_map[(loc_name, idx)] = cursor
                cursor += 1
                for gem in e.get("gems") or []:
                    if gem:
                        cursor += 1
        return g, tok, entry_map

    def _batch_pot_logits(self, boards: List[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        if not boards:
            return np.zeros(0, dtype=np.float32)
        bsz = len(boards)
        m_max = max(len(t) for _, t in boards)
        g_arr = np.stack([g for g, _ in boards]).astype(np.float32)
        t_arr = np.zeros((bsz, m_max, PRIOR_TOKEN_DIM), dtype=np.float32)
        tm = np.zeros((bsz, m_max), dtype=bool)
        for i, (_, tok) in enumerate(boards):
            m = len(tok)
            t_arr[i, :m] = tok
            tm[i, :m] = True
        with torch.no_grad():
            pot = self.prior.potential(
                torch.from_numpy(g_arr),
                torch.from_numpy(t_arr),
                torch.from_numpy(tm),
            ).clamp(1e-4, 1.0 - 1e-4)
        return np.log(pot.numpy() / (1.0 - pot.numpy()))

    def choose(
        self,
        env: MultiLoadoutShopEnv,
        builder: FeatureBuilderV4,
        obs,
        *,
        ctx,
        episode_idx: int = 0,
        rng: Optional[random.Random] = None,
        deterministic: bool = False,
    ) -> int:
        legal_indices = np.flatnonzero(obs.mask)
        if len(legal_indices) == 1:
            return int(legal_indices[0])

        rnd = env.progress.round
        state_now = resolve_board(env.inventory_state())
        try:
            placed_now = cheap_place(SimpleNamespace(inventory_state=lambda: state_now), 1, fill=False)
        except ValueError:
            placed_now = state_now
        cur_items = list(placed_now["items"])
        cur_storage = list(placed_now.get("storage", []))

        # Special R8 subclass selection: balanced across all 5 legal subclasses
        if env.special == "subclass":
            buy_idxs = [int(i) for i in legal_indices if obs.actions[i]["type"] == "buy"]
            if buy_idxs and self.cfg.force_balanced_subclass:
                return buy_idxs[episode_idx % len(buy_idxs)]

        with torch.no_grad():
            v4_logits, _ = self.v4(
                torch.from_numpy(obs.global_state).unsqueeze(0),
                torch.from_numpy(obs.candidates).unsqueeze(0),
                torch.from_numpy(obs.mask).unsqueeze(0),
                torch.from_numpy(obs.tokens).unsqueeze(0),
                torch.from_numpy(obs.token_mask).unsqueeze(0),
            )
            v4_logp = F.log_softmax(v4_logits[0], dim=-1).numpy()

        g0, tok0, _ = self.pcat.encode_board(
            cur_items,
            storage=(),
            round_no=rnd,
            prior_wins=env.progress.wins,
            hearts=env.progress.hearts,
            stamina=env.base_stamina,
            rating_norm=self.cfg.rating_norm,
        )
        with torch.no_grad():
            gt0 = torch.from_numpy(g0).unsqueeze(0)
            tt0 = torch.from_numpy(tok0).unsqueeze(0)
            tm0 = torch.ones((1, len(tok0)), dtype=torch.bool)
            w0, r18_0, board_repr, _ = self.prior.forward_value(gt0, tt0, tm0)

            pool_scores = self.prior.score_candidates(board_repr, self._round_cand_cache[rnd])[0]
            add_mean = float(pool_scores.mean())
            add_std = max(0.25, float(pool_scores.std()))

            cand_keys: List[str] = []
            for offer in env.offers:
                if offer and offer.item in self.pcat.static_vec:
                    cand_keys.append(offer.item)
            for _, recipe in builder.current_inventory["ready"]:
                fk = recipe["fused"]
                if fk in self.pcat.static_vec:
                    cand_keys.append(fk)
            cand_keys = list(dict.fromkeys(cand_keys))
            add_z: Dict[str, float] = {}
            if cand_keys:
                c_tensor = torch.from_numpy(np.stack([self.pcat.static_vec[k] for k in cand_keys]))
                c_scores = self.prior.score_candidates(board_repr, c_tensor)[0].numpy()
                for k, sc in zip(cand_keys, c_scores):
                    add_z[k] = float(np.clip((sc - add_mean) / add_std, -3.0, 3.0))

        ready_by_group = {}
        for grp, rec in builder.current_inventory["ready"]:
            gk = (grp["center_uid"], tuple(sorted(grp["ingredient_uids"])))
            ready_by_group[gk] = (grp, rec)

        base_board = resolve_board(dict(state_now, items=cur_items, storage=[]))
        surr_boards: List[dict] = [base_board]
        prior_inputs: List[Tuple[np.ndarray, np.ndarray]] = [(g0, tok0)]
        action_idx_map: Dict[int, int] = {}
        buy_slot_fits: Dict[int, bool] = {}

        for i in legal_indices:
            act = obs.actions[i]
            kind = act["type"]
            if kind == "buy":
                slot = act["slot"]
                offer = env.offers[slot]
                if not offer or offer.item not in self.pcat.static_vec:
                    continue
                entry = dict(id=offer.item, gems=[], instance_id=f"hyp:{slot}")
                proj = dict(state_now, items=list(state_now["items"]), storage=list(state_now.get("storage", [])) + [entry])
                try:
                    placed = cheap_place(SimpleNamespace(inventory_state=lambda: proj), 1, fill=False)
                    fits = len(placed.get("storage", [])) <= len(cur_storage)
                    p_items = placed["items"]
                except ValueError:
                    fits = False
                    p_items = cur_items
                buy_slot_fits[slot] = fits
                action_idx_map[int(i)] = len(surr_boards)
                surr_boards.append(resolve_board(dict(state_now, items=p_items, storage=[])))
                prior_inputs.append(
                    self.pcat.encode_board(
                        p_items, storage=(), round_no=rnd, prior_wins=env.progress.wins,
                        hearts=env.progress.hearts, stamina=env.base_stamina, rating_norm=self.cfg.rating_norm,
                    )[:2]
                )
            elif kind == "sell":
                loc, idx = act["location"], act["index"]
                entry = getattr(env, loc)[idx]
                held_rounds = rnd - builder.birth.get(uid(entry), rnd)
                sitem = env.catalog.items[entry["id"]]
                spec = self.pcat.sem.spec_of(entry["id"])
                if held_rounds <= 0 or (">" in sitem.shop) or (spec.is_bag and loc == "items"):
                    continue
                # Defer to top candidates below to keep batch fast
                pass
            elif kind == "active_fusions" and len(act["active_fusions"]) > len(env.active_fusions):
                diff_key = changed_fusion(env, act)
                if diff_key in ready_by_group:
                    grp, rec = ready_by_group[diff_key]
                    consumed_uids = {grp["center_uid"]}
                    for u_ing, part in zip(grp["ingredient_uids"], rec["parts"][1:]):
                        if not part.get("catalyst"):
                            consumed_uids.add(u_ing)
                    p_items = [e for e in cur_items if uid(e) not in consumed_uids]
                    fused_entry = dict(id=rec["fused"], gems=[], instance_id="hyp:fused")
                    proj = dict(state_now, items=p_items, storage=[fused_entry])
                    try:
                        placed = cheap_place(SimpleNamespace(inventory_state=lambda: proj), 1, fill=False)
                        p_items = placed["items"]
                    except ValueError:
                        p_items = p_items + [dict(fused_entry, at=[0, 0], r=0)]
                    action_idx_map[int(i)] = len(surr_boards)
                    surr_boards.append(resolve_board(dict(state_now, items=p_items, storage=[])))
                    prior_inputs.append(
                        self.pcat.encode_board(
                            p_items, storage=(), round_no=rnd, prior_wins=env.progress.wins,
                            hearts=env.progress.hearts, stamina=env.base_stamina, rating_norm=self.cfg.rating_norm,
                        )[:2]
                    )

        # Evaluate only top 6 sell candidates (all storage + oldest/cheapest non-bag items) for 3x speedup
        sell_cands = []
        for i in legal_indices:
            act = obs.actions[i]
            if act["type"] != "sell":
                continue
            loc, idx = act["location"], act["index"]
            entry = getattr(env, loc)[idx]
            held_rounds = rnd - builder.birth.get(uid(entry), rnd)
            sitem = env.catalog.items[entry["id"]]
            spec = self.pcat.sem.spec_of(entry["id"])
            if held_rounds <= 0 or (">" in sitem.shop) or (spec.is_bag and loc == "items"):
                continue
            prio = (10.0 if loc == "storage" else 0.0) + 0.1 * held_rounds - 0.05 * sitem.price + float(v4_logp[i])
            sell_cands.append((prio, int(i), entry))
        sell_cands.sort(reverse=True)
        for _, si, entry in sell_cands[:6]:
            target_uid = uid(entry)
            p_items = [e for e in cur_items if uid(e) != target_uid]
            action_idx_map[si] = len(surr_boards)
            surr_boards.append(resolve_board(dict(state_now, items=p_items, storage=[])))
            prior_inputs.append(
                self.pcat.encode_board(
                    p_items, storage=(), round_no=rnd, prior_wins=env.progress.wins,
                    hearts=env.progress.hearts, stamina=env.base_stamina, rating_norm=self.cfg.rating_norm,
                )[:2]
            )

        surr_scores, _ = score_boards_batch(base_board, surr_boards, self.pcat.sem, ctx.surrogate, ctx.surr_device)
        pot_logits = self._batch_pot_logits(prior_inputs)
        base_surr = float(surr_scores[0])
        base_pot = float(pot_logits[0])

        # Smooth transition from v4 early rhythm (R1-R4) to HumanPrior+Surrogate in R5-R18
        early_frac = max(0.0, min(1.0, (7 - rnd) / 5.0))
        w_v4_item = self.cfg.w_v4_late + (self.cfg.w_v4_early - self.cfg.w_v4_late) * early_frac
        late_alpha = 1.0 - 0.55 * early_frac

        scores = np.full(len(obs.actions), -1e9, dtype=np.float32)

        for i in legal_indices:
            act = obs.actions[i]
            kind = act["type"]
            row = obs.candidates[i]
            if kind in ("end", "reroll", "lock"):
                scores[i] = self.cfg.w_v4_pacing * float(v4_logp[i])
            elif kind == "buy":
                slot = act["slot"]
                offer = env.offers[slot]
                b_idx = action_idx_map.get(int(i))
                d_surr = float(np.tanh((float(surr_scores[b_idx]) - base_surr) / 2.0)) if b_idx is not None else float(row[_IDX_SURR_DELTA])
                dv_pot = (float(pot_logits[b_idx]) - base_pot) if b_idx is not None else 0.0
                sz = add_z.get(offer.item, 0.0) if offer else 0.0
                comp2 = float(row[_IDX_COMP2])
                comp3 = float(row[_IDX_COMP3])
                p3 = float(row[_IDX_R3_PROG])
                fits = buy_slot_fits.get(slot, float(row[_IDX_FITS]) > 0.5)
                is_bag = self.pcat.sem.spec_of(offer.item).is_bag if offer else False
                fit_pen = 1.5 if (not fits and not is_bag and comp2 < 0.5 and comp3 < 0.5) else 0.0
                scores[i] = (
                    w_v4_item * float(v4_logp[i])
                    + self.cfg.w_surr * d_surr
                    + late_alpha * (self.cfg.w_pot_logit * dv_pot + self.cfg.w_add * sz)
                    + 0.40 * comp2
                    + 1.05 * comp3
                    + 0.35 * p3
                    - fit_pen
                )
            elif kind == "active_fusions":
                if len(act["active_fusions"]) > len(env.active_fusions):
                    b_idx = action_idx_map.get(int(i))
                    d_surr = float(np.tanh((float(surr_scores[b_idx]) - base_surr) / 2.0)) if b_idx is not None else 0.0
                    dv_pot = (float(pot_logits[b_idx]) - base_pot) if b_idx is not None else 0.0
                    diff_key = changed_fusion(env, act)
                    parts_bonus = 0.25
                    sz = 0.0
                    if diff_key in ready_by_group:
                        _, rec = ready_by_group[diff_key]
                        sz = add_z.get(rec["fused"], 0.0)
                        parts_bonus = 0.90 if len(rec["parts"]) >= 3 else 0.30
                    scores[i] = (
                        w_v4_item * float(v4_logp[i])
                        + self.cfg.w_surr * d_surr
                        + self.cfg.w_pot_logit * dv_pot
                        + self.cfg.w_add * sz
                        + parts_bonus
                    )
                else:
                    scores[i] = self.cfg.w_v4_pacing * float(v4_logp[i]) - 0.5
            elif kind == "sell":
                loc, idx = act["location"], act["index"]
                entry = getattr(env, loc)[idx]
                held_rounds = rnd - builder.birth.get(uid(entry), rnd)
                sitem = env.catalog.items[entry["id"]]
                b_idx = action_idx_map.get(int(i))
                d_surr = float(np.tanh((float(surr_scores[b_idx]) - base_surr) / 2.0)) if b_idx is not None else 0.0
                dv_pot = (float(pot_logits[b_idx]) - base_pot) if b_idx is not None else 0.0
                if held_rounds <= 0 or (">" in sitem.shop) or b_idx is None:
                    scores[i] = -1e6
                else:
                    # Strong surrogate guard blocks selling key combat items (like the only weapon!)
                    scores[i] = (
                        w_v4_item * float(v4_logp[i])
                        + 1.5 * self.cfg.w_surr * d_surr
                        + self.cfg.w_pot_logit * dv_pot
                    )

        if deterministic or self.cfg.temperature <= 0.0 or env.special == "subclass":
            return int(legal_indices[int(np.argmax(scores[legal_indices]))])
        # Temperature-softmax sampling over legal actions near the best score
        legal_scores = scores[legal_indices] / self.cfg.temperature
        legal_scores = legal_scores - np.max(legal_scores)
        probs = np.exp(legal_scores)
        probs = probs / probs.sum()
        if rng is not None:
            r_val = rng.random()
            cdf = np.cumsum(probs)
            pos = int(np.searchsorted(cdf, r_val))
            return int(legal_indices[min(pos, len(legal_indices) - 1)])
        return int(legal_indices[int(np.argmax(scores[legal_indices]))])


_CTX = None
_TEACHER: Optional[PriorTeacher] = None
_MODEL: Optional[BuyingModelV4] = None


def _bc_worker_setup(threads: int = 1, prior_ckpt: str = "") -> None:
    global _CTX, _TEACHER, _MODEL
    torch.set_num_threads(threads)
    from backpack_v2 import purchase_lookahead_run as legacy
    legacy.worker_setup(threads)
    _CTX = legacy._CTX
    _TEACHER = PriorTeacher(Path(prior_ckpt) if prior_ckpt else (PRIOR_DIR / "human_prior_v1.pt"))
    _MODEL = BuyingModelV4()
    _MODEL.eval()


def run_teacher_episode(
    scenario,
    episode_idx: int,
    *,
    ctx,
    teacher: PriorTeacher,
    config: SamplingConfigV6 = SamplingConfigV6(placement_s=0.20, late_placement_s=0.50),
    deterministic: bool = False,
    retain_transitions: bool = True,
    purpose: str = "bc_teacher",
) -> dict:
    start = time.monotonic()
    env = MultiLoadoutShopEnv(seed=scenario.seed, loadout=scenario.loadout)
    env.require_purchase_evaluation_ready()
    builder = FeatureBuilderV4(ctx)
    py_rng = random.Random(seed_for("bc-teacher-act", scenario.seed))
    transitions = []
    turns = []
    actions_count: Dict[str, int] = {}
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
            for step in range(config.hard_actions + 1):
                obs = builder.observe_v2(env, ledger)
                index = teacher.choose(
                    env,
                    builder,
                    obs,
                    ctx=ctx,
                    episode_idx=episode_idx,
                    rng=py_rng,
                    deterministic=deterministic,
                )
                action = obs.actions[index]
                if not obs.mask[index]:
                    raise AssertionError("Teacher selected masked action")
                actions_count[action["type"]] = actions_count.get(action["type"], 0) + 1
                tr = dict(
                    g=obs.global_state,
                    a=obs.candidates,
                    mask=obs.mask,
                    tokens=obs.tokens,
                    token_mask=obs.token_mask,
                    index=index,
                    round=rnd,
                    reward=0.0,
                    done=False,
                    is_subclass=bool(env.special == "subclass"),
                )
                transitions.append(tr)
                trace.append(
                    dict(
                        action=deepcopy(action),
                        legal_count=int(obs.mask.sum()),
                        entropy=0.0,
                        step=step,
                        ledger=deepcopy(builder.last_budget),
                        target=action_target(env, action),
                        context=action_context(env, builder, action),
                        reward=0.0,
                        done=False,
                    )
                )
                if action["type"] == "end":
                    placement = finish_shop(
                        env,
                        panel,
                        ctx,
                        seed_for("placement", scenario.seed, rnd),
                        SimpleNamespace(mode=config.mode, placement_s=config.budget(rnd)),
                    )
                    groups = deepcopy(env.active_fusions)
                    board = env.end_shop()
                    plans = deepcopy(env.pending_fusions)
                    if not satisfied(board, groups) or len(groups) != len(plans):
                        raise AssertionError("Active fusion mismatch")
                    combat, reward, done, fusions = battle_step(
                        env, actual.board, seed_for("battle", scenario.seed, rnd), builder
                    )
                    battle_reward = float(reward)
                    bonus = (
                        terminal_reward(env.progress.rounds_played, env.progress.wins, env.progress.hearts)
                        if done
                        else 0.0
                    )
                    reward = battle_reward + bonus
                    tr.update(reward=reward, done=done)
                    trace[-1].update(reward=reward, done=done)
                    turns.append(
                        dict(
                            round=rnd,
                            before=before,
                            combat=combat,
                            reward=reward,
                            battle_reward=battle_reward,
                            terminal_bonus=bonus,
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
                        )
                    )
                    break
                ledger.record(env, action)
                apply_action(env, action, touched)
            else:
                raise AssertionError("Turn ledger did not terminate")

        # Compute GAE returns (gamma=1, lambda=0.95 across rounds) for critic BC target
        ret = 0.0
        for i in range(len(transitions) - 1, -1, -1):
            t = transitions[i]
            if t["done"]:
                ret = t["reward"]
            elif i + 1 < len(transitions) and t["round"] == transitions[i + 1]["round"]:
                ret = t["reward"] + ret
            else:
                ret = t["reward"] + 0.95 * ret
            t["return"] = float(ret)

        successes = [e for t in turns for e in t["successful_fusions"] if e["generated"]]
        from backpack_v2.purchase_rollout import niche_evidence
        evidence = niche_evidence(board, builder.final_stats)
        record.update(
            terminated=True,
            wins=env.progress.wins,
            rounds=env.progress.rounds_played,
            hearts=env.progress.hearts,
            score=env.score(),
            reward=sum(t["reward"] for t in transitions),
            terminal_bonus=terminal_reward(env.progress.rounds_played, env.progress.wins, env.progress.hearts),
            reason=env.progress.termination_reason,
            wall_s=time.monotonic() - start,
            r18_survived=env.progress.rounds_played == 18 and env.progress.hearts > 0,
            decisions=len(transitions),
            fusion_two=sum(len(e["ingredients"]) == 1 for e in successes),
            fusion_three_plus=sum(len(e["ingredients"]) >= 2 for e in successes),
            core=evidence["core"],
            core_family=evidence["family"],
            actions=actions_count,
            entropy_mean=0.0,
            forward_mean_ms=0.0,
        )
    except Exception:
        record.update(error=traceback.format_exc(), wall_s=time.monotonic() - start)
    if retain_transitions:
        record["_transitions"] = transitions
    return record


def _teacher_worker_episode(job):
    scenario, ep_idx, config, deterministic, retain, purpose = job
    return run_teacher_episode(
        scenario,
        ep_idx,
        ctx=_CTX,
        teacher=_TEACHER,
        config=config,
        deterministic=deterministic,
        retain_transitions=retain,
        purpose=purpose,
    )


def summarize_subclasses(rows: List[dict]) -> dict:
    from backpack_v2.shop_catalog import ShopCatalog
    cat = ShopCatalog()
    subclasses = {k for k, r in cat.raw.items() if r.get("shop", "").startswith("Reaper>")}
    sub_counts: Counter = Counter()
    zero_w = 0
    for r in rows:
        turns = r.get("turns") or []
        if len(turns) >= 8:
            items8 = {e["id"] for e in turns[7]["board"]["items"]}
            found = sorted(subclasses & items8)
            sub_counts[found[0] if len(found) == 1 else "none_or_multi"] += 1
        if turns:
            last_items = turns[-1]["board"]["items"]
            if not any("weapon" in cat.items[e["id"]].types for e in last_items):
                zero_w += 1
    return {
        "r8_subclasses": dict(sub_counts),
        "zero_weapon_end_boards": zero_w,
    }


def _save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def test_teacher_monitor() -> dict:
    OUT_M1.mkdir(parents=True, exist_ok=True)
    prot = json.loads(V6_PROTOCOL.read_text())
    cases = scenarios(prot["monitor_seeds"], "monitor", panel_size=16, loadouts=prot["monitor_loadouts"])
    cfg = SamplingConfigV6("evaluation", 2.0)
    ctx = multiprocessing.get_context("spawn")
    rows = []
    with ProcessPoolExecutor(
        max_workers=4,
        mp_context=ctx,
        initializer=_bc_worker_setup,
        initargs=(1, str(PRIOR_DIR / "human_prior_v1.pt")),
    ) as pool:
        futs = [
            pool.submit(_teacher_worker_episode, (c, i, cfg, True, False, "teacher_monitor"))
            for i, c in enumerate(cases)
        ]
        for fut in as_completed(futs):
            res = fut.result()
            if res["error"]:
                raise RuntimeError(res["error"])
            _save_json(OUT_M1 / "teacher_monitor" / f"{res['seed']}.json", res)
            rows.append(res)
    m = dict(base_metrics(rows), **summarize_subclasses(rows))
    _save_json(OUT_M1 / "teacher_monitor_16.json", m)
    print("Teacher 16-seed monitor:", json.dumps(m, ensure_ascii=False, indent=2), flush=True)
    return m


def _pack_transition(tr: dict) -> dict:
    return {
        "g": tr["g"].astype(np.float16),
        "a": tr["a"].astype(np.float16),
        "mask": tr["mask"],
        "tokens": tr["tokens"].astype(np.float16),
        "token_mask": tr["token_mask"],
        "index": int(tr["index"]),
        "return": float(tr["return"]),
        "is_subclass": bool(tr.get("is_subclass", False)),
    }


def generate_bc_dataset(n_episodes: int = 1024, workers: int = 6, shard_size: int = 64) -> dict:
    """Collect balanced BC trajectories on training_seeds (disjoint from monitor/confirmation)."""
    OUT_M1.mkdir(parents=True, exist_ok=True)
    shards_dir = OUT_M1 / "bc_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    prot = json.loads(V6_PROTOCOL.read_text())
    train_seeds = prot["training_seeds"][:n_episodes]
    assert not (set(train_seeds) & set(prot["monitor_seeds"]))
    assert not (set(train_seeds) & set(prot["confirmation_seeds"]))
    cases = scenarios(train_seeds, "training")
    cfg = SamplingConfigV6(placement_s=0.20, late_placement_s=0.50)

    t0 = time.monotonic()
    ctx = multiprocessing.get_context("spawn")
    all_rows = []
    shard_idx = 0
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_bc_worker_setup,
        initargs=(1, str(PRIOR_DIR / "human_prior_v1.pt")),
    ) as pool:
        for start in range(0, len(cases), shard_size):
            batch_cases = cases[start : start + shard_size]
            shard_path = shards_dir / f"shard_{shard_idx:03d}.pt"
            if shard_path.exists():
                shard_idx += 1
                continue
            futs = [
                pool.submit(
                    _teacher_worker_episode,
                    (c, start + j, cfg, False, True, "bc_collect"),
                )
                for j, c in enumerate(batch_cases)
            ]
            shard_trans = []
            batch_rows = []
            for fut in as_completed(futs):
                res = fut.result()
                if res["error"]:
                    raise RuntimeError(res["error"])
                trans = res.pop("_transitions")
                shard_trans.extend(_pack_transition(t) for t in trans)
                batch_rows.append(res)
            torch.save(shard_trans, shard_path)
            all_rows.extend(batch_rows)
            m_batch = base_metrics(batch_rows)
            print(
                f"BC shard {shard_idx:03d} ({start+len(batch_cases)}/{len(cases)} eps): "
                f"wins={m_batch['mean_wins']:.2f}, r18={m_batch['r18_survived']}/{len(batch_rows)}, "
                f"f3+={m_batch['fusion_three_plus']}, decisions={len(shard_trans)}, wall={time.monotonic()-t0:.1f}s",
                flush=True,
            )
            shard_idx += 1

    summary = {
        "n_episodes": n_episodes,
        "shards": shard_idx,
        "wall_s": time.monotonic() - t0,
        "collected_metrics": dict(base_metrics(all_rows), **summarize_subclasses(all_rows)) if all_rows else {},
    }
    _save_json(OUT_M1 / "bc_collect_summary.json", summary)
    return summary


def _collate_bc(rows: Sequence[dict], device: torch.device):
    bsz = len(rows)
    n_act = max(len(r["a"]) for r in rows)
    m_tok = max(len(r["tokens"]) for r in rows)
    g = np.stack([r["g"] for r in rows]).astype(np.float32)
    a = np.zeros((bsz, n_act, rows[0]["a"].shape[1]), dtype=np.float32)
    mask = np.zeros((bsz, n_act), dtype=bool)
    tok = np.zeros((bsz, m_tok, rows[0]["tokens"].shape[1]), dtype=np.float32)
    tmask = np.zeros((bsz, m_tok), dtype=bool)
    for i, r in enumerate(rows):
        na = len(r["a"])
        nt = len(r["tokens"])
        a[i, :na] = r["a"].astype(np.float32)
        mask[i, :na] = r["mask"]
        tok[i, :nt] = r["tokens"].astype(np.float32)
        tmask[i, :nt] = r["token_mask"]
    idx = torch.tensor([r["index"] for r in rows], dtype=torch.long, device=device)
    ret = torch.tensor([r["return"] for r in rows], dtype=torch.float32, device=device)
    sub = torch.tensor([2.5 if r.get("is_subclass") else 1.0 for r in rows], dtype=torch.float32, device=device)
    return (
        torch.from_numpy(g).to(device),
        torch.from_numpy(a).to(device),
        torch.from_numpy(mask).to(device),
        torch.from_numpy(tok).to(device),
        torch.from_numpy(tmask).to(device),
        idx,
        ret,
        sub,
    )


def train_bc_model(epochs: int = 8, batch_size: int = 256, lr: float = 5e-4, seed: int = 2027) -> dict:
    shards_dir = OUT_M1 / "bc_shards"
    shard_paths = sorted(shards_dir.glob("shard_*.pt"))
    if not shard_paths:
        raise FileNotFoundError("No BC shards found; run collect first")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = BuyingModelV4().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    val_shard = shard_paths[-1]
    train_shards = shard_paths[:-1]
    val_rows = torch.load(val_shard, map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    best_val_acc = -1.0
    ckpt_path = OUT_M1 / "bc_init.pt"

    for ep in range(1, epochs + 1):
        model.train()
        ep_pi = []
        ep_v = []
        shard_order = list(train_shards)
        rng.shuffle(shard_order)
        for sp in shard_order:
            rows = torch.load(sp, map_location="cpu", weights_only=False)
            order = rng.permutation(len(rows))
            for start in range(0, len(order), batch_size):
                batch = [rows[int(i)] for i in order[start : start + batch_size]]
                g, a, mask, tok, tmask, idx, ret, sub_w = _collate_bc(batch, device)
                logits, val = model(g, a, mask, tok, tmask)
                # Label smoothing keeps distribution non-degenerate for Milestone 2 KL anchor
                log_probs = F.log_softmax(logits, dim=-1)
                nll = -log_probs.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
                legal_cnt = mask.float().sum(-1).clamp_min(1.0)
                uniform_ce = -(log_probs.masked_fill(~mask, 0.0).sum(-1) / legal_cnt)
                ce = 0.96 * nll + 0.04 * uniform_ce
                loss_pi = (ce * sub_w).mean()
                loss_v = F.smooth_l1_loss(val, ret)
                loss = loss_pi + 0.10 * loss_v
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                ep_pi.append(float(loss_pi.detach()))
                ep_v.append(float(loss_v.detach()))
        sched.step()

        model.eval()
        correct = 0
        sub_correct = 0
        sub_total = 0
        total = 0
        ent_list = []
        with torch.no_grad():
            for start in range(0, len(val_rows), batch_size):
                batch = val_rows[start : start + batch_size]
                g, a, mask, tok, tmask, idx, ret, sub_w = _collate_bc(batch, device)
                logits, _ = model(g, a, mask, tok, tmask)
                pred = logits.argmax(-1)
                correct += int((pred == idx).sum())
                total += len(batch)
                is_sub = sub_w > 1.5
                if is_sub.any():
                    sub_correct += int((pred[is_sub] == idx[is_sub]).sum())
                    sub_total += int(is_sub.sum())
                ent_list.append(float(Categorical(logits=logits).entropy().mean()))
        val_acc = correct / max(1, total)
        sub_acc = sub_correct / max(1, sub_total)
        print(
            f"BC Epoch {ep:02d}/{epochs}: pi_loss={np.mean(ep_pi):.4f} v_loss={np.mean(ep_v):.4f} "
            f"| val_acc={val_acc:.4f} sub_acc={sub_acc:.3f} ent={np.mean(ent_list):.3f}",
            flush=True,
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            cpu_model = BuyingModelV4()
            cpu_model.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
            cpu_opt = torch.optim.Adam(cpu_model.parameters(), lr=4e-5)
            save_ckpt(
                ckpt_path,
                cpu_model,
                cpu_opt,
                rng,
                dict(
                    source="bc_v7",
                    epoch=ep,
                    val_acc=val_acc,
                    sub_acc=sub_acc,
                    shards=len(shard_paths),
                ),
            )

    summary = {"best_val_acc": best_val_acc, "wall_s": time.monotonic() - t0, "checkpoint": str(ckpt_path)}
    _save_json(OUT_M1 / "bc_train_summary.json", summary)
    return summary


def _eval_worker_setup(threads: int = 1) -> None:
    from backpack_v2.buy_ppo_v6_env import worker_setup
    worker_setup(threads)


def _eval_worker_episode(job):
    from backpack_v2.buy_ppo_v6_env import worker_episode
    return worker_episode(job)


def evaluate_bc_monitor(ckpt: Path = OUT_M1 / "bc_init.pt") -> dict:
    """Evaluate bc_init.pt deterministically on the 16-seed monitor set (2.0s placement)."""
    prot = json.loads(V6_PROTOCOL.read_text())
    cases = scenarios(prot["monitor_seeds"], "monitor", panel_size=16, loadouts=prot["monitor_loadouts"])
    bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = BuyingModelV4()
    model.load_state_dict(bundle["buying_state_dict"])
    model.eval()
    weights = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    cfg = SamplingConfigV6("evaluation", 2.0)

    ctx = multiprocessing.get_context("spawn")
    rows = []
    with ProcessPoolExecutor(
        max_workers=4,
        mp_context=ctx,
        initializer=_eval_worker_setup,
        initargs=(1,),
    ) as pool:
        futs = [pool.submit(_eval_worker_episode, (c, weights, cfg, True, False, "bc_monitor")) for c in cases]
        for fut in as_completed(futs):
            res = fut.result()
            if res["error"]:
                raise RuntimeError(res["error"])
            check = action_audit(res)
            if check["repeated_switches"] or check["immediate_inverse_pairs"]:
                raise AssertionError("Switch ledger violated")
            _save_json(OUT_M1 / "bc_monitor" / f"{res['seed']}.json", res)
            rows.append(res)
    m = dict(base_metrics(rows), **summarize_subclasses(rows))
    m["checkpoint_sha256"] = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    _save_json(OUT_M1 / "bc_monitor_16.json", m)
    print("BC 16-seed monitor:", json.dumps(m, ensure_ascii=False, indent=2), flush=True)
    return m


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["teacher-monitor", "collect", "train-bc", "eval-monitor", "all"])
    p.add_argument("--episodes", type=int, default=1024)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.cmd in ("teacher-monitor", "all"):
        test_teacher_monitor()
    if args.cmd in ("collect", "all"):
        generate_bc_dataset(n_episodes=args.episodes, workers=args.workers)
    if args.cmd in ("train-bc", "all"):
        train_bc_model()
    if args.cmd in ("eval-monitor", "all"):
        evaluate_bc_monitor()
