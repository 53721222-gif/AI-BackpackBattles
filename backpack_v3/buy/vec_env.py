"""High-Throughput Vectorized 64-Env Reaper Shop Environment + Bronze-to-Master+ Ladder Manager.

Synchronously batches:
1. BuyTransformerV1 inference across all active shopping envs in 1 bf16 GPU call (~0.8ms)
2. End-of-shop placement across all N envs in 1 BatchDirectPlacer lockstep GPU pass (~25-45ms/board)
3. Battle simulation across all N envs in 1 18-thread v0.7.6 C++ batch (~2ms total for 64×5 fights!)
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from backpack_v3 import ROOT
from backpack_v3.batch_direct import BatchDirectPlacer
from backpack_v3.buy.buy_model import (
    ACT_BUY_START,
    ACT_CRAFT_START,
    ACT_END_SHOP,
    ACT_LOCK_START,
    ACT_REROLL,
    ACT_SELL_START,
    ACT_SHOPMOD_START,
    ShopEncoder,
)
from backpack_v3.buy.buy_model_v2 import ACT_LIQ_BUY_START, ShopEncoderV2
from backpack_v3.buy.fast_shop import FastShopEnv
from backpack_v3.buy.ladder_rules import AuthenticMatchmaker, episode_rating_deltas
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.legality import verify_board_against_source
from backpack_v3.sim_backend import PackedOpponentCache, assemble_for_sim_v3, get_v3_simulator

LADDER_TIERS = ("bronze", "silver", "gold", "platinum", "diamond", "master_plus")


class LadderOpponentBank:
    """Strictly leak-free ranked ladder opponent bank (Bronze -> Master+) with pre-packed C++ handles."""

    def __init__(self, split: str = "train", bank_dir: Optional[Path] = None):
        self.cat = get_catalog_v3()
        self.sim = get_v3_simulator()
        self.cache = PackedOpponentCache(self.sim, self.cat.bag_keys)
        self.split = split
        bdir = bank_dir or (ROOT / "output" / "backpack_v3" / "buy" / "ladder_opponents")

        # opps[tier_name][round_int] = list of board dicts
        def _group_by_round(boards_or_dict) -> Dict[int, List[dict]]:
            if isinstance(boards_or_dict, dict):
                return {int(r): list(bs) for r, bs in boards_or_dict.items()}
            grouped: Dict[int, List[dict]] = {}
            for b in boards_or_dict:
                grouped.setdefault(int(b.get("round", 1)), []).append(b)
            return grouped

        self.opps: Dict[str, Dict[int, List[dict]]] = {}
        self.complete_runs = (bdir / "manifest.json").exists() and (bdir / "train.json").exists()
        if self.complete_runs:
            manifest = json.loads((bdir / "manifest.json").read_bytes())
            if split not in ("train", "dev", "test", "dynamic") or any(manifest["zero_leakage"].values()):
                raise ValueError("Unknown split or overlapping banks")
            info = manifest["splits"][split]
            if split in ("test", "dynamic"):
                for tier in ("diamond", "master_plus"):
                    if not all(info["coverage"].get(tier, {}).get(str(r)) for r in range(1, 19)):
                        raise ValueError(f"Insufficient {tier} coverage in {split}")
            data = (bdir / (split + ".json")).read_bytes()
            if hashlib.sha256(data).hexdigest() != info["sha256"]:
                raise ValueError("Opponent bank checksum mismatch")
            for t, rows in json.loads(data).items():
                self.opps[t] = _group_by_round(rows)
        elif split == "train":
            for t in LADDER_TIERS:
                raw = json.loads((bdir / f"{t}.json").read_text(encoding="utf-8"))
                self.opps[t] = _group_by_round(raw)
        elif split == "dev":
            raw = json.loads((bdir / "dev_confirm_by_tier.json").read_text(encoding="utf-8"))
            for t in LADDER_TIERS:
                self.opps[t] = _group_by_round(raw.get(t, []))
        else:
            raise ValueError(f"Unknown split={split}")

    def sample_opponents(
        self,
        tier_idx: int,
        round_num: int,
        k: int,
        rng: random.Random,
        *,
        prior_mix: float = 0.15,
        tier_mix_probs: Optional[Sequence[Tuple[int, float]]] = None,
    ) -> List[dict]:
        tier_idx = max(0, min(len(LADDER_TIERS) - 1, int(tier_idx)))
        out = []
        for i in range(k):
            if tier_mix_probs:
                r_u = rng.random()
                acc = 0.0
                ti = tier_mix_probs[-1][0]
                for cand_t, p_t in tier_mix_probs:
                    acc += float(p_t)
                    if r_u <= acc:
                        ti = int(cand_t)
                        break
            elif tier_idx > 0 and prior_mix > 0.0 and rng.random() < prior_mix:
                ti = rng.randrange(tier_idx)
            else:
                ti = tier_idx
            tname = LADDER_TIERS[ti]
            pool = self.opps[tname].get(round_num)
            if not pool:
                # Fallback to nearest available round or lower tier
                for alt_ti in range(ti, -1, -1):
                    pool = self.opps[LADDER_TIERS[alt_ti]].get(round_num)
                    if pool:
                        break
            if not pool:
                for alt_r in range(round_num, 0, -1):
                    pool = self.opps[tname].get(alt_r)
                    if pool:
                        break
            out.append(pool[rng.randrange(len(pool))])
        return out

    def get_handle(self, opp: dict):
        return self.cache.get(opp)


class VecReaperShopEnv:
    """N parallel FastShopEnv('Reaper') environments with round-synchronous GPU placement & C++ combat."""

    def __init__(
        self,
        n_envs: int,
        placer: BatchDirectPlacer,
        opp_bank: LadderOpponentBank,
        *,
        character: str = "Reaper",
        tier_idx: int = 0,
        prior_mix: float = 0.15,
        tier_mix_probs: Optional[Sequence[Tuple[int, float]]] = None,
        force_symmetric: bool = False,
        k_per_state: int = 6,
        lns_waves: int = 1,
        repairs_per_wave: int = 4,
        late_placement_round: int = 99,
        late_k: int = 12,
        late_waves: int = 2,
        late_repairs: int = 6,
        late_bag_polish: bool = True,
        aux_fights: int = 5,
        n_sim_threads: int = 18,
        alpha_pbrs: float = 0.12,
        clear_10_bonus: float = 2.0,
        surv_win_bonus: float = 0.30,
        win_15_bonus: float = 0.0,
        survive_18_bonus: float = 0.0,
        use_wr_reward: bool = False,
        late_wr_bonus: float = 0.0,
        late_wr_start_round: int = 8,
        immortal_18: bool = False,
        immortal_18_frac: float = 0.0,
        late_weight_base: float = 0.0,
        late_weight_scale: float = 0.0,
        late_weight_power: float = 1.8,
        forced_subclass_prob: float = 0.0,
        subclass_quota_round_robin: bool = False,
        authentic_rating: Optional[float] = None,
        net_rt_reward_coef: float = 0.0,
        use_v2_encoder: bool = False,
        terminal_only: bool = False,
        base_seed: int = 10000,
    ):
        self.n_envs = int(n_envs)
        self.placer = placer
        self.rerank_bank = None
        self.opp_bank = opp_bank
        self.cat = get_catalog_v3()
        self.sim = get_v3_simulator()
        self.use_v2_encoder = bool(use_v2_encoder)
        self.terminal_only = terminal_only
        self.encoder = ShopEncoderV2(character, cat=self.cat) if self.use_v2_encoder else ShopEncoder(character, cat=self.cat)
        self.character = character

        self.tier_idx = int(tier_idx)
        self.prior_mix = float(prior_mix)
        self.tier_mix_probs = list(tier_mix_probs) if tier_mix_probs else None
        self.force_symmetric = bool(force_symmetric)
        self.k_per_state = int(k_per_state)
        self.lns_waves = int(lns_waves)
        self.repairs_per_wave = int(repairs_per_wave)
        self.late_placement_round = int(late_placement_round)
        self.late_k = int(late_k)
        self.late_waves = int(late_waves)
        self.late_repairs = int(late_repairs)
        self.late_bag_polish = bool(late_bag_polish)
        self.aux_fights = max(1, int(aux_fights))
        self.n_sim_threads = int(n_sim_threads)
        self.alpha_pbrs = float(alpha_pbrs)
        self.clear_10_bonus = float(clear_10_bonus)
        self.surv_win_bonus = float(surv_win_bonus)
        self.win_15_bonus = float(win_15_bonus)
        self.survive_18_bonus = float(survive_18_bonus)
        self.use_wr_reward = bool(use_wr_reward)
        self.late_wr_bonus = float(late_wr_bonus)
        self.late_wr_start_round = int(late_wr_start_round)
        self.immortal_18 = bool(immortal_18)
        self.immortal_18_frac = float(immortal_18_frac)
        self.late_weight_base = float(late_weight_base)
        self.late_weight_scale = float(late_weight_scale)
        self.late_weight_power = float(late_weight_power)
        self.forced_subclass_prob = float(forced_subclass_prob)
        self.subclass_quota_round_robin = bool(subclass_quota_round_robin)
        self._rr_sub_cursor = 0
        self.authentic_rating = None if authentic_rating is None else float(authentic_rating)
        self.net_rt_reward_coef = float(net_rt_reward_coef)
        self.auth_mm = AuthenticMatchmaker(opp_bank, cache_size=500) if authentic_rating is not None else None

        self._seed_counter = int(base_seed)
        self.rng = random.Random(base_seed ^ 0x5A5A5A)

        # Build N persistent FastShopEnv instances (note: ShopRuntime is fast after 1st compilation!)
        self.envs: List[FastShopEnv] = []
        for i in range(self.n_envs):
            self._seed_counter += 1
            self.envs.append(FastShopEnv(character, seed=self._seed_counter))

        # Per-env round & episode tracking state
        self._init_trackers()

    # Only used between rounds. Action caches are rebuilt when encode_env runs.
    _round_fields = ("last_won", "last_surr_score", "storage_age", "acquired_round",
                     "cached_delta_v", "ep_stats", "forced_subclass_idx")

    def round_snapshot(self, i):
        import copy
        if self.actions_this_round[i] or self.envs[i].phase != "shop":
            raise ValueError("Not at a round boundary")
        return {"shop": self.envs[i].snapshot(),
                "state": {k: copy.deepcopy(getattr(self, k)[i]) for k in self._round_fields}}

    def restore_round(self, i, state, reseed=None):
        import copy
        env = self.envs[i]
        env.restore(state["shop"], reseed=reseed)
        for name in self._round_fields:
            getattr(self, name)[i] = copy.deepcopy(state["state"][name])
        self.actions_this_round[i] = self.craft_toggled_count[i] = self.liq_buys_this_round[i] = 0
        self.locked_toggled_slots[i].clear()
        self.shop_mod_toggled_uids[i].clear()
        self.bought_this_round_uids[i].clear()
        self.cached_craftables[i] = env.list_craftable_recipes(max_groups=8)
        self.cached_liq_plans[i] = [None] * 5
        self.cached_owned[i] = []

    def _next_seed(self) -> int:
        self._seed_counter += 1
        return self._seed_counter

    def _env_is_immortal(self, i: int) -> bool:
        if self.immortal_18:
            return True
        if self.immortal_18_frac > 0.0:
            n_imm = int(round(self.n_envs * self.immortal_18_frac))
            return i < n_imm
        return False

    def _init_trackers(self) -> None:
        N = self.n_envs
        self.actions_this_round = [0] * N
        self.locked_toggled_slots: List[set] = [set() for _ in range(N)]
        self.shop_mod_toggled_uids: List[set] = [set() for _ in range(N)]
        self.bought_this_round_uids: List[set] = [set() for _ in range(N)]
        self.liq_buys_this_round = [0] * N
        self.craft_toggled_count = [0] * N
        self.last_won = [0.5] * N
        self.last_surr_score = [0.5] * N
        self.cached_craftables: List[List[dict]] = [env.list_craftable_recipes(max_groups=8) for env in self.envs]
        self.cached_owned: List[List[dict]] = [[] for _ in range(N)]
        self.cached_liq_plans: List[List[Optional[List[str]]]] = [[None] * 5 for _ in range(N)]
        self.cached_delta_v: List[Dict[str, float]] = [{} for _ in range(N)]
        self.storage_age: List[Dict[str, int]] = [{} for _ in range(N)]
        self.acquired_round: List[Dict[str, int]] = [{} for _ in range(N)]
        for i, env in enumerate(self.envs):
            self._sync_item_ages(i, increment_storage=False)
        self.ep_stats: List[dict] = [self._new_ep_stat() for _ in range(N)]
        self.forced_subclass_idx: List[int] = [self._sample_forced_sub() for _ in range(N)]
        if self.use_v2_encoder:
            self.refresh_delta_v_batch(list(range(N)))

    def _sync_item_ages(self, i: int, *, increment_storage: bool) -> None:
        env = self.envs[i]
        rnd = int(env.progress.round)
        acq = self.acquired_round[i]
        sage = self.storage_age[i]
        live_uids = set()
        for e in env.items:
            u = str(e.get("_shop_uid") or "")
            if u:
                live_uids.add(u)
                if u not in acq:
                    acq[u] = rnd
                sage.pop(u, None)
        for e in env.storage:
            u = str(e.get("_shop_uid") or "")
            if u:
                live_uids.add(u)
                if u not in acq:
                    acq[u] = rnd
                if increment_storage:
                    sage[u] = sage.get(u, 0) + 1
                else:
                    sage.setdefault(u, 0)
        for u in list(acq.keys()):
            if u not in live_uids:
                del acq[u]
        for u in list(sage.keys()):
            if u not in live_uids:
                del sage[u]

    def refresh_delta_v_batch(self, env_indices: Sequence[int]) -> None:
        if not self.use_v2_encoder or not env_indices:
            return
        boards = []
        valid_eis = []
        for ei in env_indices:
            env = self.envs[ei]
            # Only boards with placed non-bag items can produce leave-one-out delta-V
            if any("at" in e and not e.get("storage") for e in env.items):
                boards.append({
                    "character": env.character,
                    "round": int(env.progress.round),
                    "rating": float(self.authentic_rating) if self.authentic_rating is not None else 350.0,
                    "items": env.items,
                    "storage": env.storage,
                })
                valid_eis.append(ei)
            else:
                self.cached_delta_v[ei] = {}
        if boards:
            _, dmaps = self.placer.surr.score_leave_one_out_batch(boards)
            for ei, dm in zip(valid_eis, dmaps):
                self.cached_delta_v[ei] = dm

    def _sample_forced_sub(self) -> int:
        if self.forced_subclass_prob > 0.0 and self.encoder.subclasses and self.rng.random() < self.forced_subclass_prob:
            if self.subclass_quota_round_robin:
                s = self._rr_sub_cursor % len(self.encoder.subclasses)
                self._rr_sub_cursor += 1
                return s
            return self.rng.randrange(len(self.encoder.subclasses))
        return -1

    def _new_ep_stat(self) -> dict:
        return {
            "craft_req": 0,
            "craft_sat": 0,
            "shop_mod_toggles": 0,
            "buys": 0,
            "liq_buys": 0,
            "sells": 0,
            "rerolls": 0,
            "locks": 0,
            "craft_toggles": 0,
            "round_wrs": [],
            "wr_by_round": {},
            "r10_val": 0.0,
            "r16_val": 0.0,
            "r10_econ_cnt": 0,
            "results": [],
            "recent_opp_cls": [],
            "opponent_names": [],
            "opponents": [],
        }

    def reset_all(self, base_seed: Optional[int] = None) -> None:
        if base_seed is not None:
            self._seed_counter = int(base_seed)
            self.rng = random.Random(int(base_seed) ^ 0x5A5A5A)
        for i, env in enumerate(self.envs):
            env.reset(seed=self._next_seed())
            self.actions_this_round[i] = 0
            self.locked_toggled_slots[i].clear()
            self.shop_mod_toggled_uids[i].clear()
            self.bought_this_round_uids[i].clear()
            self.liq_buys_this_round[i] = 0
            self.craft_toggled_count[i] = 0
            self.last_won[i] = 0.5
            self.last_surr_score[i] = 0.5
            self.cached_craftables[i] = env.list_craftable_recipes(max_groups=8)
            self.cached_liq_plans[i] = [None] * 5
            self.cached_delta_v[i] = {}
            self.storage_age[i].clear()
            self.acquired_round[i].clear()
            self._sync_item_ages(i, increment_storage=False)
            self.ep_stats[i] = self._new_ep_stat()
            self.forced_subclass_idx[i] = self._sample_forced_sub()
        if self.use_v2_encoder:
            self.refresh_delta_v_batch(list(range(self.n_envs)))

    def encode_env(self, i: int) -> Dict[str, np.ndarray]:
        env = self.envs[i]
        offers = [
            None if o is None else {"id": o.item, "price": o.price, "sale": o.sale, "locked": o.locked}
            for o in env.offers
        ]
        if self.use_v2_encoder:
            rnd = int(env.progress.round)
            owned_age_m = {u: max(0, rnd - r0) for u, r0 in self.acquired_round[i].items()}
            obs, owned_list, craft_list, liq_plans = self.encoder.encode(
                round_num=rnd,
                hearts=env.progress.hearts,
                wins=env.progress.wins,
                gold=env.progress.gold,
                reroll_cost=env.reroll_cost(),
                rerolls=env.rerolls,
                survival=env.progress.survival,
                special_shop=env.special,
                subclass=env.subclass,
                offers=offers,
                board_items=env.items,
                storage_items=env.storage,
                craftables=self.cached_craftables[i],
                active_fusions=env.active_fusions,
                actions_this_round=self.actions_this_round[i],
                last_won=self.last_won[i],
                board_wr_est=self.last_surr_score[i],
                locked_toggled_slots=self.locked_toggled_slots[i],
                shop_mod_toggled_uids=self.shop_mod_toggled_uids[i],
                craft_toggled_count=self.craft_toggled_count[i],
                delta_v_map=self.cached_delta_v[i],
                storage_age_map=self.storage_age[i],
                owned_age_map=owned_age_m,
                bought_this_round_uids=self.bought_this_round_uids[i],
                liq_buys_this_round=self.liq_buys_this_round[i],
                trade_want=(env.trade_record["want"]["id"] if env.trade_record and
                            env.trade_record["active"] and env.trade_record.get("want") else None),
            )
            self.cached_liq_plans[i] = liq_plans
        else:
            obs, owned_list, craft_list = self.encoder.encode(
                round_num=env.progress.round,
                hearts=env.progress.hearts,
                wins=env.progress.wins,
                gold=env.progress.gold,
                reroll_cost=env.reroll_cost(),
                rerolls=env.rerolls,
                survival=env.progress.survival,
                special_shop=env.special,
                subclass=env.subclass,
                offers=offers,
                board_items=env.items,
                storage_items=env.storage,
                craftables=self.cached_craftables[i],
                active_fusions=env.active_fusions,
                actions_this_round=self.actions_this_round[i],
                last_won=self.last_won[i],
                board_wr_est=self.last_surr_score[i],
                locked_toggled_slots=self.locked_toggled_slots[i],
                shop_mod_toggled_uids=self.shop_mod_toggled_uids[i],
                craft_toggled_count=self.craft_toggled_count[i],
            )
        self.cached_owned[i] = owned_list
        self.cached_craftables[i] = craft_list
        # Anti-collapse balanced R8 subclass assignment (zero hardcoding: uses auto-discovered subclass list!)
        if env.special == "subclass" and self.forced_subclass_idx[i] >= 0:
            target_sub = self.encoder.subclasses[self.forced_subclass_idx[i]]
            target_slot = -1
            for s, o in enumerate(env.offers):
                if o is not None and env.catalog.items[o.item].subclass == target_sub and obs["action_mask"][ACT_BUY_START + s]:
                    target_slot = s
                    break
            if target_slot >= 0:
                obs["action_mask"][:] = False
                obs["action_mask"][ACT_BUY_START + target_slot] = True
        return obs

    def step_shop_action(self, i: int, action: int) -> bool:
        """Execute one non-combat shop action on env i. Returns True iff action == END_SHOP."""
        env = self.envs[i]
        st = self.ep_stats[i]
        self.actions_this_round[i] += 1

        if ACT_BUY_START <= action < ACT_BUY_START + 5:
            slot = action - ACT_BUY_START
            bought_e = env.buy(slot)
            st["buys"] += 1
            if bought_e and bought_e.get("_shop_uid"):
                self.bought_this_round_uids[i].add(str(bought_e["_shop_uid"]))
            self.locked_toggled_slots[i].discard(slot)
            self.shop_mod_toggled_uids[i].clear()
            self.cached_craftables[i] = env.list_craftable_recipes(max_groups=8)
            if self.use_v2_encoder:
                self._sync_item_ages(i, increment_storage=False)
            return False

        if ACT_LOCK_START <= action < ACT_LOCK_START + 5:
            slot = action - ACT_LOCK_START
            env.lock(slot)
            st["locks"] += 1
            self.locked_toggled_slots[i].add(slot)
            return False

        if action == ACT_REROLL:
            env.reroll()
            st["rerolls"] += 1
            self.locked_toggled_slots[i].clear()
            self.shop_mod_toggled_uids[i].clear()
            return False

        if action == ACT_END_SHOP:
            return True

        if ACT_SELL_START <= action < ACT_SELL_START + 48:
            idx = action - ACT_SELL_START
            uid = self.cached_owned[i][idx]["_shop_uid"]
            env.sell_uid(uid)
            st["sells"] += 1
            self.shop_mod_toggled_uids[i].clear()
            self.cached_craftables[i] = env.list_craftable_recipes(max_groups=8)
            if self.use_v2_encoder:
                self._sync_item_ages(i, increment_storage=False)
            return False

        if ACT_CRAFT_START <= action < ACT_CRAFT_START + 8:
            cidx = action - ACT_CRAFT_START
            grp = self.cached_craftables[i][cidx]
            env.toggle_craft(grp)
            st["craft_toggles"] += 1
            self.craft_toggled_count[i] += 1
            self.cached_craftables[i] = env.list_craftable_recipes(max_groups=8)
            return False

        if ACT_SHOPMOD_START <= action < ACT_SHOPMOD_START + 48:
            idx = action - ACT_SHOPMOD_START
            uid = self.cached_owned[i][idx]["_shop_uid"]
            env.toggle_shop_mod(uid)
            st["shop_mod_toggles"] += 1
            self.shop_mod_toggled_uids[i].add(uid)
            return False

        if self.use_v2_encoder and ACT_LIQ_BUY_START <= action < ACT_LIQ_BUY_START + 5:
            slot = action - ACT_LIQ_BUY_START
            plan = self.cached_liq_plans[i][slot]
            if not plan:
                raise ValueError(f"Empty liquidation plan for slot={slot}")
            if set(plan) & self.bought_this_round_uids[i] or len(set(plan)) != len(plan):
                raise ValueError("Unsafe liquidation plan")
            snapshot = env.snapshot()
            sold = 0
            try:
                for uid in plan:
                    offer = env.offers[slot]
                    if offer is None or env.progress.gold >= offer.price:
                        break
                    env.sell_uid(uid)
                    sold += 1
                offer = env.offers[slot]
                if offer is None or env.progress.gold < offer.price:
                    raise ValueError("Liquidation did not fund the selected offer")
                bought_e = env.buy(slot)
            except Exception:
                env.restore(snapshot)
                self.actions_this_round[i] -= 1
                raise
            st["sells"] += sold
            st["buys"] += 1
            st["liq_buys"] += 1
            self.liq_buys_this_round[i] += 1
            if bought_e and bought_e.get("_shop_uid"):
                self.bought_this_round_uids[i].add(str(bought_e["_shop_uid"]))
            self.locked_toggled_slots[i].discard(slot)
            self.shop_mod_toggled_uids[i].clear()
            self.cached_craftables[i] = env.list_craftable_recipes(max_groups=8)
            self._sync_item_ages(i, increment_storage=False)
            return False

        raise ValueError(f"Invalid action={action}")

    def resolve_combat_batch(self, env_indices: Sequence[int]) -> Tuple[Dict[int, dict], List[dict], dict]:
        """Batch-place, batch-simulate in v0.7.6, and settle all envs that reached END_SHOP!

        Returns:
          round_results[env_idx] = {"reward", "done", "won", "wr_aux", "surr_score", "final_wins_if_done"}
          completed_episodes = list of summary dicts for any envs that terminated this round
          timing = {"place_s", "adopt_s", "sim_s", "settle_s"}
        """
        m = len(env_indices)
        if m == 0:
            return {}, [], {"place_s": 0.0, "adopt_s": 0.0, "sim_s": 0.0, "settle_s": 0.0}

        # 1. Adaptive round-depth batch placement (fast on early rounds, FastDirect-v2 on late rounds!)
        t0 = time.perf_counter()
        raw_boards = []
        af_list = []
        ks_list = []
        ra_list = []
        early_pos, late_pos = [], []
        for idx_l, ei in enumerate(env_indices):
            env = self.envs[ei]
            rnd_e = int(env.progress.round)
            raw_boards.append({
                "character": env.character,
                "round": rnd_e,
                "rating": self.authentic_rating if self.authentic_rating is not None else (400.0 if (self.force_symmetric or self.tier_idx >= 5) else 200.0),
                "items": env.items,
                "storage": env.storage,
            })
            af_list.append(env.active_fusions)
            ks_list.append(env.keep_storage_uids)
            ra_list.append(env.require_active_uids)
            if rnd_e >= self.late_placement_round:
                late_pos.append(idx_l)
            else:
                early_pos.append(idx_l)

        placed_results: List[Optional[dict]] = [None] * m
        if self.rerank_bank is not None:
            from backpack_v3.buy.diag_cross_eval import place_and_score_boards
            if self.rerank_bank.split != "train" or self.rerank_bank is self.opp_bank:
                raise ValueError("Rerank must use a separate training bank")
            envs = [self.envs[i] for i in env_indices]
            rerank = AuthenticMatchmaker(self.rerank_bank) if not hasattr(self, "_rerank_mm") else self._rerank_mm
            self._rerank_mm = rerank
            opponents = [rerank.sample_matched(
                cur_rating=self.authentic_rating, round_num=e.progress.round,
                player_wins=e.progress.wins, k=16,
                rng=random.Random(f"rerank:{e.seed}:{e.progress.round}")) for e in envs]
            placed_results, _ = place_and_score_boards(
                envs, self.placer, self.sim, self.cat, [], None,
                mode="online_rerank", below_master=self.authentic_rating < 400,
                rng=self.rng, rerank_train_opps=opponents,
                rerank_train_cache=self.rerank_bank.cache, placement_only=True)
            early_pos, late_pos = [], []
        if early_pos:
            e_res = self.placer.place_batch(
                [raw_boards[p] for p in early_pos],
                k_per_state=self.k_per_state,
                lns_waves=self.lns_waves,
                repairs_per_wave=self.repairs_per_wave,
                do_bag_polish=False,
                do_gem_polish=False,
                active_fusions_list=[af_list[p] for p in early_pos],
                keep_storage_uids_list=[ks_list[p] for p in early_pos],
                require_active_uids_list=[ra_list[p] for p in early_pos],
                seed=self.rng.randrange(1 << 30),
            )
            for p, r_o in zip(early_pos, e_res):
                placed_results[p] = r_o
        if late_pos:
            l_res = self.placer.place_batch(
                [raw_boards[p] for p in late_pos],
                k_per_state=self.late_k,
                lns_waves=self.late_waves,
                repairs_per_wave=self.late_repairs,
                do_bag_polish=self.late_bag_polish,
                do_gem_polish=True,
                active_fusions_list=[af_list[p] for p in late_pos],
                keep_storage_uids_list=[ks_list[p] for p in late_pos],
                require_active_uids_list=[ra_list[p] for p in late_pos],
                seed=self.rng.randrange(1 << 30),
            )
            for p, r_o in zip(late_pos, l_res):
                placed_results[p] = r_o
        t_place = time.perf_counter() - t0

        # 2. Adopt layouts & end_shop
        t0 = time.perf_counter()
        combat_boards = []
        for ei, pres, source in zip(env_indices, placed_results, raw_boards, strict=True):
            env = self.envs[ei]
            st = self.ep_stats[ei]
            if self.authentic_rating is not None:
                ok, reason = verify_board_against_source(
                    pres["board"], source, self.cat, allow_stored_bags=True
                )
                if not ok:
                    raise ValueError(
                        f"Ranked placement failed: {reason}, seed={env.seed}, round={env.progress.round}"
                    )
            st["craft_req"] += int(pres["total_fusions"])
            st["craft_sat"] += int(pres["satisfied_fusions"])
            env.adopt_layout(pres["board"])
            combat_boards.append(env.end_shop())
        t_adopt = time.perf_counter() - t0

        # 3. Run ONE 18-thread v0.7.8 batch of (m * aux_fights) battles!
        t0 = time.perf_counter()
        k_f = self.aux_fights
        pairs = []
        if self.authentic_rating is not None:
            below_master = (False if self.force_symmetric else (self.authentic_rating < 400.0))
        else:
            below_master = (False if self.force_symmetric else (self.tier_idx < 5))
        first_opp_cls: Dict[int, str] = {}
        for ei, cb in zip(env_indices, combat_boards):
            env = self.envs[ei]
            rnd = int(env.progress.round)
            pw = int(env.progress.wins)
            stream = self.ep_stats[ei].get("branch_seed", env.seed)
            ca = assemble_for_sim_v3(cb, self.cat.bag_keys)
            ch = self.sim.pack_side(ca, strict=True)
            if self.authentic_rating is not None:
                if self.auth_mm is None:
                    self.auth_mm = AuthenticMatchmaker(self.opp_bank, cache_size=500)
                stats = self.ep_stats[ei]
                # Keep per-run cache and stream independent of other games ending.
                match_rng = random.Random(f"mm:{stream}:{rnd}")
                if self.auth_mm.complete and "cache" not in stats:
                    keys = self.auth_mm.keys
                    stats["cache"] = random.Random(f"cache:{env.seed}").sample(
                        keys, min(len(keys), self.auth_mm.cache_size))
                opps = self.auth_mm.sample_matched(
                    cur_rating=self.authentic_rating,
                    round_num=rnd,
                    player_wins=pw,
                    k=k_f,
                    rng=match_rng,
                    recent_classes=stats["recent_opp_cls"],
                    recent_names=stats["opponent_names"],
                    cache_keys=stats.get("cache"),
                )
            else:
                opps = self.opp_bank.sample_opponents(
                    self.tier_idx, rnd, k_f, self.rng,
                    prior_mix=self.prior_mix,
                    tier_mix_probs=self.tier_mix_probs,
                )
            first_opp_cls[ei] = opps[0].get("character", "") if opps else ""
            self.ep_stats[ei]["opponents"].append(opps[0]["run"])
            if "opponent_name_key" in opps[0]:
                self.ep_stats[ei]["opponent_names"].append(opps[0]["opponent_name_key"])
            for fi, opp in enumerate(opps):
                oh = self.opp_bank.get_handle(opp)
                opt = self.sim.make_options(
                    seed=random.Random(f"fight:{stream}:{rnd}:{fi}").randrange(1 << 30),
                    round_id=rnd,
                    below_master=below_master,
                    formal_ev_gate=500000,
                    max_time=90.0,
                )
                pairs.append((ch, oh, opt))

        sim_out = self.sim.run_batch(pairs, n_threads=self.n_sim_threads, training=True)
        t_sim = time.perf_counter() - t0

        # 4. Settle all envs, compute rewards + PBRS, auto-reset terminated episodes
        t0 = time.perf_counter()
        round_results: Dict[int, dict] = {}
        completed_episodes: List[dict] = []

        for idx_b, (ei, pres) in enumerate(zip(env_indices, placed_results)):
            env = self.envs[ei]
            chunk = sim_out[idx_b * k_f : (idx_b + 1) * k_f]
            won = bool(chunk[0].player_wins)
            wr_aux = float(sum(int(r.player_wins) for r in chunk)) / float(k_f)
            surr_sc = float(pres["surr_score"])
            prev_wins = int(env.progress.wins)
            prev_round = int(env.progress.round)
            prev_surr = float(self.last_surr_score[ei])

            st = self.ep_stats[ei]
            st["round_wrs"].append(wr_aux)
            st["wr_by_round"][prev_round] = float(wr_aux)
            st["results"].append(bool(won))
            if first_opp_cls.get(ei):
                st["recent_opp_cls"].append(first_opp_cls[ei])
            if prev_round == 10:
                st["r10_val"] = float(sum(self.cat.spec_of(e["id"]).price for e in env.items if e["id"] in self.cat.key_to_idx))
                st["r10_econ_cnt"] = int(sum(1 for e in env.items if e["id"] in env.shop_mod_keys))
            elif prev_round == 16:
                st["r16_val"] = float(sum(self.cat.spec_of(e["id"]).price for e in env.items if e["id"] in self.cat.key_to_idx))

            is_imm = self._env_is_immortal(ei)
            _, _, done = env.settle(won, immortal_18=is_imm)
            new_wins = int(env.progress.wins)

            # Unbiased variance-reduced battle reward + optional late-round weighting + survival-18 objective
            if is_imm:
                # Immortal-18 anti-starvation envs use pure late-weighted WR shaping
                r_frac = float(max(0, prev_round - 1)) / 17.0
                r_w = 0.15 + 1.85 * (r_frac ** 1.8)
                base_battle_rew = r_w * (float(wr_aux) if self.use_wr_reward else (1.0 if won else 0.0))
            elif self.late_weight_scale > 0.0:
                r_frac = float(max(0, prev_round - 1)) / 17.0
                r_w = self.late_weight_base + self.late_weight_scale * (r_frac ** self.late_weight_power)
                base_battle_rew = r_w * (float(wr_aux) if self.use_wr_reward else (1.0 if won else 0.0))
            else:
                base_battle_rew = float(wr_aux) if self.use_wr_reward else (1.0 if won else 0.0)
                if self.late_wr_bonus > 0.0 and prev_round >= self.late_wr_start_round:
                    base_battle_rew += self.late_wr_bonus * float(wr_aux)
            rew = base_battle_rew
            if not is_imm:
                if new_wins == 10 and prev_wins < 10 and self.clear_10_bonus > 0.0:
                    rew += self.clear_10_bonus
                elif won and new_wins > 10:
                    rew += self.surv_win_bonus
                    if new_wins == 15 and prev_wins < 15 and self.win_15_bonus > 0.0:
                        rew += self.win_15_bonus
                if done and int(env.progress.rounds_played) == 18 and int(env.progress.hearts) > 0 and self.survive_18_bonus > 0.0:
                    rew += self.survive_18_bonus
                if done and self.net_rt_reward_coef > 0.0:
                    rt_ref = float(self.authentic_rating) if self.authentic_rating is not None else 350.0
                    dl_tr = episode_rating_deltas(rt_ref, st["results"], bonus=False)
                    rew += self.net_rt_reward_coef * float(dl_tr["continue_all"])
            if self.alpha_pbrs > 0.0:
                pbrs = self.alpha_pbrs * ((0.0 if done else surr_sc) - prev_surr)
                rew += pbrs

            if self.terminal_only:
                if is_imm or self.authentic_rating is None:
                    raise ValueError("Terminal objective requires ranked five-heart games")
                rew = episode_rating_deltas(self.authentic_rating, st["results"])["continue_all"] if done else 0.0
            self.last_won[ei] = 1.0 if won else 0.0
            self.last_surr_score[ei] = surr_sc

            final_wins_val = new_wins if done else -1
            round_results[ei] = {
                "reward": float(rew),
                "done": bool(done),
                "won": bool(won),
                "wr_aux": float(wr_aux),
                "surr_score": float(surr_sc),
                "final_wins_if_done": final_wins_val,
                "is_immortal": bool(is_imm),
                "subclass": env.subclass or "",
            }

            if done:
                final_items = Counter(e["id"] for e in env.items if not self.cat.spec_of(e["id"]).is_bag)
                wr_m = st["wr_by_round"]
                def _band(lo, hi):
                    vals = [wr_m[r] for r in range(lo, hi + 1) if r in wr_m]
                    return float(np.mean(vals)) if vals else -1.0
                survived_18 = int((not is_imm) and int(env.progress.rounds_played) == 18 and int(env.progress.hearts) > 0)
                rt_ref = float(self.authentic_rating) if self.authentic_rating is not None else 350.0
                dl_ep = episode_rating_deltas(rt_ref, st["results"], bonus=True) if not is_imm else {"continue_all": 0.0, "stop_at_10": 0.0, "oracle_10": 0.0}
                completed_episodes.append({
                    "seed": env.seed,
                    "results": st["results"],
                    "opponents": st["opponents"],
                    "opponent_names": st["opponent_names"],
                    "total_wins": new_wins,
                    "cleared_10": int(new_wins >= 10),
                    "wins_15plus": int(new_wins >= 15),
                    "survived_18": survived_18,
                    "is_immortal": int(is_imm),
                    "net_rt_cont": float(dl_ep["continue_all"]),
                    "net_rt_stop10": float(dl_ep["stop_at_10"]),
                    "net_rt_oracle10": float(dl_ep["oracle_10"]),
                    "rounds_played": int(env.progress.rounds_played),
                    "subclass": env.subclass or "None",
                    "was_forced_sub": int(self.forced_subclass_idx[ei] >= 0),
                    "craft_req": int(st["craft_req"]),
                    "craft_sat": int(st["craft_sat"]),
                    "shop_mod_toggles": int(st["shop_mod_toggles"]),
                    "buys": int(st["buys"]),
                    "liq_buys": int(st.get("liq_buys", 0)),
                    "sells": int(st["sells"]),
                    "rerolls": int(st["rerolls"]),
                    "locks": int(st["locks"]),
                    "craft_toggles": int(st["craft_toggles"]),
                    "mean_round_wr": float(np.mean(st["round_wrs"])) if st["round_wrs"] else 0.0,
                    "wr_r1_5": _band(1, 5),
                    "wr_r6_10": _band(6, 10),
                    "wr_r11_14": _band(11, 14),
                    "wr_r15_18": _band(15, 18),
                    "r10_val": float(st["r10_val"]),
                    "r16_val": float(st["r16_val"]),
                    "r10_econ_cnt": int(st["r10_econ_cnt"]),
                    "final_top_items": [k for k, _ in final_items.most_common(6)],
                    "final_item_counts": dict(final_items),
                })
                # Auto-reset immediately
                env.reset(seed=self._next_seed())
                self.actions_this_round[ei] = 0
                self.locked_toggled_slots[ei].clear()
                self.shop_mod_toggled_uids[ei].clear()
                self.bought_this_round_uids[ei].clear()
                self.liq_buys_this_round[ei] = 0
                self.craft_toggled_count[ei] = 0
                self.last_won[ei] = 0.5
                self.last_surr_score[ei] = 0.5
                self.cached_craftables[ei] = env.list_craftable_recipes(max_groups=8)
                self.cached_liq_plans[ei] = [None] * 5
                self.cached_delta_v[ei] = {}
                self.storage_age[ei].clear()
                self.acquired_round[ei].clear()
                self._sync_item_ages(ei, increment_storage=False)
                self.ep_stats[ei] = self._new_ep_stat()
                self.forced_subclass_idx[ei] = self._sample_forced_sub()
            else:
                self.actions_this_round[ei] = 0
                self.locked_toggled_slots[ei].clear()
                self.shop_mod_toggled_uids[ei].clear()
                self.bought_this_round_uids[ei].clear()
                self.liq_buys_this_round[ei] = 0
                self.craft_toggled_count[ei] = 0
                self.cached_craftables[ei] = env.list_craftable_recipes(max_groups=8)
                self._sync_item_ages(ei, increment_storage=True)

        if self.use_v2_encoder:
            self.refresh_delta_v_batch(env_indices)

        t_settle = time.perf_counter() - t0
        return round_results, completed_episodes, {
            "place_s": t_place,
            "adopt_s": t_adopt,
            "sim_s": t_sim,
            "settle_s": t_settle,
        }
