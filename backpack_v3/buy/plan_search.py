"""PlanSearch-v1: Zero-Hardcoding, Zero-Peeking Plan-Level Shopping Search + Value Decomposition.

At each shop screen:
1. Generates deduplicated legal shopping prefixes (NO future shop seed peeking!):
   - Stay-on-screen plans (exact action sequences without reroll):
     * v2 & v3 greedy prefixes (stopping before any reroll, plus full non-reroll completions)
     * v2 & v3 stochastic temperature completions (no reroll)
     * Immediate END_SHOP (save gold)
     * R3/R8/R10 special shop: enumerates ALL legal subclass/skill slots (finished with both v2 & v3!)
     * Recipe completion / force-craft plan
     * Sale / auto-detected shop_mod / bag priority plan
     * Sell-common-for-high-rarity (rarity >= 2) upgrade plan
     * Human train-corpus transition retrieval plan
   - Reroll plans (explicitly committing to prefix + REROLL):
     * Evaluated strictly via M=3 INDEPENDENT hypothetical reroll screens (reseed from independent search_rng!)
     * Average Q across those M hypothetical futures; if a reroll plan wins, executes prefix + ONE REAL env.reroll()
       and re-plans on the newly revealed real screen (100% legal in real gameplay, zero cheating!).
2. Scores all candidate boards in ONE vectorized PPO-Fast GPU batch (~25ms/board; Exp B proved zero buy-selection loss!)
   + ONE 18-thread v0.7.8 C++ batch (32 Paired-CRN TRAIN matched opponents -> unbiased p(a))
   + ONE bf16 GPU pass of BuyValueNetV1 (V_win & V_loss -> Q(s, a) = p(a)*V_win + (1-p(a))*V_loss).
3. Final execution polish: runs FastDirect-v2 (or Online-Rerank) ONCE on the winning plan to reclaim Exp A's +2.2pp!
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from backpack_v2.run_rules import settle_battle
from backpack_v3.batch_direct import BatchDirectPlacer
from backpack_v3.buy.buy_model import (
    ACT_BUY_START,
    ACT_CRAFT_START,
    ACT_END_SHOP,
    ACT_LOCK_START,
    ACT_REROLL,
    ACT_SELL_START,
    ACT_SHOPMOD_START,
    BuyTransformerV1,
    ShopEncoder,
    collate_shop_obs,
    recipe_offer_signals,
)
from backpack_v3.buy.diag_cross_eval import (
    HumanTransitionRetriever,
    apply_shop_action,
    encode_single,
    place_and_score_boards,
    state_signature,
)
from backpack_v3.buy.fast_shop import FastShopEnv
from backpack_v3.buy.ladder_rules import AuthenticMatchmaker, rating_change
from backpack_v3.buy.value_net import BuyValueNetV1, ValueStateEncoder, collate_value_obs


def _replay_actions_on_env(
    env: FastShopEnv,
    actions_spec: Sequence[Tuple[str, object]],
) -> bool:
    """Replay semantic action specs deterministically onto `env`. Returns True if all succeeded."""
    for kind, arg in actions_spec:
        if kind == "buy":
            slot = int(arg)
            off = env.offers[slot] if 0 <= slot < len(env.offers) else None
            if off is None or env.progress.gold < off.price:
                return False
            env.buy(slot)
        elif kind == "lock":
            slot = int(arg)
            if 0 <= slot < len(env.offers) and env.offers[slot] is not None:
                env.lock(slot)
        elif kind == "reroll":
            if env.special is not None or env.progress.gold < env.reroll_cost():
                return False
            env.reroll()
        elif kind == "sell_uid":
            uid = str(arg)
            if any(e.get("_shop_uid") == uid for e in env.items + env.storage):
                env.sell_uid(uid)
        elif kind == "craft_key":
            cu, ings = arg
            for grp in env.list_craftable_recipes(max_groups=8):
                if (grp["center_uid"], tuple(sorted(grp["ingredient_uids"]))) == (cu, ings):
                    if not grp.get("active"):
                        env.toggle_craft(grp)
                    break
        elif kind == "shop_mod":
            uid = str(arg)
            if any(e.get("_shop_uid") == uid for e in env.items + env.storage):
                env.toggle_shop_mod(uid)
        elif kind == "end":
            break
    return True


@torch.no_grad()
def _rollout_screen_policy(
    env: FastShopEnv,
    model: BuyTransformerV1,
    shop_enc: ShopEncoder,
    device: torch.device,
    *,
    allow_reroll: bool,
    temperature: float = 0.0,
    rng: Optional[random.Random] = None,
    last_won: float = 0.5,
    max_steps: int = 28,
) -> Tuple[List[Tuple[str, object]], bool]:
    """Roll out `model` on current screen, recording exact semantic actions.
    If `allow_reroll=False`, masks out ACT_REROLL so it stays strictly on the current screen.
    If `allow_reroll=True`, stops IMMEDIATELY when model picks ACT_REROLL (returning hit_reroll=True WITHOUT executing reroll!).
    """
    seq: List[Tuple[str, object]] = []
    locked_t = set()
    smod_t = set()
    craft_c = 0
    for step in range(max_steps):
        obs, own_l, cr_l = encode_single(
            env, shop_enc, actions_this_round=step, last_won=last_won,
            locked_toggled=locked_t, smod_toggled=smod_t, craft_toggled=craft_c,
        )
        if not allow_reroll:
            obs["action_mask"][ACT_REROLL] = False
        batch = collate_shop_obs([obs], device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _, _, _ = model(batch)
        lf = logits[0].float()
        if temperature <= 1e-4:
            act = int(lf.argmax().item())
        else:
            probs = F.softmax(lf / float(temperature), dim=-1).cpu().numpy()
            if rng is not None:
                u = rng.random()
                acc = 0.0
                act = len(probs) - 1
                for idx_p, pv in enumerate(probs):
                    acc += float(pv)
                    if u <= acc:
                        act = idx_p
                        break
            else:
                act = int(torch.multinomial(F.softmax(lf / float(temperature), dim=-1), 1).item())

        if act == ACT_END_SHOP:
            seq.append(("end", None))
            return seq, False
        if act == ACT_REROLL:
            return seq, True

        if ACT_BUY_START <= act < ACT_LOCK_START:
            slot = act - ACT_BUY_START
            env.buy(slot)
            seq.append(("buy", slot))
            locked_t.discard(slot)
            smod_t.clear()
        elif ACT_LOCK_START <= act < ACT_REROLL:
            slot = act - ACT_LOCK_START
            env.lock(slot)
            seq.append(("lock", slot))
            locked_t.add(slot)
        elif ACT_SELL_START <= act < ACT_CRAFT_START:
            idx = act - ACT_SELL_START
            if idx < len(own_l):
                uid = own_l[idx]["_shop_uid"]
                env.sell_uid(uid)
                seq.append(("sell_uid", uid))
                smod_t.clear()
        elif ACT_CRAFT_START <= act < ACT_SHOPMOD_START:
            idx = act - ACT_CRAFT_START
            if idx < len(cr_l):
                grp = cr_l[idx]
                env.toggle_craft(grp)
                seq.append(("craft_key", (grp["center_uid"], tuple(sorted(grp["ingredient_uids"])))))
                craft_c += 1
        elif ACT_SHOPMOD_START <= act < ACT_SHOPMOD_START + 48:
            idx = act - ACT_SHOPMOD_START
            if idx < len(own_l):
                uid = own_l[idx]["_shop_uid"]
                env.toggle_shop_mod(uid)
                seq.append(("shop_mod", uid))
                smod_t.add(uid)
    seq.append(("end", None))
    return seq, False


class PlanSearcherV1:
    """Zero-hardcoding, zero-peeking online plan searcher using PPO-Fast + v0.7.8 CRN + BuyValueNetV1."""

    def __init__(
        self,
        models: Dict[str, BuyTransformerV1],
        value_net: Optional[BuyValueNetV1],
        placer: BatchDirectPlacer,
        train_mm: AuthenticMatchmaker,
        train_bank,
        retriever: Optional[HumanTransitionRetriever],
        cat,
        shop_enc: ShopEncoder,
        val_enc: ValueStateEncoder,
        device: torch.device,
        *,
        n_crn_opps: int = 32,
        n_reroll_samples: int = 3,
        max_reroll_depth: int = 2,
        value_mode: str = "opt",  # "opt" | "cont" | "myopic" | "hybrid"
        final_placer_mode: str = "fast_direct_v2",  # "ppo_fast" | "fast_direct_v2" | "online_rerank"
    ):
        self.models = models
        self.value_net = value_net
        self.placer = placer
        self.train_mm = train_mm
        self.train_bank = train_bank
        self.retriever = retriever
        self.cat = cat
        self.shop_enc = shop_enc
        self.val_enc = val_enc
        self.device = device
        self.sim = train_bank.sim
        self.n_crn_opps = int(n_crn_opps)
        self.n_reroll_samples = int(n_reroll_samples)
        self.max_reroll_depth = int(max_reroll_depth)
        self.value_mode = str(value_mode)
        self.final_placer_mode = str(final_placer_mode)
        self.scratch = FastShopEnv("Reaper", seed=1)

    @torch.no_grad()
    def _eval_terminal_snaps(
        self,
        snaps: List[dict],
        *,
        start_rating: float,
        search_rng: random.Random,
        crn_opps: List[dict],
        crn_seeds: List[int],
        perfect10_so_far: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Score a batch of post-shopping terminal snapshots.
        Returns (Q_values, win_probs_p).
        """
        bm = start_rating < 400.0
        opp_lists = [crn_opps for _ in snaps]
        seed_lists = [crn_seeds for _ in snaps]
        _, wrs = place_and_score_boards(
            snaps, self.placer, self.sim, self.cat, opp_lists, self.train_bank.cache,
            mode="ppo_fast", below_master=bm, rng=search_rng, battle_seeds_lists=seed_lists,
        )
        p_arr = np.asarray(wrs, dtype=np.float64)
        if self.value_mode == "myopic" or self.value_net is None:
            return p_arr, p_arr

        # Build exact Win & Loss post-combat continuation states for every snapshot
        v_obs_list: List[Dict[str, np.ndarray]] = []
        v_map: List[Tuple[int, int]] = []  # (snap_idx, branch 0=loss / 1=win)
        v_win = np.zeros(len(snaps), dtype=np.float64)
        v_loss = np.zeros(len(snaps), dtype=np.float64)
        stop10_val = np.full(len(snaps), -1e9, dtype=np.float64)

        for si, sn in enumerate(snaps):
            prog = sn["progress"]
            for branch, won in ((0, False), (1, True)):
                nxt_p, _, _ = settle_battle(prog, won)
                perf10 = bool(perfect10_so_far and nxt_p.losses == 0) if (nxt_p.wins >= 10) else False
                if nxt_p.terminated:
                    exact_rt = rating_change(
                        start_rating, int(nxt_p.wins), int(nxt_p.losses), int(nxt_p.hearts),
                        bool(nxt_p.survival), perf10, bonus=False,
                    )
                    if branch == 1:
                        v_win[si] = exact_rt
                    else:
                        v_loss[si] = exact_rt
                else:
                    # Check if this win JUST reached 10 wins for the first time (stop vs continue choice!)
                    if branch == 1 and int(nxt_p.wins) == 10 and not bool(prog.survival):
                        # Hearts before survival bonus heart
                        stop_h = int(prog.hearts)
                        stop10_val[si] = rating_change(
                            start_rating, 10, int(nxt_p.losses), stop_h,
                            False, bool(nxt_p.losses == 0), bonus=False,
                        )
                    v_obs = self.val_enc.encode_branch(
                        board_items=sn["items"], storage_items=sn["storage"],
                        offers=sn["offers"], active_fusions=sn["active_fusions"],
                        subclass=sn["subclass"], unspent_gold=int(prog.gold),
                        next_round=int(nxt_p.round), next_wins=int(nxt_p.wins),
                        next_losses=int(nxt_p.losses), next_hearts=int(nxt_p.hearts),
                        next_survival=bool(nxt_p.survival), next_perfect10=perf10,
                        prev_won=(1.0 if won else 0.0), start_rating=start_rating,
                    )
                    v_obs_list.append(v_obs)
                    v_map.append((si, branch))

        if v_obs_list:
            batch = collate_value_obs(v_obs_list, device=self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                preds = self.value_net(batch).float().cpu().numpy()  # [M, 5]: opt, cont, rem_w, s18_l, c10_l
            for k, (si, branch) in enumerate(v_map):
                if self.value_mode == "opt":
                    val = float(preds[k, 0])
                elif self.value_mode == "cont":
                    val = float(preds[k, 1])
                elif self.value_mode == "hybrid":
                    # Net rating + mild bonus for 18-round survival prob
                    s18_p = 1.0 / (1.0 + np.exp(-float(preds[k, 3])))
                    val = float(preds[k, 1]) + 1.5 * s18_p
                else:
                    val = float(preds[k, 0])
                if branch == 1:
                    if self.value_mode == "opt" and stop10_val[si] > -1e8:
                        val = max(val, float(stop10_val[si]))
                    v_win[si] = val
                else:
                    v_loss[si] = val

        q_arr = p_arr * v_win + (1.0 - p_arr) * v_loss
        return q_arr, p_arr

    def _propose_screen_candidates(
        self,
        snap: dict,
        search_rng: random.Random,
        *,
        last_won: float,
        allow_reroll_plans: bool,
    ) -> Tuple[List[dict], List[dict]]:
        """Generate deduplicated stay-on-screen plans and reroll-prefix plans from `snap` (ZERO peeking!)."""
        e = self.scratch
        stay_plans: List[dict] = []
        seen_stay = set()
        reroll_prefixes: List[Tuple[str, List[Tuple[str, object]]]] = []
        seen_rr = set()

        def _add_stay(src: str, seq: List[Tuple[str, object]]):
            sig = state_signature(e)
            if sig in seen_stay:
                return
            seen_stay.add(sig)
            stay_plans.append({"source": src, "seq": seq, "snap_end": e.snapshot()})

        def _add_rr(src: str, pref: List[Tuple[str, object]]):
            if not allow_reroll_plans or e.special is not None or e.progress.gold < e.reroll_cost():
                return
            sig = (state_signature(e), "RR")
            if sig in seen_rr:
                return
            seen_rr.add(sig)
            reroll_prefixes.append((src, list(pref)))

        # 1. Special shop (R3/R10 skill or R8 subclass): enumerate ALL affordable slots finished with BOTH v2 & v3!
        if snap["special"] in ("subclass", "skill"):
            for slot, off in enumerate(snap["offers"]):
                if off is None or snap["progress"].gold < off.price:
                    continue
                for mname in ("v2", "v3"):
                    e.restore(snap, reseed=search_rng.randrange(1 << 30))
                    e.buy(slot)
                    seq = [("buy", slot)]
                    sub_seq, _ = _rollout_screen_policy(e, self.models[mname], self.shop_enc, self.device, allow_reroll=False, temperature=0.0, last_won=last_won)
                    seq.extend(sub_seq)
                    _add_stay(f"special_{slot}_{mname}", seq)
            if stay_plans:
                return stay_plans, []

        # 2. v2 & v3 greedy (both no-reroll full completion AND prefix-before-reroll if model wants to reroll!)
        for mname in ("v2", "v3"):
            e.restore(snap, reseed=search_rng.randrange(1 << 30))
            pref, hit_rr = _rollout_screen_policy(e, self.models[mname], self.shop_enc, self.device, allow_reroll=True, temperature=0.0, last_won=last_won)
            if hit_rr:
                _add_rr(f"{mname}_rr", pref)
                # Also finish without rerolling from the prefix
                rest, _ = _rollout_screen_policy(e, self.models[mname], self.shop_enc, self.device, allow_reroll=False, temperature=0.0, last_won=last_won)
                _add_stay(f"{mname}_greedy_norr", pref + rest)
            else:
                _add_stay(f"{mname}_greedy", pref)

        # 3. Stochastic diverse completions (2 from v2, 2 from v3, no reroll)
        for mname in ("v2", "v3"):
            for ti in range(2):
                e.restore(snap, reseed=search_rng.randrange(1 << 30))
                seq, _ = _rollout_screen_policy(e, self.models[mname], self.shop_enc, self.device, allow_reroll=False, temperature=0.60, rng=search_rng, last_won=last_won)
                _add_stay(f"{mname}_t{ti}", seq)

        # 4. Immediate END_SHOP (save gold) & Immediate REROLL (save offers? pure reroll)
        e.restore(snap, reseed=search_rng.randrange(1 << 30))
        _add_stay("end_now", [("end", None)])
        _add_rr("rr_now", [])

        # 5. Sale / Economy (auto shop_mod_keys) / Bag priority + v3 finish (no reroll)
        e.restore(snap, reseed=search_rng.randrange(1 << 30))
        seq = []
        for slot, off in enumerate(e.offers):
            if off is None or e.progress.gold < off.price:
                continue
            sp = self.cat.spec_of(off.item) if off.item in self.cat.key_to_idx else None
            if off.sale or (off.item in e.shop_mod_keys) or (sp is not None and sp.is_bag):
                e.buy(slot)
                seq.append(("buy", slot))
        if seq:
            rest, _ = _rollout_screen_policy(e, self.models["v3"], self.shop_enc, self.device, allow_reroll=False, temperature=0.0, last_won=last_won)
            _add_stay("sale_econ_bag", seq + rest)

        # 6. Recipe completion / force craft
        e.restore(snap, reseed=search_rng.randrange(1 << 30))
        owned_c = Counter(it["id"] for it in e.items + e.storage)
        seq = []
        for slot, off in enumerate(e.offers):
            if off is None or e.progress.gold < off.price:
                continue
            comp, _, _ = recipe_offer_signals(off.item, owned_c)
            if comp > 0.5:
                e.buy(slot)
                seq.append(("buy", slot))
                break
        cr_l = e.list_craftable_recipes(max_groups=8)
        if cr_l and not cr_l[0].get("active"):
            grp = cr_l[0]
            e.toggle_craft(grp)
            seq.append(("craft_key", (grp["center_uid"], tuple(sorted(grp["ingredient_uids"])))))
        if seq:
            rest, _ = _rollout_screen_policy(e, self.models["v3"], self.shop_enc, self.device, allow_reroll=False, temperature=0.0, last_won=last_won)
            _add_stay("recipe_craft", seq + rest)

        # 7. Sell lowest common non-bag to buy high-rarity (rarity >= 2) offer
        if int(snap["progress"].round) >= 5:
            e.restore(snap, reseed=search_rng.randrange(1 << 30))
            high_slots = [
                (slot, off, self.cat.spec_of(off.item).rarity)
                for slot, off in enumerate(e.offers)
                if off is not None and off.item in self.cat.key_to_idx and self.cat.spec_of(off.item).rarity >= 2 and off.price > e.progress.gold
            ]
            if high_slots:
                high_slots.sort(key=lambda x: (-x[2], x[1].price))
                slot, off, _ = high_slots[0]
                sellable = [
                    it for it in (e.storage + e.items)
                    if it["id"] in self.cat.key_to_idx and not self.cat.spec_of(it["id"]).is_bag and self.cat.spec_of(it["id"]).rarity <= 1
                ]
                sellable.sort(key=lambda it: (self.cat.spec_of(it["id"]).rarity, self.cat.spec_of(it["id"]).price))
                seq = []
                for it in sellable[:3]:
                    if e.progress.gold >= off.price:
                        break
                    uid = it["_shop_uid"]
                    e.sell_uid(uid)
                    seq.append(("sell_uid", uid))
                if seq and e.progress.gold >= off.price:
                    e.buy(slot)
                    seq.append(("buy", slot))
                    rest, _ = _rollout_screen_policy(e, self.models["v3"], self.shop_enc, self.device, allow_reroll=False, temperature=0.0, last_won=last_won)
                    _add_stay("sell_upgrade", seq + rest)

        # 8. Human train-corpus transition retrieval (zero hardcoding!)
        if self.retriever is not None:
            e.restore(snap, reseed=search_rng.randrange(1 << 30))
            owned_keys = [it["id"] for it in e.items + e.storage if it["id"] in self.cat.key_to_idx and not self.cat.spec_of(it["id"]).is_bag]
            best_s, best_sc = -1, -1e9
            for slot, off in enumerate(e.offers):
                if off is None or e.progress.gold < off.price or off.item not in self.cat.key_to_idx:
                    continue
                sc = self.retriever.score_offer(int(e.progress.round), owned_keys, off.item)
                if sc > best_sc:
                    best_sc = sc
                    best_s = slot
            if best_s >= 0:
                e.buy(best_s)
                seq = [("buy", best_s)]
                rest, _ = _rollout_screen_policy(e, self.models["v3"], self.shop_enc, self.device, allow_reroll=False, temperature=0.0, last_won=last_won)
                _add_stay("human_retrieval", seq + rest)

        # Build independent hypothetical reroll rollouts (M independent future screens per reroll prefix!)
        rr_plans: List[dict] = []
        for src, pref in reroll_prefixes[:3]:
            hyp_snaps = []
            for m in range(self.n_reroll_samples):
                e.restore(snap, reseed=search_rng.randrange(1 << 30))
                if not _replay_actions_on_env(e, pref):
                    continue
                if e.special is not None or e.progress.gold < e.reroll_cost():
                    continue
                e.reroll()
                # Evaluate hypothetical next screen with best of v2 & v3 greedy (no further reroll)
                hyp_snap = e.snapshot()
                for mn in ("v2", "v3"):
                    e.restore(hyp_snap, reseed=search_rng.randrange(1 << 30))
                    _rollout_screen_policy(e, self.models[mn], self.shop_enc, self.device, allow_reroll=False, temperature=0.0, last_won=last_won)
                    hyp_snaps.append((m, e.snapshot()))
            if hyp_snaps:
                rr_plans.append({"source": src, "prefix": pref, "hyp_snaps": hyp_snaps})

        return stay_plans, rr_plans

    @torch.no_grad()
    def decide_and_place_round(
        self,
        env: FastShopEnv,
        *,
        start_rating: float,
        search_rng: random.Random,
        last_won: float = 0.5,
        perfect10_so_far: bool = True,
    ) -> Tuple[dict, dict]:
        """Execute legal plan search on `env` (with optional legal rerolls) and return (final_placed_board, info)."""
        t0 = time.perf_counter()
        rnd = int(env.progress.round)
        pw = int(env.progress.wins)
        bm = start_rating < 400.0

        # Sample ONE CRN set of TRAIN opponents & battle seeds for this round (strictly TRAIN bank!)
        crn_opps = self.train_mm.sample_matched(
            cur_rating=start_rating, round_num=rnd, player_wins=pw, k=self.n_crn_opps, rng=search_rng,
        )
        crn_seeds = [search_rng.randrange(1 << 30) for _ in range(self.n_crn_opps)]

        chosen_src = "end_now"
        rerolls_taken = 0
        total_cands = 0

        for depth in range(self.max_reroll_depth + 1):
            snap = env.snapshot()
            allow_rr = (depth < self.max_reroll_depth) and (env.special is None)
            stay_plans, rr_plans = self._propose_screen_candidates(
                snap, search_rng, last_won=last_won, allow_reroll_plans=allow_rr,
            )

            # Flatten ALL snaps (stay + hypothetical rerolls) into ONE single GPU + C++ batch!
            all_snaps = [p["snap_end"] for p in stay_plans]
            rr_slices = []
            for rp in rr_plans:
                s0 = len(all_snaps)
                for _, hsn in rp["hyp_snaps"]:
                    all_snaps.append(hsn)
                rr_slices.append((s0, len(all_snaps), rp))

            total_cands += len(all_snaps)
            q_all, p_all = self._eval_terminal_snaps(
                all_snaps, start_rating=start_rating, search_rng=search_rng,
                crn_opps=crn_opps, crn_seeds=crn_seeds, perfect10_so_far=perfect10_so_far,
            )

            # Best stay-on-screen plan
            best_stay_i = int(np.argmax(q_all[: len(stay_plans)]))
            best_stay_q = float(q_all[best_stay_i])
            best_stay = stay_plans[best_stay_i]

            # Best reroll plan (for each hypothetical screen m, take max(v2, v3), then average over M independent screens!)
            best_rr_q = -1e18
            best_rr = None
            for s0, s1, rp in rr_slices:
                by_m: Dict[int, List[float]] = {}
                for k, (m_id, _) in enumerate(rp["hyp_snaps"]):
                    by_m.setdefault(m_id, []).append(float(q_all[s0 + k]))
                mean_q = float(np.mean([max(vs) for vs in by_m.values()]))
                if mean_q > best_rr_q:
                    best_rr_q = mean_q
                    best_rr = rp

            # If reroll beats staying (require a tiny +0.02 margin to avoid pointless churn), commit prefix + REAL reroll!
            if best_rr is not None and best_rr_q > best_stay_q + 0.02:
                _replay_actions_on_env(env, best_rr["prefix"])
                if env.special is None and env.progress.gold >= env.reroll_cost():
                    env.reroll()
                    rerolls_taken += 1
                    continue
            # Otherwise commit the winning stay-on-screen plan onto the real `env` and break!
            _replay_actions_on_env(env, best_stay["seq"])
            chosen_src = best_stay["source"]
            break

        # Final execution polish (runs ONCE on the chosen board!)
        rerank_opps = [crn_opps[:16]] if self.final_placer_mode == "online_rerank" else None
        placed_list, _ = place_and_score_boards(
            [env], self.placer, self.sim, self.cat, [[crn_opps[0]]], self.train_bank.cache,
            mode=self.final_placer_mode, below_master=bm, rng=search_rng,
            rerank_train_opps=rerank_opps, rerank_train_cache=self.train_bank.cache,
        )
        placed = placed_list[0]
        dt = time.perf_counter() - t0
        return placed, {
            "source": chosen_src,
            "rerolls_taken": rerolls_taken,
            "n_cands": total_cands,
            "sec": dt,
        }
