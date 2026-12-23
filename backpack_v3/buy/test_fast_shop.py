"""Comprehensive rule-parity, crafting, shop-modifier, and throughput audit for FastShopEnv."""
from __future__ import annotations

import json
import random
import time
from collections import Counter

from backpack_v3 import ROOT
from backpack_v3.buy.fast_shop import FastShopEnv, get_shop_modifier_keys
from backpack_v3.catalog import get_catalog_v3
from backpack_v3.legality import is_valid_layout_v3
from backpack_v3.sim_backend import evaluate_candidates_batch


def test_shop_modifiers() -> None:
    mods = sorted(get_shop_modifier_keys())
    print(f"[1/4] Auto-detected {len(mods)} zero-hardcoding shop-modifier items:")
    print("  ", ", ".join(mods[:25]))
    if len(mods) > 25:
        print("  ", ", ".join(mods[25:]))
    # Spot check known mechanics exist WITHOUT hardcoding them in production code
    expected_samples = ["Customer Card", "Box of Riches", "Wolf Emblem", "Rainbow Badge"]
    missing = [k for k in expected_samples if k not in mods]
    assert not missing, f"Missing expected auto-detected shop mods: {missing}"
    print(f"  PASS: All key shop-affecting item families automatically detected!")


def test_parity_with_live_shop() -> None:
    from backpack_v2.live_shop import LiveShopEnv
    print("\n[2/4] Running bit-exact parity audit vs backpack_v2.LiveShopEnv...")
    t_live = 0.0
    t_fast = 0.0
    n_actions = 0

    for seed in (101, 202, 303):
        t0 = time.perf_counter()
        live = LiveShopEnv("Reaper", seed=seed)
        t_live += time.perf_counter() - t0

        t0 = time.perf_counter()
        fast = FastShopEnv("Reaper", seed=seed, auto_activate_shop_mods=False)
        t_fast += time.perf_counter() - t0

        rng = random.Random(seed + 999)
        for rnd in range(1, 13):
            # Compare offers, gold, reroll_cost, special_shop
            lo = [(None if o is None else (o.item, o.price, o.sale, o.locked)) for o in live.offers]
            fo = [(None if o is None else (o.item, o.price, o.sale, o.locked)) for o in fast.offers]
            assert lo == fo, f"Seed {seed} R{rnd} offer mismatch:\n  live={lo}\n  fast={fo}"
            assert live.progress.gold == fast.progress.gold, f"Gold mismatch: {live.progress.gold} vs {fast.progress.gold}"
            assert live.special == fast.special, f"Special mismatch: {live.special} vs {fast.special}"
            assert live.base_health == fast.base_health, f"HP mismatch: {live.base_health} vs {fast.base_health}"

            # Take 4-6 identical random actions per round
            for _ in range(5):
                acts = []
                for s in range(5):
                    if fast.offers[s] is not None and fast.progress.gold >= fast.offers[s].price:
                        acts.append(("buy", s))
                    if fast.offers[s] is not None and fast.special is None:
                        acts.append(("lock", s))
                if fast.progress.gold >= fast.reroll_cost():
                    acts.append(("reroll", 0))
                if not acts:
                    break
                act, arg = rng.choice(acts)
                n_actions += 1
                if act == "buy":
                    t0 = time.perf_counter(); live.buy(arg); t_live += time.perf_counter() - t0
                    t0 = time.perf_counter(); fast.buy(arg); t_fast += time.perf_counter() - t0
                elif act == "lock":
                    nv = not fast.offers[arg].locked
                    t0 = time.perf_counter(); live.lock(arg, nv); t_live += time.perf_counter() - t0
                    t0 = time.perf_counter(); fast.lock(arg, nv); t_fast += time.perf_counter() - t0
                elif act == "reroll":
                    t0 = time.perf_counter(); live.reroll(); t_live += time.perf_counter() - t0
                    t0 = time.perf_counter(); fast.reroll(); t_fast += time.perf_counter() - t0

                lo = [(None if o is None else (o.item, o.price, o.sale, o.locked)) for o in live.offers]
                fo = [(None if o is None else (o.item, o.price, o.sale, o.locked)) for o in fast.offers]
                assert lo == fo, f"Seed {seed} R{rnd} post-{act}({arg}) offer mismatch:\n  live={lo}\n  fast={fo}"
                assert live.progress.gold == fast.progress.gold
                assert live.reroll_cost() == fast.reroll_cost()

            t0 = time.perf_counter(); live.end_shop(); t_live += time.perf_counter() - t0
            t0 = time.perf_counter(); fast.end_shop(); t_fast += time.perf_counter() - t0
            won = (rnd % 2 == 1)
            t0 = time.perf_counter(); live.settle(won); t_live += time.perf_counter() - t0
            t0 = time.perf_counter(); fast.settle(won); t_fast += time.perf_counter() - t0
            if fast.progress.terminated:
                assert live.progress.terminated
                break

    print(f"  PASS: 100% bit-exact parity across 3 seeds × 12 rounds ({n_actions} shop actions)!")
    print(f"  Speed: LiveShopEnv={t_live*1000:.1f}ms vs FastShopEnv={t_fast*1000:.1f}ms ({t_live/max(t_fast,1e-9):.1f}x faster!)")


def test_full_episodes_with_crafting_and_combat() -> None:
    print("\n[3/4] Running 15 full 18-round Reaper episodes (Buy + Craft + ShopMod + BatchDirectPlacer + v0.7.6 combat)...")
    from backpack_v3.affinity_placer import FastAffinityPlacer
    from backpack_v3.batch_direct import BatchDirectPlacer, count_satisfied_fusions
    from backpack_v3.model import V5SurrogateScorer
    from backpack_v3.sim_backend import PackedOpponentCache, assemble_for_sim_v3, get_v3_simulator
    from backpack_v3.spatial_policy import SpatialPolicyRunner, load_spatial_policy

    cat = get_catalog_v3()
    sim = get_v3_simulator()
    opp_cache = PackedOpponentCache(sim, cat.bag_keys)
    ckpt_dir = ROOT / "output" / "backpack_v3" / "checkpoints"
    pm, pd, _ = load_spatial_policy(ckpt_dir / "spatial_policy_v5_r5.pt")
    pol = SpatialPolicyRunner(pm, pd, cat)
    aff = FastAffinityPlacer.from_checkpoint(ckpt_dir / "affinity_r5_best.pt", cat=cat, use_causal_physics=True)
    surr = V5SurrogateScorer.from_checkpoints([ckpt_dir / "v5_r5_best.pt"], cat=cat)
    placer = BatchDirectPlacer(pol, surr, aff, cat=cat, chunk_b=64)

    bronze_path = ROOT / "output" / "backpack_v3" / "buy" / "ladder_opponents" / "bronze.json"
    bronze_raw = json.loads(bronze_path.read_text(encoding="utf-8"))
    opps_by_round: dict[int, list[dict]] = {}
    for b in bronze_raw:
        opps_by_round.setdefault(int(b["round"]), []).append(b)

    env = FastShopEnv("Reaper", seed=1)
    rng = random.Random(42)

    total_rounds = 0
    total_actions = 0
    total_shop_s = 0.0
    total_place_s = 0.0
    total_sim_s = 0.0
    craft_requested = 0
    craft_satisfied_by_placer = 0
    craft_resolved_in_engine = 0
    craft_fused_next_round = 0
    shop_mod_toggles = 0
    subclasses_seen = Counter()
    skill_rounds_seen = 0
    wins_list = []

    for ep in range(15):
        t0 = time.perf_counter()
        env.reset(seed=1000 + ep)
        total_shop_s += time.perf_counter() - t0

        while not env.progress.terminated:
            rnd = env.progress.round
            if env.special == "skill":
                skill_rounds_seen += 1

            # Take realistic buy / lock / reroll / sell / toggle_shop_mod / toggle_craft actions
            for _step in range(12):
                t0 = time.perf_counter()
                # Priority 1: on special shop (R4/R8/R10), buy an affordable offer!
                if env.special is not None:
                    aff = [i for i, o in enumerate(env.offers) if o is not None and env.progress.gold >= o.price]
                    if aff:
                        slot = rng.choice(aff)
                        env.buy(slot)
                        total_actions += 1
                        if env.subclass:
                            subclasses_seen[env.subclass] += 1
                        total_shop_s += time.perf_counter() - t0
                        continue
                # Try toggling shop mods occasionally
                mods_owned = [e for e in env.items + env.storage if e["id"] in env.shop_mod_keys]
                if mods_owned and rng.random() < 0.25:
                    env.toggle_shop_mod(rng.choice(mods_owned)["_shop_uid"])
                    shop_mod_toggles += 1
                    total_actions += 1
                    total_shop_s += time.perf_counter() - t0
                    continue
                # Buy affordable items preferring bags early or random
                aff = [i for i, o in enumerate(env.offers) if o is not None and env.progress.gold >= o.price]
                if aff and rng.random() < 0.72:
                    env.buy(rng.choice(aff))
                    total_actions += 1
                elif env.progress.gold >= env.reroll_cost() and env.rerolls < 3:
                    env.reroll()
                    total_actions += 1
                elif len(env.items) + len(env.storage) > 12 and rng.random() < 0.15:
                    sellable = [e for e in env.storage if not cat.spec_of(e["id"]).is_bag]
                    if sellable:
                        env.sell_uid(rng.choice(sellable)["_shop_uid"])
                        total_actions += 1
                    else:
                        total_shop_s += time.perf_counter() - t0
                        break
                else:
                    total_shop_s += time.perf_counter() - t0
                    break
                total_shop_s += time.perf_counter() - t0

            # Req 2: Check craftable recipes & toggle up to 2 crafts ON!
            t0 = time.perf_counter()
            craftables = env.list_craftable_recipes(max_groups=8)
            expected_fused_ids = []
            for grp in craftables[:2]:
                if env.toggle_craft(grp):
                    expected_fused_ids.append(grp["fused_id"])
            n_req = len(env.active_fusions)
            craft_requested += n_req
            total_shop_s += time.perf_counter() - t0

            # Place board with BatchDirectPlacer enforcing active_fusions!
            t0 = time.perf_counter()
            raw_board = {
                "character": env.character,
                "round": rnd,
                "rating": 400.0,
                "items": env.items,
                "storage": env.storage,
            }
            res = placer.place_batch(
                [raw_board],
                k_per_state=6,
                lns_waves=1,
                repairs_per_wave=4,
                do_bag_polish=False,
                do_gem_polish=False,
                active_fusions_list=[env.active_fusions],
                keep_storage_uids_list=[env.keep_storage_uids],
                require_active_uids_list=[env.require_active_uids],
                seed=ep * 100 + rnd,
            )[0]
            placed = res["board"]
            total_place_s += time.perf_counter() - t0

            assert is_valid_layout_v3(placed, cat), f"Illegal layout ep={ep} r={rnd}"
            sat, _ = count_satisfied_fusions(placed, env.active_fusions, cat)
            craft_satisfied_by_placer += sat

            t0 = time.perf_counter()
            env.adopt_layout(placed)
            combat_board = env.end_shop()
            n_pending = len(env.pending_fusions)
            craft_resolved_in_engine += min(n_req, n_pending)
            total_shop_s += time.perf_counter() - t0

            # Fight a real Bronze opponent in v0.7.6!
            t0 = time.perf_counter()
            r_opps = opps_by_round[rnd]
            opp = r_opps[rng.randrange(len(r_opps))]
            ca = assemble_for_sim_v3(combat_board, cat.bag_keys)
            ch = sim.pack_side(ca, strict=True)
            oh = opp_cache.get(opp)
            opt = sim.make_options(seed=ep * 1000 + rnd, round_id=rnd, below_master=True, formal_ev_gate=500000, max_time=90.0)
            res_sim = sim.run_batch([(ch, oh, opt)], n_threads=1, training=True)[0]
            won = bool(res_sim.player_wins)
            total_sim_s += time.perf_counter() - t0

            pre_counts = Counter(e["id"] for e in env.items + env.storage)
            t0 = time.perf_counter()
            _, _, done = env.settle(won)
            total_shop_s += time.perf_counter() - t0

            if not done and n_pending > 0:
                post_counts = Counter(e["id"] for e in env.items + env.storage)
                for fid in expected_fused_ids:
                    if post_counts[fid] > pre_counts[fid]:
                        craft_fused_next_round += 1

            total_rounds += 1
        wins_list.append(env.progress.wins)

    print(f"  PASS: 15 episodes ({total_rounds} rounds, {total_actions} shop actions) finished with 0 crashes & 100% legal boards!")
    print(f"  Avg wins (random policy vs Bronze): {sum(wins_list)/len(wins_list):.2f} (min={min(wins_list)}, max={max(wins_list)})")
    print(f"  R8 Subclasses observed: {dict(subclasses_seen)} | Skill rounds seen: {skill_rounds_seen}")
    print(f"  Shop-mod toggles executed: {shop_mod_toggles}")
    print(f"  Crafting pipeline: requested={craft_requested} | placer_satisfied={craft_satisfied_by_placer} "
          f"| engine_pending={craft_resolved_in_engine} | fused_next_round={craft_fused_next_round}")
    print(f"  Timing breakdown ({total_rounds} rounds):")
    print(f"    Shop engine (all buy/reroll/craft/adopt/settle): {total_shop_s*1000/max(total_rounds,1):.2f} ms/round "
          f"({total_shop_s*1000/max(total_actions,1):.2f} ms/action)")
    print(f"    Placement (batch=1 unbatched):                   {total_place_s*1000/max(total_rounds,1):.2f} ms/round")
    print(f"    v0.7.6 combat (1 opp):                           {total_sim_s*1000/max(total_rounds,1):.2f} ms/round")


def test_pure_shop_throughput() -> None:
    print("\n[4/4] Measuring pure FastShopEnv throughput (100 full 18-round runs, no placement)...")
    env = FastShopEnv("Reaper", seed=1)
    t0 = time.perf_counter()
    n_rounds = 0
    n_acts = 0
    for ep in range(100):
        env.reset(seed=5000 + ep)
        while not env.progress.terminated:
            for _ in range(4):
                if env.offers[0] is not None and env.progress.gold >= env.offers[0].price:
                    env.buy(0); n_acts += 1
                elif env.progress.gold >= env.reroll_cost():
                    env.reroll(); n_acts += 1
                else:
                    break
            env.list_craftable_recipes(max_groups=8)
            env.end_shop()
            env.settle(env.progress.round <= 10)
            n_rounds += 1
    dt = time.perf_counter() - t0
    print(f"  100 games ({n_rounds} rounds, {n_acts} actions) in {dt:.2f}s -> "
          f"{dt*1000/n_rounds:.2f} ms/round | {n_rounds/dt:.1f} rounds/s | {100/dt:.1f} games/s!")


if __name__ == "__main__":
    test_shop_modifiers()
    test_parity_with_live_shop()
    test_full_episodes_with_crafting_and_combat()
    test_pure_shop_throughput()
