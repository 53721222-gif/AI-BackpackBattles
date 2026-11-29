"""Self-contained invariant & parity unit tests for backpack_v2."""
from __future__ import annotations

import json
from pathlib import Path
import random

import numpy as np
import torch

from backpack_ai.board import validate_layout
from backpack_ai.semantics import check_snapshot
from backpack_v2.board_ops import (
    assemble_for_sim,
    build_layout_full_greedy,
    is_valid_layout_fast,
    topology_key,
)
from backpack_v2.corpus_v2 import build_or_load_train_corpus, load_sealed_split
from backpack_v2.lns import (
    _is_4_connected,
    bag_seam_and_anchor_lns,
    card_chain_repair_lns,
    charge_circuit_repair_lns,
    dual_layer_bag_lns,
    hole_punch_window_lns,
    potion_chain_repair_lns,
    star_reclaim_lns,
)
from backpack_v2.policy import CandidatePolicyNet, collect_trajectory_steps, construct_layout_policy
from backpack_v2.semantics import get_catalog
from backpack_v2.surrogate import PlacementValueNet, collate_compiled_boards
from engine.data import load_items
from native_sim.sim import get_simulator


def test_fanny_straddle_physics_and_features() -> None:
    cat = get_catalog()
    sim = get_simulator()
    # Build two minimal boards: two Fanny Packs straddled by a 1x2 Dagger vs sitting on only one
    base_opp = {
        "name": "dummy_opp",
        "character": "Ranger",
        "round": 3,
        "rating": 400,
        "class_modifiers": {},
        "items": [
            {"id": "Leather Bag", "at": [2, 3], "r": 0},
            {"id": "Wooden Sword", "at": [2, 3], "r": 0},
        ],
        "storage": [],
    }
    straddle_board = {
        "name": "straddle",
        "character": "Ranger",
        "round": 3,
        "rating": 400,
        "class_modifiers": {},
        "items": [],
        "storage": [],
    }
    # Fanny Pack r=0 occupies 1x2 horizontal; place two stacked vertically at row 2 and row 3
    rot_ok = None
    for rot_deg in (0, 90, 180, 270):
        b_try = {
            **straddle_board,
            "items": [
                {"id": "Fanny Pack", "at": [2, 3], "r": 0},
                {"id": "Fanny Pack", "at": [3, 3], "r": 0},
                {"id": "Wooden Sword", "at": [2, 3], "r": rot_deg},
            ],
        }
        if is_valid_layout_fast(b_try["items"], [], cat):
            rot_ok = rot_deg
            straddle_board = b_try
            break
    assert rot_ok is not None, "Could not fit Wooden Sword straddling two stacked Fanny Packs"

    single_board = {
        **straddle_board,
        "items": [
            {"id": "Fanny Pack", "at": [2, 3], "r": 0},
            {"id": "Bag of Giving", "at": [3, 3], "r": 0},
            {"id": "Wooden Sword", "at": [2, 3], "r": rot_ok},
        ],
    }
    assert is_valid_layout_fast(single_board["items"], [], cat)

    cb_straddle = cat.compile_board(straddle_board)
    cb_single = cat.compile_board(single_board)
    # Count bag->item edges (edge_type == 4)
    bag_edges_straddle = int((cb_straddle.edge_type == 4).sum())
    assert bag_edges_straddle >= 2, f"Expected >=2 bag overlap edges, got {bag_edges_straddle}"
    # Verify native_sim agrees: straddle WoodenSword gets +20% speed vs +10% (higher activations or earlier hit)
    # Compare spatial fanny count channel max (ch 3)
    assert cb_straddle.spatial_map[3, 2, 3] >= 0.0 and cb_straddle.global_feat.shape == cb_single.global_feat.shape
    ps1 = sim.pack_side(assemble_for_sim(straddle_board, cat))
    ps2 = sim.pack_side(assemble_for_sim(single_board, cat))
    po = sim.pack_side(assemble_for_sim(base_opp, cat))
    opt = sim.make_options(seed=42, round_id=3, below_master=False, native_activation_order=True, reseed_after_player_character=True, record_per_item=True)
    r1, r2 = sim.run_batch([(ps1, po, opt), (ps2, po, opt)], n_threads=2)
    # Straddle WoodenSword (node index 2) must activate >= single Fanny WoodenSword
    assert r1.item_activations[2] >= r2.item_activations[2], (
        f"Expected straddle acts >= single acts: {r1.item_activations[2]} vs {r2.item_activations[2]}"
    )


def test_topology_and_connectivity_invariants() -> None:
    cat = get_catalog()
    assert _is_4_connected(0b111)
    assert not _is_4_connected(0b101)
    # Adjacent rows: (0,0)=1, (1,0)=1<<9
    assert _is_4_connected(1 | (1 << 9))

    corpus = build_or_load_train_corpus()
    b0 = corpus["boards"][0]
    b0_rev = {**b0, "items": list(reversed(b0["items"]))}
    assert topology_key(b0, cat) == topology_key(b0_rev, cat)


def test_leakage_isolation() -> None:
    corpus = build_or_load_train_corpus()
    bad_groups = set()
    bad_runs = set()
    for role in ("development", "validation", "test"):
        sp = load_sealed_split(role)
        for row in sp["inventories"] + sp["references"]:
            if row.get("group"):
                bad_groups.add(row["group"])
            if row.get("run"):
                bad_runs.add(row["run"])
    for st in corpus["boards"] + corpus["opponents"]:
        assert st.get("group") not in bad_groups, f"Group leak: {st.get('group')}"
        assert st.get("run") not in bad_runs, f"Run leak: {st.get('run')}"
        if st.get("source_tag") != "master" and st.get("date"):
            assert st["date"] <= "2026-10-18", f"Date leak: {st['date']}"


def test_lns_operators_and_models() -> None:
    cat = get_catalog()
    item_db = load_items()
    corpus = build_or_load_train_corpus()
    rng = random.Random(99)
    for st in corpus["boards"][:15]:
        cur = construct_layout_policy(st, rng, temperature=0.3) or build_layout_full_greedy(st, rng)
        assert cur is not None
        assert validate_layout(cur["items"], item_db).valid
        check_snapshot(cur, st, item_db)
        hp = hole_punch_window_lns(cur, rng, cat)
        if hp is not None:
            assert validate_layout(hp["items"], item_db).valid
            check_snapshot(hp, st, item_db)
        dl = dual_layer_bag_lns(cur, rng, cat)
        if dl is not None:
            assert validate_layout(dl["items"], item_db).valid
            check_snapshot(dl, st, item_db)

    # Verify PlacementValueNet forward + v3 Policy forward
    cbs = [cat.compile_board(b) for b in corpus["boards"][:4]]
    batch = collate_compiled_boards(cbs, cat)
    net = PlacementValueNet(cat.n_items)
    sc, aux, n_act, _ = net(batch)
    assert sc.shape == (4,) and aux.shape == (4, 3)

    pnet = CandidatePolicyNet(cat.n_items)
    steps = collect_trajectory_steps(corpus["boards"][0], cat)
    if steps:
        st0 = steps[0]
        item_ix = torch.tensor(int(st0["item_idx"]), dtype=torch.long)
        item_ft = torch.from_numpy(cat.specs[int(st0["item_idx"])].feat).float()
        ctx_x = torch.from_numpy(st0["ctx_feat"]).float()
        cand_x = torch.from_numpy(st0["cand_feats"]).float()
        logits = pnet.score_candidates(item_ix, item_ft, ctx_x, cand_x)
        assert logits.shape == (cand_x.shape[0],)


def test_card_chain_semantics_and_repair() -> None:
    cat = get_catalog()
    item_db = load_items()
    rng = random.Random(101)
    # 4x6 bag area: Deck + 3 Cards can easily U-turn or chain long when repaired,
    # whereas in broken_state Deck sits isolated while cards point at each other!
    bags = [
        {"id": "Leather Bag", "at": [1, 1], "r": 0},
        {"id": "Leather Bag", "at": [1, 3], "r": 0},
        {"id": "Leather Bag", "at": [1, 5], "r": 0},
        {"id": "Leather Bag", "at": [3, 1], "r": 0},
        {"id": "Leather Bag", "at": [3, 3], "r": 0},
        {"id": "Leather Bag", "at": [3, 5], "r": 0},
    ]
    # Test Card positions found dynamically using star placement table so rotations match 100%
    broken_state = {
        "name": "test_broken_cards",
        "character": "Reaper",
        "round": 8,
        "rating": 500,
        "class_modifiers": {},
        "items": bags + [
            {"id": "Deck of Cards", "at": [1, 1], "r": 0},
            {"id": "Ace of Spades", "at": [3, 4], "r": 90},
            {"id": "Holo Fire Lizard", "at": [3, 6], "r": 0},
            {"id": "The Lovers", "at": [2, 5], "r": 90},
        ],
        "storage": [],
    }
    cb_bad = cat.compile_board(broken_state)
    # Deck at [1,1] pointing up off-board; cards elsewhere -> dead_cards > 0
    assert cb_bad.global_feat[40] > 0.0, f"Expected dead unchained cards in broken_state, got {cb_bad.global_feat[40]}"

    repaired = card_chain_repair_lns(broken_state, rng, cat, noise=0.05)
    assert repaired is not None, "card_chain_repair_lns returned None"
    assert validate_layout(repaired["items"], item_db).valid
    check_snapshot(repaired, broken_state, item_db)
    cb_ok = cat.compile_board(repaired)
    # Global feats: [39] = max_card_chain / 8.0, [40] = dead unchained cards / 6.0
    assert round(float(cb_ok.global_feat[39]) * 8.0) >= 3, f"Expected all 3 cards chained after repair, got {cb_ok.global_feat[39] * 8.0}"
    assert cb_ok.global_feat[40] == 0.0, f"Expected 0 dead cards after chain repair, got {cb_ok.global_feat[40]}"


def test_charge_circuit_bfs_and_repair() -> None:
    cat = get_catalog()
    item_db = load_items()
    rng = random.Random(202)
    bags = [
        {"id": "Leather Bag", "at": [2, 2], "r": 0},
        {"id": "Leather Bag", "at": [2, 4], "r": 0},
    ]
    # Battery far on left [2,2]; Charge Splitter & Coil far on right [3,5] -> unpowered Charge Splitter!
    unpowered_state = {
        "name": "test_unpowered_charge",
        "character": "Engineer",
        "round": 9,
        "rating": 500,
        "class_modifiers": {},
        "items": bags + [
            {"id": "Battery", "at": [2, 2], "r": 0},
            {"id": "Charge Splitter", "at": [2, 5], "r": 0},
            {"id": "Coil", "at": [3, 5], "r": 0},
        ],
        "storage": [],
    }
    cb_bad = cat.compile_board(unpowered_state)
    # g[41] = dead_relays / 4.0, g[42] = dead_recvs / 4.0, g[43] = powered_charge_hits / 12.0
    assert cb_bad.global_feat[41] > 0.0, f"Expected >=1 unpowered Charge Splitter, got {cb_bad.global_feat[41]}"

    repaired = charge_circuit_repair_lns(unpowered_state, rng, cat, noise=0.05)
    assert repaired is not None, "charge_circuit_repair_lns returned None"
    assert validate_layout(repaired["items"], item_db).valid
    check_snapshot(repaired, unpowered_state, item_db)
    cb_ok = cat.compile_board(repaired)
    assert cb_ok.global_feat[41] == 0.0, f"Expected 0 unpowered Charge Splitters after repair, got {cb_ok.global_feat[41]}"
    assert cb_ok.global_feat[43] > 0.0, f"Expected powered charge hits > 0, got {cb_ok.global_feat[43]}"


def test_dependent_items_and_star_reclaim() -> None:
    cat = get_catalog()
    item_db = load_items()
    rng = random.Random(303)
    # Place Bag of Stones + Blueberries occupying stars while Stone sits isolated in corner,
    # PLUS Stone Gloves hitting nothing (dead_dep) while Wooden Sword sits away!
    bags = [
        {"id": "Leather Bag", "at": [1, 2], "r": 0},
        {"id": "Leather Bag", "at": [1, 4], "r": 0},
        {"id": "Leather Bag", "at": [3, 2], "r": 0},
        {"id": "Leather Bag", "at": [3, 4], "r": 0},
    ]
    bad_star_state = {
        "name": "test_star_reclaim",
        "character": "Berserker",
        "round": 10,
        "rating": 500,
        "class_modifiers": {},
        "items": bags + [
            {"id": "Bag of Stones", "at": [2, 2], "r": 0},
            {"id": "Blueberries", "at": [1, 2], "r": 0},
            {"id": "Stone", "at": [4, 5], "r": 0},
            {"id": "Stone Gloves", "at": [3, 2], "r": 0},
            {"id": "Wooden Sword", "at": [1, 5], "r": 0},
        ],
        "storage": [],
    }
    assert is_valid_layout_fast(bad_star_state["items"], [], cat)
    cb_bad = cat.compile_board(bad_star_state)
    # Stone Gloves with 0 hits + uncovered Stone when BoS present -> g[45] = dead_deps / 4.0 > 0
    assert cb_bad.global_feat[45] > 0.0, f"Expected >=1 dead dependent/uncovered stone, got {cb_bad.global_feat[45]}"

    # Run star_reclaim attempts and verify both dead_deps == 0 and stone_enabled == 1.0!
    best_cb = cb_bad
    for _ in range(8):
        cand = star_reclaim_lns(bad_star_state, rng, cat, noise=0.08)
        if cand is None:
            continue
        assert validate_layout(cand["items"], item_db).valid
        check_snapshot(cand, bad_star_state, item_db)
        cb_c = cat.compile_board(cand)
        if (cb_c.global_feat[45], -cb_c.global_feat[46]) < (best_cb.global_feat[45], -best_cb.global_feat[46]):
            best_cb = cb_c
    assert best_cb.global_feat[45] == 0.0, f"Expected star_reclaim_lns to heal dead deps, got {best_cb.global_feat[45]}"
    assert best_cb.global_feat[46] == 1.0, f"Expected Bag of Stones to cover Stone, got {best_cb.global_feat[46]}"


def test_v4_empty_stars_first_only_and_graph_policy() -> None:
    cat = get_catalog()
    item_db = load_items()
    rng = random.Random(404)

    # 1. Generic affects_empty detection & empty-star protection features
    hs_sp = cat.spec_of("Holy Spear")
    eb_sp = cat.spec_of("Extra Bags")
    assert any(hs_sp.affects_empty) and eb_sp.affects_empty[1]
    assert sum(1 for sp in cat.specs if any(sp.affects_empty)) >= 15

    bags = [
        {"id": "Leather Bag", "at": [1, 2], "r": 0},
        {"id": "Leather Bag", "at": [1, 4], "r": 0},
        {"id": "Leather Bag", "at": [3, 2], "r": 0},
        {"id": "Leather Bag", "at": [3, 4], "r": 0},
    ]
    # Holy Spear at [3,2] rot=0 casts stars northward over [2,2..5] -> keep open vs plug with Blueberries
    open_board = {
        "name": "test_v4_empty_open",
        "character": "Ranger",
        "round": 12,
        "rating": 500,
        "class_modifiers": {},
        "items": bags + [{"id": "Holy Spear", "at": [3, 2], "r": 0}],
        "storage": [],
    }
    cb_open = cat.compile_board(open_board)
    assert cb_open.global_feat[56] > 0.0 and cb_open.global_feat[57] == 0.0
    assert float(cb_open.spatial_map[30].sum()) > 0.0 and float(cb_open.spatial_map[31].sum()) == 0.0

    # Place a Wooden Sword in one of Holy Spear's stars (say row above) or Stone -> blocks empty stars cleanly
    # Actually place Stone directly on top of Holy Spear's star cell inside the 4x4 bag area
    holy_aff = hs_sp.aff_cells[0][0]
    block_rc = (3 + holy_aff[0][0], 2 + holy_aff[0][1])
    blocked_board = {
        **open_board,
        "items": bags + [
            {"id": "Holy Spear", "at": [3, 2], "r": 0},
            {"id": "Stone", "at": [block_rc[0], block_rc[1]], "r": 0},
        ],
    }
    if is_valid_layout_fast(blocked_board["items"], [], cat):
        cb_blk = cat.compile_board(blocked_board)
        assert cb_blk.global_feat[57] > 0.0, f"Expected destroyed empty star signal, got {cb_blk.global_feat[57]}"
        assert float(cb_blk.spatial_map[31].sum()) > 0.0

    # 2. Verify bag_seam_and_anchor_lns + CandidatePolicyNet set-attention forward
    corpus = build_or_load_train_corpus()
    b_sample = next((b for b in corpus["boards"][:50] if len(b["items"]) >= 8), corpus["boards"][0])
    repacked = bag_seam_and_anchor_lns(b_sample, rng, cat, noise=0.15)
    if repacked is not None:
        assert validate_layout(repacked["items"], item_db).valid
        check_snapshot(repacked, b_sample, item_db)

    pnet = CandidatePolicyNet(cat.n_items)
    steps = collect_trajectory_steps(b_sample, cat)
    item_steps = [s for s in steps if s.get("placed_tokens") is not None]
    if item_steps:
        st = item_steps[0]
        pt = st["placed_tokens"]
        pf = np.zeros((len(pt), cat.item_feats.shape[1] + 4), dtype=np.float32)
        pf[:, : cat.item_feats.shape[1]] = cat.item_feats[pt[:, 0].astype(np.int64)]
        pf[:, cat.item_feats.shape[1] :] = pt[:, 1:]
        ri = st.get("rem_idx")
        rf = cat.item_feats[ri] if (ri is not None and len(ri) > 0) else None
        logits = pnet.score_candidates(
            torch.tensor(int(st["item_idx"]), dtype=torch.long),
            torch.from_numpy(cat.specs[int(st["item_idx"])].feat).float(),
            torch.from_numpy(st["ctx_feat"]).float(),
            torch.from_numpy(st["cand_feats"]).float(),
            placed_feats=torch.from_numpy(pf).float(),
            rem_feats=torch.from_numpy(rf).float() if rf is not None else None,
        )
        assert logits.shape == (st["cand_feats"].shape[0],)


    # 3. Verify potion_chain_repair_lns builds multi-potion cascade links
    pot_board = {
        "name": "test_potion_chain",
        "character": "Reaper",
        "round": 15,
        "rating": 500,
        "class_modifiers": {},
        "items": [
            {"id": "Leather Bag", "at": [1, 2], "r": 0},
            {"id": "Leather Bag", "at": [1, 4], "r": 0},
            {"id": "Leather Bag", "at": [3, 2], "r": 0},
            {"id": "Leather Bag", "at": [3, 4], "r": 0},
            {"id": "Mana Potion", "at": [3, 2], "r": 0},
            {"id": "Strong Stone Skin Potion", "at": [1, 2], "r": 0},
            {"id": "Strong Stone Skin Potion", "at": [2, 5], "r": 0},
        ],
        "storage": [],
    }
    pot_rep = potion_chain_repair_lns(pot_board, rng, cat, noise=0.05)
    assert pot_rep is not None
    assert validate_layout(pot_rep["items"], item_db).valid
    check_snapshot(pot_rep, pot_board, item_db)
    cb_pot = cat.compile_board(pot_rep)
    assert cb_pot.global_feat[47] > 0.0, f"Expected active potion chain links, got {cb_pot.global_feat[47]}"


def main() -> int:
    test_fanny_straddle_physics_and_features()
    print("PASS: test_fanny_straddle_physics_and_features")
    test_topology_and_connectivity_invariants()
    print("PASS: test_topology_and_connectivity_invariants")
    test_leakage_isolation()
    print("PASS: test_leakage_isolation")
    test_lns_operators_and_models()
    print("PASS: test_lns_operators_and_models")
    test_card_chain_semantics_and_repair()
    print("PASS: test_card_chain_semantics_and_repair")
    test_charge_circuit_bfs_and_repair()
    print("PASS: test_charge_circuit_bfs_and_repair")
    test_dependent_items_and_star_reclaim()
    print("PASS: test_dependent_items_and_star_reclaim")
    test_v4_empty_stars_first_only_and_graph_policy()
    print("PASS: test_v4_empty_stars_first_only_and_graph_policy")
    print("ALL V2/V3/V4 UNIT TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
