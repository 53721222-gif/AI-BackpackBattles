"""Counterfactual placement dataset generator for Gate 2 surrogate training & validation."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence
import numpy as np

from backpack_ai.budget import schedule
from backpack_ai.joint_data import match_panel
from backpack_v2.board_ops import assemble_for_sim, is_valid_layout_fast, strip_for_entry
from backpack_v2.corpus_v2 import build_or_load_train_corpus, load_sealed_split, sample_opponents_for_state
from backpack_v2.perturb import generate_counterfactuals
from backpack_v2.semantics import get_catalog
from native_sim.sim import get_simulator

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "output" / "backpack_v2" / "datasets"


def _compact_state(st: dict) -> dict:
    return {
        "name": st.get("name"),
        "run": st.get("run"),
        "group": st.get("group"),
        "character": st.get("character"),
        "round": int(st.get("round") or 1),
        "rating": float(st.get("rating") or 400.0),
        "health_override": st.get("health_override"),
        "base_max_stamina": st.get("base_max_stamina"),
        "snapshot_stamina": st.get("snapshot_stamina"),
        "class_modifiers": st.get("class_modifiers") or {},
        "source_tag": st.get("source_tag", ""),
    }


def evaluate_candidates_crn(
    state: dict,
    candidates: Sequence[dict],
    opponents: Sequence[dict],
    base_seed: int,
    *,
    n_threads: int = 10,
) -> List[dict]:
    """Evaluate K candidate layouts against M paired CRN (opponent, seed) pairs in native_sim."""
    sim = get_simulator()
    cat = get_catalog()
    below_master = (state.get("rating") is not None) and (float(state["rating"]) < 400.0)
    rnd = int(state.get("round") or 1)

    # Pre-pack opponents once
    opp_packed = []
    for o in opponents:
        oa = assemble_for_sim(o, cat)
        opp_packed.append(sim.pack_side(oa))

    # Pre-pack candidates once and build flat batch
    cand_assembled = []
    cand_packed = []
    pairs = []
    for c_idx, cand in enumerate(candidates):
        ca = assemble_for_sim(cand, cat)
        cand_assembled.append(ca)
        cp = sim.pack_side(ca)
        cand_packed.append(cp)
        for m_idx, op_p in enumerate(opp_packed):
            opt = sim.make_options(
                seed=base_seed + m_idx,
                round_id=rnd,
                below_master=below_master,
                label_rng_enabled=True,
                native_activation_order=True,
                reseed_after_player_character=True,
                record_per_item=True,
            )
            pairs.append((cp, op_p, opt))

    results = sim.run_batch(pairs, n_threads=n_threads)
    m = len(opponents)
    out = []
    for c_idx, ca in enumerate(cand_assembled):
        chunk = results[c_idx * m : (c_idx + 1) * m]
        n_placed = sum(1 for e in ca["items"] if not e.get("storage") and "at" in e)
        wins = 0.0
        hp_margin = 0.0
        ctime = 0.0
        oos = 0.0
        acts = np.zeros(n_placed, dtype=np.float64)
        for res in chunk:
            wins += float(res.player_wins)
            denom = max(float(res.player_max_hp), float(res.opponent_max_hp), 1.0)
            hp_margin += float(res.player_hp - res.opponent_hp) / denom
            ctime += float(res.combat_time)
            oos += float(res.out_of_stamina_count) / max(float(res.combat_time), 1.0)
            limit = min(n_placed, int(res.n_placed_items), 64)
            for j in range(limit):
                acts[j] += float(res.item_activations[j])
        inv_m = 1.0 / max(1, m)
        out.append({
            "origin": candidates[c_idx].get("_origin", "cand"),
            "items": [strip_for_entry(e, keep_placement=True) for e in ca["items"]],
            "storage": [strip_for_entry(e, keep_placement=False) for e in (ca.get("storage") or [])],
            "win_rate": wins * inv_m,
            "hp_margin": hp_margin * inv_m,
            "combat_time": ctime * inv_m,
            "oos_rate": oos * inv_m,
            "item_acts": [round(float(x * inv_m), 3) for x in acts],
        })
    return out


def generate_train_dataset(
    *,
    n_states: int = 2000,
    n_cands: int = 10,
    n_fights: int = 16,
    min_round: int = 3,
    seed: int = 202601,
    n_threads: int = 10,
    output_path: Optional[Path] = None,
) -> Path:
    """Generate stratified post-fix counterfactual placement dataset from train + master corpus."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    out_path = output_path or (DATASET_DIR / "train_cf_v3.jsonl")

    cat = get_catalog()
    corpus = build_or_load_train_corpus()
    boards = [b for b in corpus["boards"] if int(b.get("round") or 1) >= min_round]
    opp_by_round: Dict[int, List[dict]] = defaultdict(list)
    for o in corpus["opponents"]:
        opp_by_round[int(o.get("round") or 1)].append(o)

    rng = random.Random(seed)
    # Stratified sample prioritizing Human Masters (~45%), Mechanism-Heavy Late R7+ (~35%), and General (~20%)
    masters_mid_late: List[dict] = []
    mech_hard_late: List[dict] = []
    general_mid_late: List[dict] = []
    early_anchor: List[dict] = []

    for b in boards:
        rnd = int(b.get("round") or 1)
        is_master = b.get("source_tag") == "master" or float(b.get("rating") or 0.0) >= 400.0
        entries = (b.get("items") or []) + (b.get("storage") or [])
        has_mech = any(
            (
                cat.spec_of(e["id"]).is_deck
                or cat.spec_of(e["id"]).is_bag_of_stones
                or cat.spec_of(e["id"]).is_charge_source
                or cat.spec_of(e["id"]).is_charge_relay
                or cat.spec_of(e["id"]).is_engineer_box
                or cat.spec_of(e["id"]).requires_star_target
            )
            for e in entries
        ) or b.get("character") == "Engineer" or len(entries) >= 30

        if is_master and rnd >= 5:
            masters_mid_late.append(b)
        elif rnd >= 7 and has_mech:
            mech_hard_late.append(b)
        elif rnd >= 6:
            general_mid_late.append(b)
        else:
            early_anchor.append(b)

    for lst in (masters_mid_late, mech_hard_late, general_mid_late, early_anchor):
        rng.shuffle(lst)

    selected: List[dict] = []
    pools = [masters_mid_late, mech_hard_late, general_mid_late, early_anchor]
    probs = [0.45, 0.35, 0.14, 0.06]
    while len(selected) < n_states and any(pools):
        active_idx = [i for i, p in enumerate(pools) if p]
        w = [probs[i] for i in active_idx]
        chosen_p = rng.choices(active_idx, weights=w, k=1)[0]
        selected.append(pools[chosen_p].pop())

    done_names = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    done_names.add(json.loads(ln)["state"]["name"])

    t0 = time.perf_counter()
    written = len(done_names)
    with out_path.open("a", encoding="utf-8") as fout:
        for idx, st in enumerate(selected):
            if st["name"] in done_names:
                continue
            cands = generate_counterfactuals(st, n_cands, rng, include_reference=True)
            if len(cands) < 4:
                continue
            opps = sample_opponents_for_state(st, opp_by_round, n_fights, rng)
            evaled = evaluate_candidates_crn(
                st, cands, opps, base_seed=seed + idx * 100, n_threads=n_threads
            )
            rec = {
                "state": _compact_state(st),
                "n_fights": n_fights,
                "candidates": evaled,
            }
            fout.write(json.dumps(rec) + "\n")
            written += 1
            if written % 25 == 0:
                fout.flush()
                dt = time.perf_counter() - t0
                wrs = [c["win_rate"] for c in evaled]
                print(
                    f"[train_cf] {written}/{len(selected)} | elapsed={dt:.1f}s "
                    f"| last {st['character']} R{st['round']} K={len(evaled)} "
                    f"spread={max(wrs)-min(wrs):.3f}",
                    flush=True,
                )
    return out_path


def generate_val_gate2_dataset(
    *,
    n_cands: int = 8,
    n_fights: int = 24,
    seed: int = 777001,
    n_threads: int = 10,
    output_path: Optional[Path] = None,
) -> Path:
    """Generate sealed validation counterfactual benchmark (NEVER trained on) for Gate 2."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    out_path = output_path or (DATASET_DIR / "val_gate2_cf_v3.jsonl")

    split = load_sealed_split("validation")
    refs = split["references"]
    search_pool = split["search"]

    done_names = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    done_names.add(json.loads(ln)["state"]["name"])

    rng = random.Random(seed)
    t0 = time.perf_counter()
    written = len(done_names)
    with out_path.open("a", encoding="utf-8") as fout:
        for idx, st in enumerate(refs):
            if st["name"] in done_names:
                continue
            cands = generate_counterfactuals(st, n_cands, rng, include_reference=True)
            panel, _ = match_panel(st, search_pool, "search")
            plan = schedule(panel, n_fights, seed + idx * 97)
            # Paired opponents with deterministic seeds from schedule
            sim = get_simulator()
            cat = get_catalog()
            below_master = (st.get("rating") is not None) and (float(st["rating"]) < 400.0)
            rnd = int(st.get("round") or 1)

            opp_packed = [sim.pack_side(assemble_for_sim(op, cat)) for op, _ in plan]
            cand_asm = [assemble_for_sim(c, cat) for c in cands]
            cand_packed = [sim.pack_side(ca) for ca in cand_asm]
            pairs = []
            for cp in cand_packed:
                for (op_row, sd), op_p in zip(plan, opp_packed):
                    pairs.append((
                        cp,
                        op_p,
                        sim.make_options(
                            seed=sd,
                            round_id=rnd,
                            below_master=below_master,
                            label_rng_enabled=True,
                            native_activation_order=True,
                            reseed_after_player_character=True,
                            record_per_item=True,
                        ),
                    ))
            results = sim.run_batch(pairs, n_threads=n_threads)
            evaled = []
            for c_idx, ca in enumerate(cand_asm):
                chunk = results[c_idx * n_fights : (c_idx + 1) * n_fights]
                n_placed = sum(1 for e in ca["items"] if not e.get("storage") and "at" in e)
                wins = sum(float(r.player_wins) for r in chunk) / n_fights
                hp_margin = sum(float(r.player_hp - r.opponent_hp) / max(float(r.player_max_hp), float(r.opponent_max_hp), 1.0) for r in chunk) / n_fights
                ctime = sum(float(r.combat_time) for r in chunk) / n_fights
                oos = sum(float(r.out_of_stamina_count) / max(float(r.combat_time), 1.0) for r in chunk) / n_fights
                acts = np.zeros(n_placed, dtype=np.float64)
                for res in chunk:
                    lim = min(n_placed, int(res.n_placed_items), 64)
                    for j in range(lim):
                        acts[j] += float(res.item_activations[j])
                evaled.append({
                    "origin": cands[c_idx].get("_origin", "cand"),
                    "items": [strip_for_entry(e, keep_placement=True) for e in ca["items"]],
                    "storage": [strip_for_entry(e, keep_placement=False) for e in (ca.get("storage") or [])],
                    "win_rate": wins,
                    "hp_margin": hp_margin,
                    "combat_time": ctime,
                    "oos_rate": oos,
                    "item_acts": [round(float(x / n_fights), 3) for x in acts],
                })
            rec = {
                "state": _compact_state(st),
                "n_fights": n_fights,
                "candidates": evaled,
            }
            fout.write(json.dumps(rec) + "\n")
            written += 1
            if written % 16 == 0 or written == len(refs):
                fout.flush()
                print(f"[val_gate2] {written}/{len(refs)} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "val_gate2", "both"], default="both")
    ap.add_argument("--n-states", type=int, default=2000)
    ap.add_argument("--n-cands", type=int, default=10)
    ap.add_argument("--n-fights", type=int, default=16)
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()

    if args.mode in ("val_gate2", "both"):
        generate_val_gate2_dataset(n_cands=min(8, args.n_cands), n_fights=24, n_threads=args.threads)
    if args.mode in ("train", "both"):
        generate_train_dataset(
            n_states=args.n_states,
            n_cands=args.n_cands,
            n_fights=args.n_fights,
            n_threads=args.threads,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
