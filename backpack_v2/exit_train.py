"""Expert Iteration (ExIt) co-training loop: Policy Imitation + LNS Self-Play Counterfactual Harvesting."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from backpack_ai.joint_benchmark import seeded
from backpack_ai.joint_data import file_digest, match_panel, read_manifest, read_member
from backpack_v2.corpus_v2 import JOINT_DATA_DIR, build_or_load_train_corpus
from backpack_v2.late_experiment import confirm, panel
from backpack_v2.late_training import _summary
from native_sim.sim import get_simulator
from backpack_v2.lns import solve_board_lns
from backpack_v2.policy import CandidatePolicyNet, load_policy, train_policy_imitation
from backpack_v2.semantics import get_catalog
from backpack_v2.surrogate import CKPT_DIR, PlacementValueNet, load_surrogate, pick_device, train_surrogate

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "output" / "backpack_v2" / "datasets"


LATE_TRAIN_2000 = ROOT / "output" / "backpack_v2" / "late119b" / "campaign" / "train-2000.jsonl"
LATE_VAL_LABELS = ROOT / "output" / "backpack_v2" / "late119b" / "campaign" / "labels-validation" / "labels.jsonl"


def extract_late_champions(path: Path = LATE_TRAIN_2000, *, min_spread: float = 0.02) -> List[dict]:
    """Extract highest-WR verified late R13-18 champion boards from leak-free train-2000 counterfactuals."""
    if not path.exists():
        return []
    champs: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            row = json.loads(ln)
            st = row["state"]
            cands = row["candidates"]
            wrs = [float(c["win_rate"]) for c in cands]
            if max(wrs) - min(wrs) < min_spread:
                continue
            best_c = max(cands, key=lambda c: (float(c["win_rate"]), float(c.get("hp_margin", 0.0))))
            champs.append({
                **st,
                "items": best_c["items"],
                "storage": best_c.get("storage") or [],
            })
    return champs


def select_policy_imitation_boards(boards: List[dict], *, max_boards: int = 6500, include_late_champs: bool = True) -> List[dict]:
    """Select human-master boards plus late-round high-rating train boards & late 300s champions for policy imitation."""
    masters = [b for b in boards if b.get("source_tag") == "master"]
    late_others = [
        b for b in boards
        if b.get("source_tag") != "master" and int(b.get("round") or 1) >= 8 and float(b.get("rating") or 0) >= 350
    ]
    mid_others = [
        b for b in boards
        if b.get("source_tag") != "master" and int(b.get("round") or 1) < 8
    ]
    late_champs = extract_late_champions() if include_late_champs else []
    chosen = list(masters) + late_champs
    rem = max(0, max_boards - len(chosen))
    chosen.extend(late_others[: int(rem * 0.8)])
    rem2 = max(0, max_boards - len(chosen))
    chosen.extend(mid_others[:rem2])
    return chosen


def sample_exit_states(boards: List[dict], n_states: int, seed: int, *, min_round: int = 1) -> List[dict]:
    """Sample hard/diverse training states stratified toward mechanism builds, Engineer, & late rounds."""
    cat = get_catalog()
    rng = random.Random(seed)
    hard_pool: List[dict] = []
    mid: List[dict] = []
    early: List[dict] = []
    for b in boards:
        rnd = int(b.get("round") or 1)
        if rnd < min_round:
            continue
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
        )
        if b.get("character") == "Engineer" or rnd >= 8 or len(entries) >= 26 or (rnd >= 5 and has_mech):
            hard_pool.append(b)
        elif 4 <= rnd <= 7:
            mid.append(b)
        else:
            early.append(b)
    rng.shuffle(hard_pool)
    rng.shuffle(mid)
    rng.shuffle(early)

    n_late = int(n_states * 0.72)
    n_mid = int(n_states * 0.22)
    n_early = n_states - n_late - n_mid
    chosen = hard_pool[:n_late] + mid[:n_mid] + early[:n_early]
    if len(chosen) < n_states:
        pool = list(boards)
        rng.shuffle(pool)
        seen = {c.get("name") for c in chosen}
        for b in pool:
            if b.get("name") not in seen:
                chosen.append(b)
                seen.add(b.get("name"))
                if len(chosen) >= n_states:
                    break
    rng.shuffle(chosen)
    return chosen[:n_states]


def _select_exit_trace_candidates(trace: List[dict], k: int = 12) -> List[dict]:
    """Select diverse high-eval finalists, tail failures, and mid-spectrum candidates (fixes trace[:12] bug!)."""
    if len(trace) <= k:
        return list(trace)
    ranked = sorted(
        trace,
        key=lambda t: (int(t.get("eval_count", 0)), float(t["win_rate"]), float(t["hp_margin"])),
        reverse=True,
    )
    picked_idxs: List[int] = []
    seen: set[int] = set()

    def _take(idx: int) -> None:
        if 0 <= idx < len(ranked) and idx not in seen and len(picked_idxs) < k:
            seen.add(idx)
            picked_idxs.append(idx)

    # Top 5 confirmed finalists (highest eval_count & win_rate -> LNS-improved winners)
    for i in range(min(5, len(ranked))):
        _take(i)

    # Lowest 3 evaluated candidates (prefer higher eval_count among low win-rate tails)
    low_ord = sorted(
        range(len(ranked)),
        key=lambda i: (float(ranked[i]["win_rate"]), float(ranked[i]["hp_margin"]), -int(ranked[i].get("eval_count", 0))),
    )
    for i in low_ord[:3]:
        _take(i)

    # Fill remaining slots evenly across performance spectrum
    need = k - len(picked_idxs)
    if need > 0:
        avail = [i for i in range(len(ranked)) if i not in seen]
        if len(avail) <= need:
            for i in avail:
                _take(i)
        else:
            for s in range(need):
                pos = min(len(avail) - 1, round(s * (len(avail) - 1) / max(1, need - 1)))
                _take(avail[pos])
    return [ranked[i] for i in picked_idxs]


def run_exit_harvest(
    *,
    round_idx: int,
    n_states: int = 160,
    budget_s: float = 7.0,
    n_opponents: int = 44,
    n_threads: int = 10,
    seed: int = 2026,
    version: str = "v4",
    live_deferred: bool = True,
    min_round: int = 1,
    out_jsonl: Optional[Path] = None,
    out_champs_json: Optional[Path] = None,
) -> tuple[Path, Path]:
    """Run LNS solver on training states to harvest ExIt counterfactual groups + champion boards."""
    corpus = build_or_load_train_corpus()
    manifest = read_manifest(JOINT_DATA_DIR)
    search_bank = read_member(JOINT_DATA_DIR, manifest, "search", "train")
    label_bank = read_member(JOINT_DATA_DIR, manifest, "labels", "train")
    blocked_groups = {row["group"] for row in search_bank + label_bank}
    blocked_runs = {row["run"] for row in search_bank + label_bank}
    boards = [{**row, "split": "train"} for row in corpus["boards"]
              if row["group"] not in blocked_groups and row["run"] not in blocked_runs]
    engine = file_digest(Path(get_simulator().lib._name))

    dev = pick_device()
    s_ckpt = CKPT_DIR / ("surrogate_v4_best.pt" if version == "v4" else "surrogate_v3_best.pt")
    p_ckpt = CKPT_DIR / ("policy_v4.pt" if version == "v4" else "policy_v3.pt")
    surr, s_dev = load_surrogate(s_ckpt, device=dev)
    pol, p_dev = load_policy(p_ckpt, device=torch.device("cpu"))

    states = sample_exit_states(boards, n_states, seed + round_idx * 997, min_round=min_round)

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    cf_path = out_jsonl or (DATASET_DIR / f"exit_cf_{version}_r{round_idx}.jsonl")
    champ_path = out_champs_json or (DATASET_DIR / f"exit_champs_{version}_r{round_idx}.json")

    champs: List[dict] = []
    t0 = time.perf_counter()
    with cf_path.open("w") as fp:
        for idx, st in enumerate(states):
            opps, _ = match_panel(st, search_bank, "search", limit=n_opponents)
            res = solve_board_lns(
                st,
                opps,
                seed=seed + round_idx * 10000 + idx,
                time_budget_s=budget_s,
                surrogate=surr,
                surr_device=s_dev,
                policy_net=pol,
                pol_device=p_dev,
                n_threads=n_threads,
                stage_fights=(8, 18, 44) if budget_s >= 18.0 else (8, 18, 36),
                n_init_seeds=42 if budget_s >= 18.0 else 22,
                keep_init=12,
                lns_pool_size=44 if budget_s >= 18.0 else 40,
                lns_eval_top=6 if budget_s >= 18.0 else 7,
                live_deferred=live_deferred,
                guarded=live_deferred,
                return_trace=True,
            )
            trace = res["trace"]
            if len(trace) >= 3:
                prefix = min(entry["eval_count"] for entry in trace)
                shared = [{**entry, "win_rate": sum(entry["outcomes"][:prefix]) / prefix}
                          for entry in trace]
                picked_trace = _select_exit_trace_candidates(shared, k=11)
                layouts = [res["board"], *(entry["board"] for entry in picked_trace)]
                origins = [res["origin"], *(entry["origin"] for entry in picked_trace)]
                plan = panel(st, label_bank, "labels", 32, seeded(seed, st["name"], "exit-labels", round_idx))
                labels = confirm(layouts, plan, threads=n_threads, live=live_deferred, untrusted=[],
                                 output=cf_path.parent / f"exit-oracle-{version}" / f"{seeded(st['name']):08x}")
                rec = {
                    "state": {
                        "name": st.get("name"), "run": st.get("run"), "group": st.get("group"),
                        "character": st.get("character"), "round": int(st.get("round") or 1),
                        "rating": float(st.get("rating") or 400.0), "health_override": st.get("health_override"),
                        "base_max_stamina": st.get("base_max_stamina"),
                        "snapshot_stamina": st.get("snapshot_stamina"),
                        "class_modifiers": st.get("class_modifiers") or {}, "source_tag": "exit",
                    },
                    "label_engine": engine,
                    "candidates": [
                        {"origin": origin, "items": board["items"], "storage": board.get("storage") or [],
                         **_summary(label)}
                        for origin, board, label in zip(origins, layouts, labels, strict=True)
                    ],
                }
                fp.write(json.dumps(rec) + "\n")
                champ = max(range(len(layouts)), key=lambda i: labels[i]["win_rate"])
                champs.append(layouts[champ])
            else:
                champs.append(res["board"])

            if (idx + 1) % 20 == 0 or (idx + 1) == len(states):
                elapsed = time.perf_counter() - t0
                print(
                    f"[exit-r{round_idx}] {idx+1}/{len(states)} | last_wr={res['win_rate']:.3f} "
                    f"origin={res['origin']} champs={len(champs)} | elapsed={elapsed:.1f}s",
                    flush=True,
                )
    champ_path.write_text(json.dumps(champs))
    return cf_path, champ_path


def _run_refine_policy(*, epochs: int, version: str = "v4") -> Path:
    corpus = build_or_load_train_corpus()
    masters = [b for b in corpus["boards"] if b.get("source_tag") == "master"]
    late_high = [
        b for b in corpus["boards"]
        if b.get("source_tag") != "master" and int(b.get("round") or 1) >= 8 and float(b.get("rating") or 0) >= 400
    ][:1500]
    late_champs = extract_late_champions() if version == "v4" else []
    deep_late_champs: List[dict] = []
    champs: List[dict] = []
    for p in sorted(DATASET_DIR.glob(f"exit_champs_{version}_r*.json")):
        loaded = json.loads(p.read_text())
        if p.name >= f"exit_champs_{version}_r4":
            deep_late_champs.extend(loaded)
        else:
            # Keep only early/mid (<12) from fast 7-8.5s rounds so noisy low-budget late boards don't dilute R13-18 policy!
            champs.extend([b for b in loaded if int(b.get("round") or 1) < 12 or version != "v4"])
    mix = masters + late_high + late_champs * 2 + champs * 2 + deep_late_champs * 5
    print(f"[refine-policy:{version}] {len(masters)} masters + {len(late_high)} late_high + {len(late_champs)} late_2k(x2) + {len(champs)} mid_exit(x2) + {len(deep_late_champs)} deep_late_exit(x5)")
    ckpt = CKPT_DIR / ("policy_v4.pt" if version == "v4" else "policy_v3.pt")
    return train_policy_imitation(
        mix,
        epochs=epochs,
        lr=3e-4,
        max_boards=len(mix),
        init_ckpt=ckpt if ckpt.exists() else None,
        out_ckpt=ckpt,
    )


def _run_refine_surrogate(*, round_idx: int, epochs: int, version: str = "v4", lr: float = 3e-4) -> Path:
    src_files: List[Path] = [DATASET_DIR / "train_cf_v3.jsonl"]
    if version == "v4" and LATE_TRAIN_2000.exists():
        src_files.append(LATE_TRAIN_2000)
    src_files.extend(sorted(DATASET_DIR.glob(f"exit_cf_{version}_r*.jsonl")))
    src_files = [sf for sf in src_files if sf.exists()]
    print(f"[refine-surrogate:{version}] training over {[s.name for s in src_files]}")
    val_path = DATASET_DIR / "val_gate2_cf_v3.jsonl"
    ckpt = CKPT_DIR / ("surrogate_v4_best.pt" if version == "v4" else "surrogate_v3_best.pt")
    return train_surrogate(
        train_path=src_files,
        val_path=val_path,
        val_late_path=LATE_VAL_LABELS if version == "v4" else None,
        epochs=epochs,
        batch_states=8,
        lr=lr,
        init_ckpt=ckpt if ckpt.exists() else None,
        out_ckpt=ckpt,
        use_gem_context=(version == "v4"),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        required=True,
        choices=["imitate", "train-surrogate", "harvest", "refine-policy", "refine-surrogate", "run-v3", "run-v4"],
    )
    ap.add_argument("--version", default="v4", choices=["v3", "v4"])
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--n-states", type=int, default=160)
    ap.add_argument("--budget", type=float, default=7.0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--surr-epochs", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--max-boards", type=int, default=6500)
    ap.add_argument("--min-round", type=int, default=1)
    args = ap.parse_args()

    ver = "v3" if args.mode == "run-v3" else args.version
    if args.mode == "imitate":
        corpus = build_or_load_train_corpus()
        boards = select_policy_imitation_boards(corpus["boards"], max_boards=args.max_boards, include_late_champs=(ver == "v4"))
        out_p = CKPT_DIR / ("policy_v4.pt" if ver == "v4" else "policy_v3.pt")
        print(f"[imitate:{ver}] training {out_p.name} on {len(boards)} boards for {args.epochs} epochs")
        p = train_policy_imitation(boards, epochs=args.epochs, lr=5e-4, max_boards=len(boards), out_ckpt=out_p)
        print(f"[imitate] saved {p}")
    elif args.mode == "train-surrogate":
        s = _run_refine_surrogate(round_idx=0, epochs=args.surr_epochs, version=ver, lr=4e-4)
        print(f"[train-surrogate] saved {s}")
    elif args.mode == "harvest":
        cf_path, champ_path = run_exit_harvest(
            round_idx=args.round,
            n_states=args.n_states,
            budget_s=args.budget,
            n_threads=args.threads,
            version=ver,
            live_deferred=(ver == "v4"),
        )
        print(f"[harvest] wrote {cf_path} and {champ_path}")
    elif args.mode == "refine-policy":
        p = _run_refine_policy(epochs=args.epochs, version=ver)
        print(f"[refine-policy] saved {p}")
    elif args.mode == "refine-surrogate":
        s = _run_refine_surrogate(round_idx=args.round, epochs=args.surr_epochs, version=ver)
        print(f"[refine-surrogate] saved {s}")
    elif args.mode in ("run-v3", "run-v4"):
        for r_idx in range(args.round, args.round + args.rounds):
            print(f"\n========== ExIt {ver} Round {r_idx} ==========", flush=True)
            cf_path, champ_path = run_exit_harvest(
                round_idx=r_idx,
                n_states=args.n_states,
                budget_s=args.budget,
                n_threads=args.threads,
                version=ver,
                live_deferred=(ver == "v4"),
                min_round=args.min_round,
            )
            print(f"[run-{ver}:r{r_idx}] harvested {cf_path.name} & {champ_path.name}", flush=True)
            _run_refine_policy(epochs=min(8, args.epochs), version=ver)
            _run_refine_surrogate(round_idx=r_idx, epochs=args.surr_epochs, version=ver, lr=1.5e-4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
