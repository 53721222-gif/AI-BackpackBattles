"""Sealed paired confirmation evaluator for backpack_v2 (matching joint_benchmark protocol)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence

from engine.data import load_items

from backpack_ai.board import validate_layout
from backpack_ai.joint_benchmark import boot_delta, seeded
from backpack_ai.joint_data import match_panel
from backpack_ai.lns import CHARGE_PATHS
from backpack_ai.budget import schedule
from backpack_ai.semantics import check_snapshot
from backpack_v2.board_ops import assemble_for_sim
from backpack_v2.corpus_v2 import load_sealed_split
from backpack_v2.semantics import get_catalog
from backpack_v2.solver import SolverContext, load_solver_context, solve_state
from native_sim.sim import get_simulator

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "output" / "backpack_v2" / "eval"
DEV_BASELINE_DIR = ROOT / "output" / "backpack_ai" / "joint-v1" / "experiment" / "development-curve" / "states"


def confirm_board_native(
    board: dict,
    plan: Sequence[tuple[dict, int]],
    *,
    n_threads: int = 10,
) -> dict:
    """Evaluate a placed board on the exact 128-fight paired confirmation schedule in native_sim."""
    sim = get_simulator()
    cat = get_catalog()
    rnd = int(board.get("round") or 1)
    below_master = (board.get("rating") is not None) and (float(board["rating"]) < 400.0)

    b_packed = sim.pack_side(assemble_for_sim(board, cat))
    opp_cache: Dict[int, object] = {}
    pairs = []
    for opp, f_seed in plan:
        oid = id(opp)
        if oid not in opp_cache:
            opp_cache[oid] = sim.pack_side(assemble_for_sim(opp, cat))
        opt = sim.make_options(
            seed=int(f_seed),
            round_id=rnd,
            below_master=below_master,
            label_rng_enabled=True,
            native_activation_order=True,
            reseed_after_player_character=True,
            record_per_item=False,
        )
        pairs.append((b_packed, opp_cache[oid], opt))

    results = sim.run_batch(pairs, n_threads=n_threads)
    outcomes = [int(r.player_wins) for r in results]
    margins = [
        float(r.player_hp) / max(float(r.player_max_hp), 1.0)
        - float(r.opponent_hp) / max(float(r.opponent_max_hp), 1.0)
        for r in results
    ]
    return {
        "fights": len(outcomes),
        "wins": sum(outcomes),
        "win_rate": sum(outcomes) / max(1, len(outcomes)),
        "mean_margin": sum(margins) / max(1, len(margins)),
        "outcomes": outcomes,
    }


def _compute_slice_flags(state: dict, item_db: dict) -> Dict[str, bool]:
    cat = get_catalog()
    entries = state.get("items") or []
    return {
        "late": int(state.get("round") or 1) >= 11,
        "engineer": state.get("character") == "Engineer",
        "charge": any(it.get("id") in CHARGE_PATHS for it in entries),
        "chess": any(
            "chesspiece" in item_db.get(it.get("id"), {}).get("types", [])
            or "ChessPiece" in item_db.get(it.get("id"), {}).get("behavior", {}).get("extends_chain", [])
            for it in entries
        ),
        "dense": len(entries) >= 32,
        "card_chain": any(cat.spec_of(it.get("id", "")).is_deck for it in entries)
        and any(cat.spec_of(it.get("id", "")).is_card for it in entries),
        "stones": any(cat.spec_of(it.get("id", "")).is_bag_of_stones for it in entries),
    }


def run_eval(
    *,
    role: str = "development",
    tag: str = "v2",
    budget_s: float = 28.0,
    fights: int = 128,
    limit: Optional[int] = None,
    threads: int = 10,
    surrogate_ckpt: Optional[Path] = None,
    policy_ckpt: Optional[Path] = None,
) -> dict:
    item_db = load_items()
    _ = get_catalog()
    split = load_sealed_split(role)
    inventories = split["inventories"][:limit]
    references = {r["name"]: r for r in split["references"]}

    ctx = load_solver_context(
        surrogate_ckpt=surrogate_ckpt,
        policy_ckpt=policy_ckpt,
        n_threads=threads,
        allow_missing=True,
    )

    out_dir = EVAL_DIR / f"{role}_{tag}"
    states_dir = out_dir / "states"
    states_dir.mkdir(parents=True, exist_ok=True)

    baseline_by_name: Dict[str, dict] = {}
    if role == "development" and DEV_BASELINE_DIR.exists():
        for sp in DEV_BASELINE_DIR.glob("*/state.json"):
            try:
                d = json.loads(sp.read_text())
                if "name" in d:
                    baseline_by_name[d["name"]] = d.get("methods", {})
            except Exception:
                pass

    rows: List[dict] = []
    t0 = time.perf_counter()
    for idx, st in enumerate(inventories):
        safe_id = f"{idx:03d}_{seeded(st['name']):08x}"
        st_path = states_dir / f"{safe_id}.json"
        if st_path.exists():
            row = json.loads(st_path.read_text())
            rows.append(row)
            continue

        human = references[st["name"]]
        search_pool, _ = match_panel(st, split["search"], "search")
        confirm_pool, _ = match_panel(st, split["confirmation"], "confirmation")
        s_seed = seeded(1423, st["name"], "search")
        plan = schedule(confirm_pool, fights, seeded(1423, st["name"], "confirmation"))

        solve_res = solve_state(st, search_pool, seed=s_seed, budget_s=budget_s, ctx=ctx)
        v2_board = solve_res["board"]
        v = validate_layout(v2_board["items"], item_db)
        if not v.valid:
            raise RuntimeError(f"Invalid solver layout on {st['name']}: {v.errors}")
        check_snapshot(v2_board, st, item_db)

        v2_conf = confirm_board_native(v2_board, plan, n_threads=threads)
        hum_conf = confirm_board_native(human, plan, n_threads=threads)

        # Optionally load precomputed baselines from development-curve
        baselines = {}
        if role == "development" and fights == 128 and st["name"] in baseline_by_name:
            bdata = baseline_by_name[st["name"]]
            for k in ("human", "round6/30", "round6-restarts/300", "joint-deep/30", "joint-deep/300"):
                if k in bdata and bdata[k].get("confirmation"):
                    baselines[k] = float(bdata[k]["confirmation"]["win_rate"])

        row = {
            "name": st["name"],
            "group": st["group"],
            "player": st.get("player"),
            "character": st["character"],
            "round": int(st["round"]),
            "slices": _compute_slice_flags(st, item_db),
            "human_wr": float(hum_conf["win_rate"]),
            "human_margin": float(hum_conf["mean_margin"]),
            "v2_wr": float(v2_conf["win_rate"]),
            "v2_margin": float(v2_conf["mean_margin"]),
            "v2_elapsed_s": float(solve_res["elapsed_s"]),
            "v2_origin": solve_res["origin"],
            "v2_unique": solve_res["unique_seen"],
            "v2_sims": solve_res["total_sims"],
            "baselines": baselines,
        }
        st_path.write_text(json.dumps(row, indent=2))
        rows.append(row)

        if (idx + 1) % 8 == 0 or (idx + 1) == len(inventories):
            cur_delta = sum(r["v2_wr"] - r["human_wr"] for r in rows) / len(rows)
            print(
                f"[{role}:{tag}] {idx+1}/{len(inventories)} | cum_v2_vs_human={cur_delta*100:+.2f}pp | "
                f"last={st['name']} v2={row['v2_wr']:.3f} hum={row['human_wr']:.3f} "
                f"({row['v2_elapsed_s']:.1f}s) | wall={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    summary = {
        "role": role,
        "tag": tag,
        "n_states": len(rows),
        "budget_s": budget_s,
        "fights": fights,
        "mean_human_wr": sum(r["human_wr"] for r in rows) / max(1, len(rows)),
        "mean_v2_wr": sum(r["v2_wr"] for r in rows) / max(1, len(rows)),
        "mean_elapsed_s": sum(r["v2_elapsed_s"] for r in rows) / max(1, len(rows)),
        "p95_elapsed_s": sorted(r["v2_elapsed_s"] for r in rows)[min(len(rows) - 1, int(0.95 * len(rows)))] if rows else 0.0,
        "v2_vs_human": boot_delta(
            [{"group": r["group"], "player": r["player"], "delta": r["v2_wr"] - r["human_wr"]} for r in rows]
        ),
        "slices_v2_vs_human": {},
        "vs_baselines": {},
    }

    for sl in ("late", "engineer", "charge", "chess", "dense", "card_chain", "stones"):
        sl_rows = [
            {"group": r["group"], "player": r["player"], "delta": r["v2_wr"] - r["human_wr"]}
            for r in rows
            if r["slices"].get(sl)
        ]
        if sl_rows:
            summary["slices_v2_vs_human"][sl] = boot_delta(sl_rows)

    for bk in ("round6/30", "round6-restarts/300", "joint-deep/30", "joint-deep/300"):
        b_rows = [
            {"group": r["group"], "player": r["player"], "delta": r["v2_wr"] - r["baselines"][bk]}
            for r in rows
            if bk in r.get("baselines", {})
        ]
        if len(b_rows) == len(rows) and rows:
            summary["vs_baselines"][f"v2_vs_{bk}"] = boot_delta(b_rows)

    if any("human" in r.get("baselines", {}) for r in rows):
        h_diffs = [
            abs(r["human_wr"] - r["baselines"]["human"])
            for r in rows
            if "human" in r.get("baselines", {})
        ]
        summary["human_parity_max_diff"] = max(h_diffs) if h_diffs else None

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SUMMARY ===", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="development", choices=["development", "validation", "test"])
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--budget", type=float, default=28.0)
    ap.add_argument("--fights", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--surrogate", type=Path, default=None)
    ap.add_argument("--policy", type=Path, default=None)
    args = ap.parse_args()

    run_eval(
        role=args.role,
        tag=args.tag,
        budget_s=args.budget,
        fights=args.fights,
        limit=args.limit,
        threads=args.threads,
        surrogate_ckpt=args.surrogate,
        policy_ckpt=args.policy,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
