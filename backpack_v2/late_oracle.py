"""Directed 1.1.9b oracle comparisons for late-game placement mechanisms."""
from __future__ import annotations

import argparse
import ctypes
import errno
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

from backpack_ai.cli import _maps
from backpack_ai.joint_data import decode_history_round, file_digest
from backpack_ai.provenance import atomic_json, digest
from backpack_ai.snapshots import CLASS_NAMES
from backpack_v2.board_ops import assemble_for_sim, is_valid_layout_fast
from backpack_v2.gems import gem_id
from backpack_v2.semantics import get_catalog
from native_sim.sim import get_simulator
from tools.check_backpack_joint_oracle import original_project, pack_round

ROOT = Path(__file__).resolve().parents[1]
GODOT = ROOT / "work/godot36/Godot.app/Contents/MacOS/Godot"


def _board(entries, *, rotation=0):
    bags = [("Leather Bag", row, col) for row in (0, 2, 4) for col in (0, 2, 4, 6)]
    placed = [{"id": name, "at": [row, col], "r": rotation, "gems": list(gems[0]) if gems else []}
              for name, row, col, *gems in bags + entries]
    board = {"items": placed, "storage": [], "character": "Reaper", "round": 16, "rating": 350,
             "health_override": 230, "snapshot_stamina": 5, "base_max_stamina": 5,
             "class_modifiers": {"stamina": 5}}
    if not is_valid_layout_fast(placed, [], get_catalog()):
        raise ValueError("invalid oracle board")
    return board


def directed_cases():
    opponent = _board([("Wooden Sword", 0, 0), ("Garlic", 0, 1), ("Leather Armor", 0, 2)])
    chain = [("Deck of Cards", 4, 0), ("The Lovers", 2, 0), ("Ace of Spades", 0, 0)]
    lightsaber = [("Lightsaber", 0, 0), ("Lightsaber", 0, 1)]
    return [
        ("cards-connected", _board(chain), opponent, 9411),
        ("cards-broken", _board(chain[:-1] + [("Ace of Spades", 0, 1)]), opponent, 9411),
        ("cards-two-decks", _board(chain + [("Deck of Cards", 4, 1), ("The Fool", 2, 1),
                                            ("Darkest Lotus", 0, 1)]), opponent, 9412),
        ("lightsaber-low-regen", _board(lightsaber + [("Healing Herbs", 0, 2)]), opponent, 9420),
        ("lightsaber-repeat", _board(lightsaber + [("Healing Herbs", row, col)
                  for row in (0, 1, 2, 3) for col in (2, 3, 4)]), opponent, 9420),
        ("gems-weapon", _board([("Wooden Sword", 0, 0, ["Chipped Topaz"]),
                                ("Leather Armor", 0, 2, ["Flawed Ruby", None])]), opponent, 9431),
        ("gems-armor-empty-first", _board([("Wooden Sword", 0, 0, ["Flawed Ruby"]),
                    ("Leather Armor", 0, 2, [None, "Chipped Topaz"])]), opponent, 9431),
        ("gems-loose", _board([("Wooden Sword", 0, 0, ["Flawed Ruby"]),
                               ("Leather Armor", 0, 2), ("Chipped Topaz", 0, 1)]), opponent, 9431),
        ("gems-same-tick", _board([("Wooden Sword", 0, 0, ["Flawed Ruby"]),
                    ("Wooden Sword", 0, 1, ["Flawed Ruby"]),
                    ("Leather Armor", 0, 2, ["Perfect Amethyst", "Perfect Amethyst"])]), opponent, 9432),
    ]


def oracle_games(games, output, *, godot=GODOT, batch=False, live=True, probe_bags=False,
                 match_player_rating=True):
    """Run named games using the existing portable oracle loader."""
    index = _maps()
    records = {"runData": [], "roundData": []}
    cases = []
    for number, (name, player, opponent, seed) in enumerate(games, 1):
        ids = (number * 2, number * 2 + 1)
        for run_id, board in zip(ids, (player, opponent)):
            records["runData"].append({"runID": run_id, "class": CLASS_NAMES.index(board["character"]),
                "loadout": 0, "version": 1001009, "time": 0, "custom": "", "rank": board["rating"],
                "subclass": -1, "skill1": -1, "skill2": -1})
            entries = [{**item, "gems": [gem_id(g) for g in item.get("gems", [])]} for item in board["items"]]
            raw = pack_round({**board, "items": entries}, index)
            persistent = {e["id"]: 6 * len(e["pd"]) for e in board["items"] if e.get("pd")}
            decoded = decode_history_round(raw, index, persistent)
            for entry, decoded_item in zip(entries, decoded["items"], strict=True):
                if index["index_to_name"][str(decoded_item["gid"])] != entry["id"]:
                    raise ValueError(f"{name}: round trip changed an instance")
                expected = [g for g in entry.get("gems", [])]
                if expected:
                    actual = [None if g == index["empty_socket_id"] else index["gem_order"][g]
                              for g in decoded_item.get("g", [])]
                    padded = actual + [None] * max(0, len(expected) - len(actual))
                    if expected != padded[:len(expected)] or any(padded[len(expected):]):
                        raise ValueError(f"{name}: round trip changed a socket")

            for rnd in range(1, board["round"] + 1):
                records["roundData"].append({"runID": run_id, "roundID": rnd,
                    "result": 0, "tries": 5, "health": board["health_override"],
                    "stamina": board["snapshot_stamina"], "buildInfo": raw})
        cases.append({"case_id": name, "run_id": ids[0], "opp_run_id": ids[1],
                      "round_id": player["round"], "opp_round_id": opponent["round"], "seed": seed})
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    calls = ([(games[i:i + 24], f"batch-{i:04d}") for i in range(0, len(games), 24)]
             if batch else [([game], game[0]) for game in games])
    with tempfile.TemporaryDirectory(prefix="backpack-late-oracle-") as temp:
        path = Path(temp)
        script = original_project(path, cases, records)
        if match_player_rating:
            # BuildHistory.rating does not set the autoload's league context.
            # Match the same player-derived context used by the native simulator.
            portable = path / "oracle_fight.gd"
            source = portable.read_text()
            hook = "\tG.instanceCharacter(player_run.classI)"
            if source.count(hook) != 1:
                raise ValueError("oracle character boundary changed")
            source = source.replace(hook, hook+
                "\n\tG.setRating(player_run.rating, player_run.classI)"+
                "\n\tG.setSwitchModeRating(player_run.rating)")
            portable.write_text(source)
            script = digest(source)
        if live:
            # The blocking harness suppresses Node.call_deferred. Restore the
            # Deck of Cards frame-end kickoff before the first combat tick.
            portable = path / "oracle_fight.gd"
            source = portable.read_text()
            hook = "\tG.activateItems(playerItems + opponentItems)"
            if source.count(hook) != 1:
                raise ValueError("oracle combat activation boundary changed")
            source = source.replace(hook, hook +
                '\n\tfor item in playerItems + opponentItems:' +
                '\n\t\tif item.descriptor.identifier == "Deck of Cards" and not item.cards.empty():' +
                '\n\t\t\titem.cards[0].startActivation()')
            hook = "\tdrive_delayed(dt)"
            if source.count(hook) != 1:
                raise ValueError("oracle tick boundary changed")
            source = source.replace(hook, hook +
                '\n\tfor cb in get_signal_connection_list("idle_frame"):' +
                '\n\t\tif cb.method == "endBlindingLight" and is_instance_valid(cb.target):' +
                '\n\t\t\tdisconnect("idle_frame", cb.target, cb.method)' +
                '\n\t\t\tcb.target.callv(cb.method, cb.binds)')
            if probe_bags:
                # The replay loader normally restores stamina from the snapshot. Exercise
                # the original inventory recomputation before reading its result.
                source = source.replace("G.activateItems(playerItems + opponentItems)",
                    "G.activateItems(playerItems + opponentItems)\n"
                    "\tG.PLAYER.recalculateMaxStamina()\n"
                    "\tfor probe_item in playerItems:\n"
                    '\t\tif probe_item.descriptor.identifier == "Wooden Sword":\n'
                    '\t\t\tprint("BAG_PROBE ", G.PLAYER.maxStamina, " ", probe_item.getModifiedCooldown())')
            portable.write_text(source)
            script = digest(source)
        executable = godot.resolve()
        replay_id = digest([script, cases, records, batch, str(executable), executable.stat().st_mtime_ns])
        replay = output / "replays" / replay_id
        replay.parent.mkdir(exist_ok=True)
        if not replay.is_dir():
            with tempfile.TemporaryDirectory(prefix=".attempt-", dir=replay.parent) as scratch:
                attempt = Path(scratch) / "run"
                attempt.mkdir()
                for group, label in calls:
                    names = ",".join(game[0] for game in group)
                    with (attempt / f"{label}.log").open("w") as log:
                        subprocess.run([str(executable), "--no-window", "--audio-driver", "Dummy",
                            "--path", str(path), "--script", "oracle_fight.gd"],
                            env={**os.environ, "ORACLE_FIGHTS_ROOT": str(attempt / "fights"),
                                 "ORACLE_ONLY_CASES": names}, stdout=log, stderr=subprocess.STDOUT,
                            timeout=max(180, len(group) * 8), check=True)
                for name, *_ in games:
                    events = json.loads((attempt / "fights" / name / "events.json").read_text())
                    if events["winner"] not in ("player", "opponent"):
                        raise ValueError(f"{name}: incomplete oracle fight")
                try:
                    attempt.rename(replay)
                except OSError as error:
                    if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not replay.is_dir():
                        raise
        for _, label in calls:
            # Keep the replay logs available at the existing caller-facing path.
            log = output / f"{label}.log"
            with tempfile.NamedTemporaryFile(dir=output, delete=False) as staged:
                staged.write((replay / log.name).read_bytes())
            os.replace(staged.name, log)
    results = {}
    for name, *_ in games:
        results[name] = json.loads((replay / "fights" / name / "events.json").read_text())
        if results[name]["winner"] not in ("player", "opponent"):
            raise ValueError(f"{name}: incomplete oracle fight")
    return script, results


def native_events(player, opponent, seed, *, below_master, order=True, raw=False, live=True):
    sim = get_simulator()
    lib = sim.lib
    lib.gd_sim_set_dbg_events.argtypes = [ctypes.c_int32]
    lib.gd_sim_dbg_event_count.restype = ctypes.c_int32
    lib.gd_sim_dbg_event_line.argtypes = [ctypes.c_int32]
    lib.gd_sim_dbg_event_line.restype = ctypes.c_char_p
    lib.gd_sim_set_dbg_events(1)
    try:
        a, b = (assemble_for_sim(board) for board in (player, opponent)) if order else (player, opponent)
        result = sim.run_one(a, b, seed=seed, below_master=below_master, max_time=180,
                             formal_ev_gate=500000, live_deferred=live)
        lines = [lib.gd_sim_dbg_event_line(i).decode() for i in range(lib.gd_sim_dbg_event_count())]
    finally:
        lib.gd_sim_set_dbg_events(0)
    if raw:
        return result, lines
    events = []
    for line in lines:
        m = re.match(r"ts=f:([0-9a-f]+)\|type=(\d+).*?\|origin=o:item:(.*?)#(-?\d+)\|params=", line)
        if m:
            timestamp, event, item, owner = m.groups()
            seconds = struct.unpack(">d", int(timestamp, 16).to_bytes(8, "big"))[0]
            events.append((int(event), item, int(owner), seconds))
    return result, events


def _first_diff(a, b):
    for index, (left, right) in enumerate(zip(a, b)):
        if left[:3] != right[:3] or abs(left[3] - right[3]) > 1 / 60 + 1e-5:
            return {"index": index, "oracle": left, "native": right}
    if len(a) != len(b):
        index = min(len(a), len(b))
        return {"index": index, "oracle": a[index:index + 1], "native": b[index:index + 1]}
    return None


def audit(output, godot=GODOT):
    games = directed_cases()
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "candidates.json", games)
    script, truth = oracle_games(games, output, godot=godot)
    cases = []
    gem_ids = set(_maps()["gem_order"])
    for name, player, opponent, seed in games:
        group = name.split("-")[0]
        all_entries = player["items"] + opponent["items"]
        names = {e["id"] for e in all_entries if (
            (group == "cards" and (get_catalog().spec_of(e["id"]).is_card or e["id"] == "Deck of Cards"))
            or (group == "lightsaber" and e["id"] == "Lightsaber")
            or (group == "gems" and e["id"] in gem_ids))}
        if group == "gems":
            names.update(g for e in all_entries for g in e["gems"] if g)
        info = truth[name]
        actual, native = native_events(player, opponent, seed, below_master=player["rating"] < 400, live=True)
        expected = []
        for event in info["events"]:
            origin = event["origin"]
            if not isinstance(origin, dict):
                continue
            if group == "gems" and origin.get("kind") == "gem":
                expected.append((event["type"], "gem", 7, event["timestamp"]))
            elif origin.get("kind") == "item" and origin["identifier"] in names:
                expected.append((event["type"], origin["identifier"], origin["owner_type"], event["timestamp"]))
        native = [(event, "gem", 7, seconds) if group == "gems" else (event, key, owner, seconds)
                  for event, key, owner, seconds in native if key in names]
        diff = _first_diff(expected, native)
        winner = "player" if actual.player_wins else "opponent"
        # Some effects (e.g. Topaz in armor) emit no item event. Each family must
        # still show its intended mechanic in at least one directed case.
        cases.append({"name": name, "family": group, "passed": diff is None and winner == info["winner"]
                      and not actual.timed_out, "oracle_winner": info["winner"], "native_winner": winner,
                      "oracle_events": len(expected), "native_events": len(native), "first_divergence": diff})
    families = {family: all(row["passed"] for row in cases if row["family"] == family)
                and any(row["oracle_events"] > 0 for row in cases if row["family"] == family)
                for family in ("cards", "lightsaber", "gems")}
    sim = get_simulator()
    report = {"version": "1.1.9b", "script": script, "families": families,
              "library": file_digest(Path(sim.lib._name)), "fixtures_digest": digest(games), "cases": cases,
              "passed": all(families.values())}
    atomic_json(output / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--godot", default=GODOT, type=Path)
    args = parser.parse_args()
    return 0 if audit(args.output, args.godot)["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
