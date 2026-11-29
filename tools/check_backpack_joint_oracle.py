#!/usr/bin/env python3
"""Run fresh joint candidate pairs through the original 1.1.9 scene harness."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backpack_ai.budget import battle_inputs
from backpack_ai.cli import _maps
from backpack_ai.joint_data import decode_history_round, file_digest
from backpack_ai.joint_search import joint_repair, neighborhood
from backpack_ai.lns import Geometry, _index_layout, improve
from backpack_ai.protocol import configure
from backpack_ai.provenance import atomic_json, digest, fingerprints
from backpack_ai.snapshots import CLASS_NAMES
from engine.data import load_characters, load_items
from simulator.gd_core_engine import GDCoreEngine, runtime_data


def pack_round(layout, index):
    by_name = {name: int(gid) for gid, name in index['index_to_name'].items()}
    gems = {name: number for number, name in enumerate(index['gem_order'])}
    item_bits = (index['total_items'] - 1).bit_length()
    gem_bits = (index['total_num_gems_ceil'] - 1).bit_length()
    parts = [f"{layout['health_override']:010b}", f"{int(layout['snapshot_stamina']):010b}"]
    for entry in layout['items']:
        name = entry['id']
        row, col = entry['at']
        parts.extend((format(by_name[name], f'0{item_bits}b'), f'{col:04b}', f'{row:04b}',
                      f"{entry['r'] // 90:02b}"))
        sockets = index['num_sockets'].get(name, 0)
        if sockets:
            contents = entry.get('gems') or []
            parts.append('1' if any(contents) else '0')
            if any(contents):
                parts.extend(format(gems[gem] if gem else index['empty_socket_id'], f'0{gem_bits}b')
                             for gem in [*contents, *([None] * (sockets - len(contents)))])
        if entry.get('pd'):
            parts.extend(f'{ord(char) - 62:06b}' for char in entry['pd'])
    packed = ''.join(parts)
    packed += '0' * ((-len(packed)) % 6)
    return ''.join(chr(62 + int(packed[i:i + 6], 2)) for i in range(0, len(packed), 6))


def fixture(name, character, round_no, names, *, stamina=5):
    return {'name': name, 'character': character, 'round': round_no,
            'health_override': 25 + (round_no - 1) * 12, 'snapshot_stamina': stamina,
            'base_max_stamina': 5, 'class_modifiers': {'stamina': stamina}, 'rating': 350,
            'items': [{'id': item, 'gems': []} for item in names]}


def scenarios(db, runtime):
    geo = Geometry(db, runtime)
    specs = (
        ('charge', 'Engineer', 9, ('Battery', 'Tesla Coil', 'Charge Splitter', 'Wooden Sword'), 'path'),
        ('empty-star', 'Berserker', 7, ('Holy Spear', 'Carrot', 'Banana'), 'empty'),
        ('potions', 'Reaper', 8, ('Health Potion', 'Heroic Potion', 'Wooden Sword'), 'path'),
        ('chess', 'Mage', 10, ('Chess Board', 'White Pawn', 'Black Pawn', 'Wooden Sword'), 'bag'),
        ('cooldown', 'Engineer', 11, ('Plastic Cube', 'Time Pendant', 'Wooden Sword'), 'bag'),
        ('storage-order', 'Ranger', 8, ('Wooden Sword', 'Wooden Sword', 'Wooden Sword', 'Carrot', 'Banana'), 'storage'),
        ('dense-fatigue', 'Adventurer', 17, ('Garlic', 'Garlic', 'Carrot', 'Carrot', 'Banana',
                                           'Banana', 'Healing Herbs', 'Healing Herbs', 'Carrot'), 'random'),
    )
    for offset, (name, character, round_no, items, family) in enumerate(specs):
        bags = ('Leather Bag',) * (7 if name == 'dense-fatigue' else 4) + ('Fanny Pack', 'Stamina Sack')
        state = fixture(name, character, round_no, bags + items, stamina=6)
        options, _ = improve(state, db, runtime, seed=9100 + offset, count=8, seconds=3, max_operations=48)
        initial = max(options, key=lambda board: (len(board['items']), geo.score(board)))
        active, _ = _index_layout(state['items'], initial)
        rng = random.Random(9200 + offset)
        for _ in range(6):
            released, core = neighborhood(state['items'], active, geo, rng, family)
            if name == 'storage-order':
                core = next(i for i, entry in active.items() if entry['id'] == 'Wooden Sword')
                released.add(core)
            layouts, _ = joint_repair(state, state['items'], active, released, geo, rng,
                                     time.monotonic() + 1.2, family=family, core=core)
            if layouts and (name == 'storage-order' or set(items) <= {e['id'] for e in layouts[0]['items']}):
                break
        else:
            raise RuntimeError(f'no candidate for {name}')
        opponent = fixture(name + '-opponent', 'Ranger', round_no, bags + (
            ('Garlic', 'Banana', 'Carrot') if name == 'dense-fatigue' else
            ('Wooden Sword', 'Wooden Sword', 'Banana', 'Carrot')
        ), stamina=6)
        opponents, _ = improve(opponent, db, runtime, seed=9300 + offset, count=4, seconds=2,
                               max_operations=24)
        yield name, layouts[0], opponents[0], 9450 + offset
        if name == 'storage-order':
            yield 'repeat-order-reversed', {**layouts[0], 'items': list(reversed(layouts[0]['items']))}, opponents[0], 9450 + offset


def original_project(work, cases, records):
    original = ROOT / 'oracle'
    for path in original.iterdir():
        if path.name not in ('project.godot', 'oracle_fight.gd'):
            (work / path.name).symlink_to(path, target_is_directory=path.is_dir())
    (work / 'project.godot').write_bytes((original / 'project.godot').read_bytes())
    atomic_json(work / 'portable_history.json', records)
    atomic_json(work / 'portable_cases.json', {'cases': cases})
    source = (original / 'oracle_fight.gd').read_text()
    start = source.index('func load_history_runs()')
    end = source.index('\n\n# ──', start)
    body = source[start:end]
    body = body[body.index('\tvar out = {}'):]
    body = body.replace('\tdb.query("select * from runData;")\n\tfor row in db.query_result:',
                        '\tfor row in source_data["runData"]:')
    body = body.replace('\tdb.query("select * from roundData;")\n\tfor row in db.query_result:',
                        '\tfor row in source_data["roundData"]:')
    body = body.replace('\tdb.close_db()\n', '').replace('out.get(row["runID"], null)', 'out.get(int(row["runID"]), null)')
    loader = ('func load_history_runs() -> Dictionary:\n\tvar f = File.new()\n'
              '\tf.open("res://portable_history.json", File.READ)\n'
              '\tvar source_data = parse_json(f.get_as_text())\n\tf.close()\n')
    source = (source[:start] + loader + body + source[end:]).replace('res://fights.json', 'res://portable_cases.json')
    target = '\tG.prepareItems(playerItems + opponentItems)'
    recorder = (
        '\tif not warmup:\n'
        '\t\tvar pv = G.PLAYER.INVENTORY.getItems()\n'
        '\t\tvar ov = G.OPPONENT.INVENTORY.getItems()\n'
        '\t\tvar indices = {"player": [], "opponent": [], "below_master": G.isBelowLeague(G.Leagues.Master)}\n'
        '\t\tfor item in playerItems: indices["player"].append(pv.find(item))\n'
        '\t\tfor item in opponentItems: indices["opponent"].append(ov.find(item))\n'
        '\t\tvar af = File.new()\n'
        '\t\taf.open(dir.plus_file("activation_order.json"), File.WRITE)\n'
        '\t\taf.store_string(JSON.print(indices))\n'
        '\t\taf.close()\n'
    )
    if source.count(target) != 1:
        raise ValueError('oracle activation boundary changed')
    source = source.replace(target, recorder + target)
    (work / 'oracle_fight.gd').write_text(source)
    return digest(source)


def production(layout, opponent, seed, db, chars, *, native_order=False, **options):
    a, b, prepared = battle_inputs(layout, opponent, db, native_order=native_order)
    with contextlib.redirect_stdout(io.StringIO()):
        engine = GDCoreEngine(a, b, db, chars, seed=seed, max_time=180, **{**prepared, **options})
        configure(engine)
        engine.run()
    rows = [(event.actor, event.origin.key, event.t) for event in engine.log.events
            if event.type == 'item_activate' and event.origin is not None
            and not event.origin.gem_host and event.actor in ('player', 'opponent')]
    return engine.summary()['winner'], rows, engine.combat_time, engine.fight_ended and not engine.timed_out


def compare_activations(original, actual):
    first = next((index for index, (left, right) in enumerate(zip(original, actual))
                  if left[:2] != right[:2] or abs(left[2] - right[2]) > 1 / 60 + 1e-5), None)
    if first is None and len(original) == len(actual):
        return None
    index = min(len(original), len(actual)) if first is None else first
    return {'index': index, 'oracle': original[index:index + 3], 'production': actual[index:index + 3]}


def recorded_replay(layouts, folder, db, chars, expected):
    order = json.loads((folder / 'activation_order.json').read_text())
    assembled = json.loads((folder / 'lineups.json').read_text())
    rng_state = int(next(row.split('=', 1)[1] for row in (folder / 'rng_state.txt').read_text().splitlines()
                         if row.startswith('state=')))
    boards = []
    for layout, side in zip(layouts[:2], ('player', 'opponent')):
        board = {**layout, 'items': []}
        for item in assembled[side]['items']:
            at = [int(item['top_left']['y']), int(item['top_left']['x'])]
            board['items'].append({'id': item['identifier'], 'at': at,
                                   'r': int(item['face_direction']) * 90,
                                   'gems': item['gems'], 'effects': item['effects'], 'crafted': item['crafted']})
        boards.append(board)
    winner, actual, seconds, complete = production(
        *boards, layouts[2], db, chars, reseed_after_player_character=True, rng_state=rng_state,
        p_activation_order=order['player'], o_activation_order=order['opponent'],
        below_master=order['below_master'], label_rng_enabled=True,
        p_gem_lens=[len(item['gems']) for item in boards[0]['items']],
        o_gem_lens=[len(item['gems']) for item in boards[1]['items']],
    )
    return {'winner': winner, 'time': seconds, 'complete': complete,
            'first_divergence': compare_activations(expected, actual)}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--godot', type=Path, default=ROOT / 'work/godot36/Godot.app/Contents/MacOS/Godot')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    db, chars, runtime, index = load_items(), load_characters(), runtime_data(), _maps()
    records = {'runData': [], 'roundData': []}
    cases, layouts = [], {}
    for number, (name, player, opponent, seed) in enumerate(scenarios(db, runtime), 1):
        ids = [number * 2, number * 2 + 1]
        for run_id, board in zip(ids, (player, opponent)):
            records['runData'].append({'runID': run_id, 'class': CLASS_NAMES.index(board['character']),
                'loadout': 0, 'version': 1001009, 'time': 0, 'custom': '', 'rank': board['rating'],
                'subclass': -1, 'skill1': -1, 'skill2': -1})
            raw = pack_round(board, index)
            decoded = decode_history_round(raw, index, {})
            if len(decoded['items']) != len(board['items']):
                raise ValueError('round trip lost an instance')
            for number_in_run in range(1, board['round'] + 1):
                records['roundData'].append({'runID': run_id, 'roundID': number_in_run,
                    'result': 0, 'tries': 5, 'health': board['health_override'],
                    'stamina': board['snapshot_stamina'], 'buildInfo': raw})
        cases.append({'case_id': name, 'run_id': ids[0], 'opp_run_id': ids[1],
                      'round_id': player['round'], 'opp_round_id': opponent['round'], 'seed': seed})
        layouts[name] = [player, opponent, seed]
    atomic_json(out / 'candidates.json', layouts)
    results = []
    with tempfile.TemporaryDirectory(prefix='backpack-joint-oracle-') as temp:
        work = Path(temp)
        source = original_project(work, cases, records)
        for case in cases:
            name = case['case_id']
            with (out / f'{name}.log').open('w') as log:
                proc = subprocess.run([str(args.godot.resolve()), '--no-window', '--audio-driver', 'Dummy',
                    '--path', str(work), '--script', 'oracle_fight.gd'],
                    env={**os.environ, 'ORACLE_FIGHTS_ROOT': str(out / 'fights'), 'ORACLE_ONLY_CASES': name},
                    stdout=log, stderr=subprocess.STDOUT, timeout=180)
            events = out / 'fights' / name / 'events.json'
            if not events.exists():
                results.append({'name': name, 'passed': False, 'returncode': proc.returncode,
                                'error': 'original events missing'})
                continue
            original = json.loads(events.read_text())
            a = [(('player' if row['origin']['owner_type'] == 1 else 'opponent'),
                  row['origin']['identifier'], row['timestamp']) for row in original['events']
                 if row['type'] == 0 and isinstance(row['origin'], dict) and row['origin'].get('kind') == 'item']
            winner, b, seconds, complete = production(*layouts[name], db, chars, native_order=True)
            divergence = compare_activations(a, b)
            aligned = recorded_replay(layouts[name], events.parent, db, chars, a)
            results.append({'name': name, 'passed': proc.returncode == 0 and complete and divergence is None
                            and winner == original['winner'], 'oracle_winner': original['winner'],
                            'production_winner': winner, 'oracle_time': original['combat_time'],
                            'production_time': seconds, 'oracle_activations': len(a),
                            'production_activations': len(b), 'first_divergence': divergence,
                            'oracle_state_and_order_replay': aligned})
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    report = {'passed': len(results) == len(cases) and all(row['passed'] for row in results),
              'script': source, 'cases': results, 'fingerprints': fingerprints(),
              'native_order': file_digest(ROOT / 'simulator/godot_order.py')}
    atomic_json(out / 'report.json', report)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
