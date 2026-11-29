"""Compare every reachable life-rule transition with extracted original GDScript.

This is a pure-rule oracle, not a full original shop/scene parity claim.
Only UI/sound calls are replaced with no-ops. All artifacts stay under stage3_1.
"""
from dataclasses import asdict
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backpack_v2.run_rules import RunProgress, settle_battle
from backpack_v2.shop_catalog import constant


def function(source, name):
    found = re.search(r'^func ' + re.escape(name) + r'\([^\n]*\n', source, re.M)
    if not found:
        raise ValueError('Missing original function: ' + name)
    end = re.search(r'^(?:func |var |const |onready |enum |signal )', source[found.end():], re.M)
    return source[found.start():found.end() + end.start() if end else len(source)].rstrip() + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--godot', default='work/godot36/Godot.app/Contents/MacOS/Godot')
    args = parser.parse_args()
    out = ROOT / 'output/backpack_v2/stage3_1/life_oracle'
    out.mkdir(parents=True, exist_ok=True)
    game = (ROOT / 'oracle/Core/Game.gd').read_text()
    combat = (ROOT / 'oracle/Core/Combat.gd').read_text()
    functions = ('giveTry', 'isSurvivalMode', 'canStartSurvivalMode', 'startSurvivalMode',
                 'runOver', 'getTries', 'getGoldGain', 'getHealthGain')
    extracted = '\n'.join(function(game, f) for f in functions)
    extracted += '\n' + function(combat, 'popInTrophy').replace('Game.', '')
    extracted += '\n' + function(combat, 'loseHeart').replace('Game.', '')
    consts = ('MAX_WINS', 'MAX_ROUNDS', 'MAX_TRIES', 'SUBCLASS_ROUND', 'SKILL_ROUND1',
              'SKILL_ROUND2', 'SKILLS_ENABLED', 'goldGain')
    declarations = '\n'.join('const ' + k + ' = ' + json.dumps(constant(game, k)) for k in consts)
    # Extract the original scalar updates; keep all presentation outside them.
    end_combat = function(game, 'endCombat')
    increment = re.search(r'^\s*(wins \+= 1)\s*$', end_combat, re.M).group(1)
    loss = re.search(r'^\s*(losses \+= 1)\s*$', end_combat, re.M).group(1)
    lose_heart = re.search(r'^\s*(tries = max\(0, tries - 1\))\s*$', end_combat, re.M).group(1)
    advance = re.search(r'^\s*(curRound \+= 1)\s*$', function(game, 'combatEndDeferred'), re.M).group(1)
    script = '''extends SceneTree
enum Mode {History, Lobbies, Arena}
const MAX_ROUNDS_LOBBIES = 18
var curMode = Mode.Arena
var curRound = 1
var wins = 0
var losses = 0
var tries = 5
var survivalMode = false
var justStartedSurvivalMode = false
class Dummy:
    func play(_arg): pass
    func popIn(): pass
    func loseHeart(): pass
var subclassRoundHealAnimation = Dummy.new()
var trophies = []
var hearts = []
func isArenaMode(): return true
func refillHeart(): pass
func loseAndRefillHeart(): pass
'''.replace('    ', '\t') + declarations + '\n' + extracted
    script += '''
func _init():
    for _i in range(19): trophies.append(Dummy.new())
    for _i in range(6): hearts.append(Dummy.new())
    var f = File.new()
    f.open("res://cases.json", File.READ)
    var cases = parse_json(f.get_as_text())
    f.close()
    var failures = []
    for c in cases:
        curRound = int(c.before.round)
        wins = int(c.before.wins)
        losses = int(c.before.losses)
        tries = int(c.before.hearts)
        survivalMode = c.before.survival
        justStartedSurvivalMode = false
        var fought_round = curRound
        if c.won:
            WIN_UPDATE
        else:
            LOSS_UPDATE
            HEART_UPDATE
        ROUND_UPDATE
        var ended = runOver()
        if not ended:
            if c.won: popInTrophy()
            else: loseHeart()
            if canStartSurvivalMode(): startSurvivalMode()
        # Python keeps the last actual round as the terminal observation.
        var observed_round = fought_round if ended else curRound
        if (wins != int(c.after.wins) or losses != int(c.after.losses) or
            tries != int(c.after.hearts) or observed_round != int(c.after.round) or
            ended != c.after.terminated or survivalMode != c.after.survival):
            failures.append(c)
    var income = []
    var health = []
    for r in range(1, 19):
        income.append(getGoldGain(r))
        health.append(getHealthGain(r))
    f.open("res://result.json", File.WRITE)
    f.store_string(to_json({"transitions": cases.size(), "failures": failures,
        "income": income, "health_gain": health}))
    f.close()
    quit(0 if failures.empty() else 1)
'''.replace('WIN_UPDATE', increment).replace('LOSS_UPDATE', loss).replace('HEART_UPDATE', lose_heart).replace('ROUND_UPDATE', advance).replace('    ', '\t')
    (out / 'project.godot').write_text('config_version=4\n[application]\nconfig/name="Run rule oracle"\n')
    (out / 'rules.gd').write_text(script)
    seen, pending, cases = set(), {RunProgress()}, []
    while pending:
        state = pending.pop()
        if state in seen:
            continue
        seen.add(state)
        for won in (False, True):
            after, reward, events = settle_battle(state, won)
            cases.append(dict(before=asdict(state), won=won, after=asdict(after), reward=reward, events=events))
            if not after.terminated:
                pending.add(after)
    cases.sort(key=lambda c: (c['before']['round'], c['before']['wins'], c['before']['hearts'], c['won']))
    (out / 'cases.json').write_text(json.dumps(cases, indent=2))
    result = subprocess.run([str((ROOT / args.godot).resolve()), '--no-window', '--audio-driver', 'Dummy',
                             '--path', str(out), '--script', 'rules.gd'],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
    (out / 'godot.log').write_text(result.stdout)
    if result.returncode or not (out / 'result.json').exists():
        raise RuntimeError(result.stdout)
    report = json.loads((out / 'result.json').read_text())
    from backpack_v2.shop_catalog import shop_catalog
    cat = shop_catalog()
    expected_income = [cat.income[r-1] + (10 if r == 8 else 0) +
                       (5 if cat.skills_enabled and r in cat.skill_rounds else 0) for r in range(1, 19)]
    assert report['income'] == expected_income
    assert report['health_gain'] == [30 if r >= 15 else 20 if r >= 10 else 15 if r >= 5 else 10 for r in range(1, 19)]
    report.update(active_states=len(seen), income_rounds_verified=18, health_rounds_verified=18,
                  scope='extracted original pure rules, not full scene/shop parity',
                  source_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                                 for p in ('oracle/Core/Game.gd', 'oracle/Core/Combat.gd')})
    (out / 'summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
