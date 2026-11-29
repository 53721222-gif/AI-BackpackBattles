#!/usr/bin/env python3
"""Isolated Godot 3.6 / production-Python fixed-seed scorer comparison.

Does not replace the repository's missing historical 56-fight baseline.
"""
from __future__ import annotations
import argparse
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backpack_ai.board import to_engine_lineup
from tools import gen_lineup_fixture as fixture
from tools.check_gd_core_engine import _make_bench_probe, outcome, parse_rows
from simulator.gd_core_engine import GDCoreEngine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--godot', required=True)
    ap.add_argument('--output', default='output/backpack_ai/scorer-gate.json')
    ap.add_argument('--expanded', action='store_true', help='seven classes, potions, cards, stamina, rings')
    args = ap.parse_args()
    project = ROOT / 'work/backpack-scorer-gate'
    project.mkdir(parents=True, exist_ok=True)
    lineup_dir = project / 'lineups'
    lineup_dir.mkdir(exist_ok=True)
    # Weapon gems, colored stars, empty-cell spear, bag effects and direction.
    definitions = [
        [('Leather Bag', 1, 1, 0), ('Wooden Sword', 1, 1, 0), ('Carrot', 1, 2, 0)],
        [('Leather Bag', 1, 1, 0), ('Spear', 1, 1, 0), ('Garlic', 2, 3, 0)],
        [('Leather Bag', 1, 1, 0), ('Pan', 1, 1, 0), ('Carrot', 2, 2, 0)],
        [('Fanny Pack', 1, 1, 0), ('Leather Bag', 2, 1, 0), ('Wooden Sword', 1, 1, 90)],
        [('Leather Bag', 1, 1, 0), ('Wooden Sword', 1, 1, 0), ('Carrot', 1, 2, 0)],
        [('Leather Bag', 1, 1, 0), ('Spear', 1, 1, 90), ('Garlic', 3, 1, 0)],
        [('Leather Bag', 1, 1, 0), ('Pan', 1, 1, 180), ('Carrot', 2, 2, 0)],
        [('Stamina Sack', 1, 1, 0), ('Leather Bag', 2, 1, 0), ('Wooden Sword', 1, 1, 90)]
    ]
    lineups = {}
    for i, defs in enumerate(definitions):
        entries = [{'id': n, 'at': [r, c], 'r': rot} for n, r, c, rot in defs]
        if i == 4:
            entries[1]['gems'] = ['Chipped Ruby']
        name = f'pilot_{i}'
        lu = to_engine_lineup({'items': entries}, character='Ranger' if i % 2 else 'Reaper', round_no=5)
        lineups[name] = lu
        (lineup_dir / f'{name}.json').write_text(json.dumps(lu))
    if args.expanded:
        from engine.data import load_items
        from simulator.gd_core_engine import runtime_data
        from backpack_ai.lns import improve
        from backpack_ai.board import validate_layout
        db=load_items();runtime=runtime_data()
        sets=[
            ('Ranger',['Pan','Carrot','Garlic','Fanny Pack']),
            ('Reaper',['Deck of Cards','Ace of Spades','Health Potion','Heroic Potion']),
            ('Berserker',['Wooden Sword','Wooden Sword','Wooden Sword','Stamina Sack']),
            ('Pyromancer',['Spear','Carrot','Health Potion']),
            ('Mage',['Book of Basics','Carrot','Wooden Sword']),
            ('Adventurer',['Magic Ring','Wooden Sword','Fanny Pack']),
            ('Engineer',['Electric Torch','Carrot','Wooden Sword']),
            ('Berserker',['Eggscalibur','Carrot','Garlic','Leather Bag'])]
        for i,(character,names_) in enumerate(sets):
            unknown=set(names_)-set(db)
            if unknown:raise ValueError('unknown directed fixture items: '+str(unknown))
            entries=[{'id':'Leather Bag'},{'id':'Leather Bag'}]+[{'id':n} for n in names_]
            for e in entries:
                if e['id']=='Magic Ring':
                    effects=int(db[e['id']].get('named_params',{}).get('effects',0))
                    e['effects']=[{'stackType':101+j%10,'triggerType':j%4} for j in range(effects)]
            state={'character':character,'round':7,'items':entries}
            layouts,_=improve(state,db,runtime,seconds=3,max_operations=12,count=1,seed=710+i)
            if layouts[0]['storage']:raise ValueError('directed fixture dropped an item')
            if not validate_layout(layouts[0]['items'],db).valid:raise ValueError('illegal directed fixture')
            name=f'focused_{i}';lu=to_engine_lineup(layouts[0],character=character,round_no=7)
            lineups[name]=lu;(lineup_dir/f'{name}.json').write_text(json.dumps(lu))
    # Old fixture directories must not silently enlarge a later default gate.
    for old in lineup_dir.glob('*.json'):
        if old.stem not in lineups:old.unlink()
    fixture.LINEUP_DIR = str(lineup_dir)
    items, compiled = fixture.build()
    # Preserve instance data the historical fixture compiler predates.
    for name,lu in lineups.items():
        originals=(lu.get('backpack') or {}).get('items',[])
        for e,raw in zip(compiled[name]['items'],originals):
            for field in ('effects','crafted'):
                if field in raw:e[field]=raw[field]
    (project / 'LineupFixture.gd').write_text(fixture.HEADER % (len(items), len(compiled)) + fixture.render_body(items, compiled))
    for d in ('gd_core', 'gd_core_items'):
        target = project / d
        if target.is_symlink():
            target.unlink()
        if not target.exists():
            target.symlink_to(ROOT / d, target_is_directory=True)
    shutil.copyfile(ROOT / 'gd_core_test/project.godot', project / 'project.godot')
    source = (ROOT / 'gd_core_test/LineupBattle.gd').read_text()
    a = source.index('func _init() -> void:')
    b = source.index('\n\n# ──', a)
    source = source[:a] + '''func _init() -> void:
	var names = LineupFixture.LINEUPS.keys()
	names.sort()
	for a in names:
		for b in names:
			if a == b:
				continue
			var w = new_battle(BASE_SEED + PAIR_STRIDE * names.find(a) + names.find(b), a, b)
			run_battle(w["ctx"], w["combat"])
			print(a + " vs " + b + "：" + outcome(w))
	quit(0)
''' + source[b:]
    # The historical harness predates animation/scene-depth RNG metadata.
    # Consume the full production descriptor rather than its obsolete subset.
    from simulator.gd_core_engine import runtime_data
    runtime = runtime_data()
    (project / 'runtime.json').write_text(json.dumps(runtime))
    start = source.index('func descriptor_of(')
    end = source.index('\n\n# 装配', start)
    source = source[:start] + """var production_data = parse_json(FileReader())

func FileReader():
	var file = File.new()
	file.open("res://runtime.json", File.READ)
	return file.get_as_text()

func descriptor_of(ctx, key: String) -> CoreItemData:
	if _descr_cache.has(key):
		return ctx.item_book.register(_descr_cache[key])
	var d = production_data["items"][key]["descr"].duplicate(true)
	for field in ["rarity", "classes", "tags", "gainedStacks", "removedStacks", "usedStacks", "sceneDepth"]:
		if d.has(field):
			d[field] = int(d[field])
	for i in range(d["types"].size()):
		d["types"][i] = int(d["types"][i])
	var made = CoreItemData.new().fromDict(d)
	_descr_cache[key] = made
	return ctx.item_book.register(made)
""" + source[end:]
    source=source.replace('var ctx = CoreContext.new(seed_value, probe)',
        'seed(seed_value)\n\tvar ctx = CoreContext.new(seed_value, probe)\n\tctx.deferred_flush_enabled = false')
    source=source.replace('var p = new_character(ctx, CoreCharacter.ID.PLAYER, pla)',
        'ctx.cur_round = int(pla["round"])\n\tvar p = new_character(ctx, CoreCharacter.ID.PLAYER, pla)')
    source=source.replace('var p_items = build_side(ctx, p, pla, CoreConst.Owner.PlayerInventory, with_gems)',
        '''for lu in [pla, opp]:
		for e in lu["items"]:
			descriptor_of(ctx, e["key"])
	var p_items = build_side(ctx, p, pla, CoreConst.Owner.PlayerInventory, with_gems)''')
    source=source.replace('it._readyInit()\n\tchr.inventory.addItem(it, it.occupiedCells)',
        '''if e.has("crafted"):
		it.crafted = e["crafted"]
	it._readyInit()
	chr.inventory.addItem(it, it.occupiedCells)
	if e.has("effects") and it.has_method("setCraftedEffects"):
		it.setCraftedEffects(e["effects"])''')
    (project / 'Compare.gd').write_text(source)
    command = [str(Path(args.godot).resolve()), '--no-window', '--audio-driver', 'Dummy',
               '--path', str(project), '--script', 'Compare.gd']
    proc = subprocess.run(command, capture_output=True, text=True, timeout=180)
    (project / 'godot.log').write_text(proc.stdout + proc.stderr)
    gd = parse_rows(proc.stdout)
    py = {}
    names = sorted(lineups)
    for a in names:
        for b in names:
            if a == b:
                continue
            with contextlib.redirect_stdout(io.StringIO()):
                eng = GDCoreEngine(lineups[a], lineups[b], {}, {},
                                   seed=20260923 + 101 * names.index(a) + names.index(b),
                                   max_time=180, probe_bases=(_make_bench_probe(),)).run()
            py[f'{a} vs {b}'] = outcome(eng)
    diff = {k: {'godot': gd.get(k), 'python': v} for k, v in py.items() if gd.get(k) != v}
    expected=len(names)*(len(names)-1)
    result = {'passed': proc.returncode == 0 and len(gd) == expected and not diff,
              'godot_returncode': proc.returncode, 'godot_rows': len(gd), 'python_rows': len(py),
              'differences': diff, 'scope': f'{len(names)} focused fixtures, {expected} fixed-seed fights; not a full original-oracle guarantee',
              'baseline': gd, 'python': py}
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ('baseline', 'python', 'differences')}))
    print('differences', len(diff))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
