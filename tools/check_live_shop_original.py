"""Run original Godot metadata/rules, independently of the Python translator.

No original file is edited; the isolated project links read-only source assets.
The real ItemBook and unmounted real Shop script supply the comparison data.
"""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'output/backpack_v2/stage3_1_alignment'

PROBE='''extends SceneTree
var G
var IB
var started = false
func _initialize():
	G = root.get_node("Game")
	IB = root.get_node("ItemBook")
	connect("physics_frame", self, "tick")
func tick():
	var boot = root.get_node_or_null("Main")
	if started or boot == null or not boot.fully_built or G.PLAYER == null: return
	started = true
	G.itemLibrary = boot.G_itemLibrary
	G.SELLBOX = boot.G_SELLBOX
	G.STORAGEBOX = boot.G_STORAGEBOX
	G.curClass = G.Classes.Reaper
	G.EDITOR = false
	G.PLAYTEST = false
	G.ENGINEER_TEST = false
	G.FULLVERSION = true
	G.instanceCharacter(G.curClass)
	G.state = G.State.Shop
	IB.updateClass()
	var records = []
	for d in IB.descriptorList:
		var weights = []
		for n in range(8): weights.append(d.getThresholdWeight({d:n}))
		var recipes = []
		for r in d.recipes:
			var parts = []
			for p in r.ingredients:
				parts.append(p.identifier if typeof(p) == TYPE_OBJECT else int(p))
			recipes.append({"ingredients": parts, "catalyst": r.catalyst, "fused":r.fusedItem.identifier})
		var base = null
		var tree = null
		if d.baseIngredients != null:
			base = {}
			for part in d.baseIngredients.dict: base[part.identifier] = d.baseIngredients.dict[part]
		if d.recipeTree != null:
			tree = {}
			for part in d.recipeTree.dict: tree[part.identifier] = d.recipeTree.dict[part]
		records.append({"key":d.identifier, "index": d.itemIndex, "price": d.getPrice(),
			"sell": d.getSellPrice(), "sale": d.getSalePrice(), "threshold_weights":weights,
			"released":d.isReleased(), "crafted":d.isCraftedItem(), "recipes":recipes,
			"classes":d.classes,"base_ingredients":base,"recipe_tree":tree})
	var pools = []
	for pool in IB.curShopItems:
		var keys = []
		for d in pool: keys.append(d.identifier)
		pools.append(keys)
	var S = load("res://Core/Shop.gd").new()
	S.megaCloverDescriptor = IB.getDescriptor("Mega Clover")
	S.kingoftheBlingDescriptor = IB.getDescriptor("King of the Bling")
	var rounds = []
	for r in range(1,19):
		G.curRound = r
		rounds.append({"round":r,"odds":S.getRarityOddsForCurRound(),"unique_chance":S.getUniqueChance()})
	var costs = []
	for n in [0,1,3,4,5,9999998,9999999]:
		S.rerollsThisRound = n
		costs.append([n,S.getRerollCost()])
	var callbacks = []
	for key in ["Dark Ritual","Uniquely Unique","Smelly Barrier","Solaris","Shielded","Stoned","Knife to Meet You","Spicy Banana","Acorn Ace","Spirit Bells","Heavy Drinking","Mana Mastery","Power of the Moon","King of the Bling"]:
		var item = IB.getDescriptor(key).instantiate()
		item.onBought()
		callbacks.append({"key":key,"data":item.getData()})
		item.free()
	var f = File.new()
	f.open("res://result.json",File.WRITE)
	f.store_string(to_json({"descriptors":records,"pools":pools,"rounds":rounds,"reroll_costs":costs,"callbacks":callbacks}))
	f.close()
	S.free()
	quit()
'''

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    work=OUT/'original_rules';work.mkdir(exist_ok=True)
    for p in (ROOT/'oracle').iterdir():
        if p.name in ('project.godot','oracle_fight.gd'):continue
        target=work/p.name
        if not target.exists():target.symlink_to(p,target_is_directory=p.is_dir())
    (work/'project.godot').write_bytes((ROOT/'oracle/project.godot').read_bytes())
    (work/'probe.gd').write_text(PROBE)
    with (work/'godot.log').open('w') as log:
        proc=subprocess.run([str(ROOT/'work/godot36/Godot.app/Contents/MacOS/Godot'),
            '--no-window','--audio-driver','Dummy','--path',str(work),'--script','probe.gd'],
            stdout=log,stderr=subprocess.STDOUT,text=True,timeout=90)
    if proc.returncode or not(work/'result.json').exists():raise RuntimeError((work/'godot.log').read_text()[-6000:])
    from backpack_v2.live_shop import LiveShopEnv
    from backpack_v2.shop_runtime import ShopRuntime
    from dataclasses import replace
    env=LiveShopEnv();env.items=[];env.storage=[];rt=ShopRuntime(env)
    original=json.loads((work/'result.json').read_text());failures=[];checks=0
    with rt.active():
        rt.book.updateClass()
        for row in original['descriptors']:
            d=rt.book.getDescriptor(row['key'])
            recipes=[dict(ingredients=[i.key if hasattr(i,'key') else int(i) for i in r.ingredients],
                catalyst=r.catalyst,fused=r.fusedItem.key) for r in d.recipes]
            actual=dict(key=d.key,index=d.itemIndex,price=d.getPrice(),sell=d.getSellPrice(),sale=d.getSalePrice(),
                threshold_weights=[d.getThresholdWeight({d:n}) for n in range(8)],released=d.isReleased(),
                crafted=d.isCraftedItem(),recipes=recipes,classes=d.classes,
                base_ingredients={k.key:v for k,v in d.baseIngredients.dict.items()} if d.baseIngredients is not None else None,
                recipe_tree={k.key:v for k,v in d.recipeTree.dict.items()} if d.recipeTree is not None else None)
            for key,value in row.items():
                checks+=1
                if actual[key]!=value:failures.append(dict(item=d.key,field=key,original=value,python=actual[key]))
        checks+=1
        pools=[[d.key for d in pool] for pool in rt.book.curShopItems]
        if pools!=original['pools']:failures.append(dict(field='shop_pools',original=original['pools'],python=pools))
        for row in original['rounds']:
            env.progress=replace(env.progress,round=row['round'])
            for key,value in dict(odds=env.rarity_odds(),unique_chance=rt.shop.getUniqueChance()).items():
                checks+=1
                if value!=row[key]:failures.append(dict(round=row['round'],field=key,original=row[key],python=value))
        for row in original['callbacks']:
            item=rt.book.generateItem(row['key']);item.onBought();checks+=1
            if item.getData()!=row['data']:failures.append(dict(field='onBought/getData',original=row,python=item.getData()))
        for n,cost in original['reroll_costs']:
            env.rerolls=n;checks+=1
            if env.reroll_cost()!=cost:failures.append(dict(field='reroll_cost',n=n,original=cost,python=env.reroll_cost()))
    summary=dict(scope='real original Godot ItemBook/Shop rules, no Python translation on oracle side',
        descriptor_count=len(original['descriptors']),recipe_count=sum(len(d['recipes']) for d in original['descriptors']),
        checks=checks,failures=failures,original_reroll_costs=original['reroll_costs'])
    (OUT/'original-rules-comparison.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='failures'},ensure_ascii=False),flush=True)
    print('failures',len(failures),str(failures)[:3000])
    return bool(failures)

if __name__=='__main__':sys.exit(main())
