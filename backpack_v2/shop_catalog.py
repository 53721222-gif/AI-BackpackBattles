"""Read-only shop metadata from original tables/scripts; no strategy item lists."""
from dataclasses import dataclass
from functools import lru_cache
import ast
import json
from pathlib import Path
import re

from tools.item_sheet import load_rows
from backpack_v2.resource_profiles import hierarchy,number

ROOT=Path(__file__).resolve().parents[1]


def constant(text,key):
    value=re.search(r'(?:const|var)\s+'+re.escape(key)+r'\b(?:\s*:\s*\w+)?\s*(?::=|=)\s*',text)
    if not value:raise ValueError('Missing source constant: '+key)
    rest=text[value.end():]
    if rest.startswith('['):
        depth=0
        for end,ch in enumerate(rest):
            depth+=(ch=='[')-(ch==']')
            if depth==0:break
        raw=rest[:end+1]
    else:raw=rest.splitlines()[0].split('#')[0]
    return ast.literal_eval(raw.strip().replace('true','True').replace('false','False'))


@dataclass(frozen=True)
class ShopItem:
    key: str
    rarity: int
    price: int
    types: tuple
    classes: int
    shop: str
    threshold: int
    weight: float
    gate: str
    required: str
    earliest: int
    latest: int
    singular: bool
    subclass: str
    script: str


class ShopCatalog:
    def __init__(self):
        self.raw=load_rows();self.runtime=json.loads((ROOT/'assets/gd_core_runtime.json').read_text())
        self.classes=self.runtime['classes'];self.items={};self.recipes=[]
        game=(ROOT/'oracle/Core/Game.gd').read_text();shop=(ROOT/'oracle/Core/Shop.gd').read_text()
        self.odds=constant(shop,'rarityOdds');self.income=constant(game,'goldGain')
        self.skill_rounds=(constant(game,'SKILL_ROUND1'),constant(game,'SKILL_ROUND2'))
        self.skills_enabled=constant(game,'SKILLS_ENABLED')
        self.reroll_threshold=constant(shop,'REROLL_THRESHOLD1')
        self.sale_chance=constant(shop,'SALE_CHANCE');self.unique_chances=constant(shop,'UNIQUE_CHANCES')
        self.bag_pity=constant(game,'BAG_PITY_TIMER')
        self.aliases=dict(re.findall(r'(\w+)\s*(?::=|=)\s*(?:ItemBook\.)?getDescriptor\("([^"]+)"\)',(ROOT/'oracle/Sheets/ItemBook.gd').read_text()))
        self.rarity_names=('Common','Rare','Epic','Legendary','Godly','Unique')
        for key,entry in self.runtime['items'].items():
            row=self.raw[key];d=entry['descr'];shopflag=row['shop'];subclass=shopflag.split('>',1)[1] if '>' in shopflag else ''
            self.items[key]=ShopItem(key=key,rarity=int(d['rarity']),price=int(d['price']),
                types=tuple(t.lower() for t in (row['type']+' '+row['extraTypes'].replace(',',' ')).split()),
                classes=int(d['classes']),shop=shopflag,threshold=int(row['threshold'] or 100),
                weight=float(row['weight'] or 1),gate=row['gateItem'],required=row['requires'],
                earliest=int(row['earliestRound'] or 4),latest=int(row['latestRound'] or 18),
                singular='Singular' in row['tags'].split(','),subclass=subclass,script=entry['script'])
        # This is the existing exported original recipe registry, not a second
        # hand-maintained recipe list or a strategy template.
        recipe_db=json.loads((ROOT/'assets/battle_items.json').read_text())['items']
        for fused,entry in recipe_db.items():
            for row in entry.get('originating_recipes',[]):
                self.recipes.append(dict(base=row['b'],ingredients=row['i'],catalysts=row['c'],fused=fused))
        self.crafted={r['fused'] for r in self.recipes}
        source=(ROOT/'oracle/Items/ItemDescriptor.gd').read_text()
        start_weapon=re.search(r'func isStartingWeapon\(\)[\s\S]*?identifier == "([^"]+)"',source)
        self.starting_weapon_excluded={start_weapon.group(1)} if start_weapon else set()
        self.effects=self._extract_basic_economy()

    def character(self,key,loadout=0):
        path=ROOT/'oracle/CharacterClasses'/key/(key+'.tres');text=path.read_text()
        resources={}
        for block in re.split(r'(?=\[sub_resource)',text):
            match=re.match(r'\[sub_resource[^\]]*id=(\d+)\]',block)
            name=re.search(r'itemName = "([^"]+)"',block)
            at=re.search(r'topLeftCell = Vector2\(\s*(-?\d+),\s*(-?\d+)\s*\)',block)
            if match and name and at:
                facing=re.search(r'faceDirection = (\d+)',block)
                resources[int(match.group(1))]=dict(id=name.group(1),at=[int(at.group(2)),int(at.group(1))],
                    r=90*int(facing.group(1)) if facing else 0,gems=[])
        field='startingItems' if loadout==0 else 'startingItems2'
        ids=re.search(r'^'+field+r' = \[([^\n]*)\]',text,re.M)
        if not ids:raise ValueError('Unsupported character loadout')
        placed=[resources[int(i)] for i in re.findall(r'SubResource\(\s*(\d+)\s*\)',ids.group(1))]
        base=self.runtime['characters'][key]
        return dict(character=key,health=int(base['health']),stamina=float(base['stamina']),gold=int(base['gold']),items=placed)

    def _extract_basic_economy(self):
        effects={}
        for key,item in self.items.items():
            out=[]
            for info in hierarchy(item.script):
                fn=info['methods'].get('onShopEntered')
                if fn is None:continue
                d=self.runtime['items'][key]['descr']
                for statement in fn.body:
                    if isinstance(statement,ast.Expr) and isinstance(statement.value,ast.Call):
                        call=statement.value
                        if isinstance(call.func,ast.Attribute) and call.func.attr=='giveGold' and call.args:
                            amount=number(call.args[0],{},d)
                            out.append(dict(operation='gold_per_shop',amount=amount,expression=ast.unparse(call.args[0]),
                                resolved=amount is not None,source=info['resource']))
                break
            if out:effects[key]=out
        return effects

    def regular_pool(self,character,rarity):
        mask=1<<self.classes[character]
        return [i for i in self.items.values() if i.rarity==rarity and not i.gate and not i.subclass
                and 'skill' not in i.types and i.shop not in ('no','special','unique') and i.classes&mask
                and (i.key not in self.crafted or i.shop=='yes')]

    def subclass_items(self,character):
        return [i for i in self.items.values() if i.shop.startswith(character+'>')]

    def skill_pool(self,character,stage,owned):
        mask=1<<self.classes[character];fixed={self.aliases.get(k) for k in ('justStatsDescriptor','moreStatsDescriptor','unidentifiedSkillDescriptor')}
        return [i for i in self.items.values() if 'skill' in i.types and i.key not in owned and i.key not in fixed
                and i.classes&mask and ' ' in i.shop and str(stage) in i.shop.split(' ',1)[1].split(',')
                and (not i.required or i.required in owned)]


@lru_cache(maxsize=1)
def shop_catalog():return ShopCatalog()
