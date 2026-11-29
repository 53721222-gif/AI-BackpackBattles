"""Reassign interchangeable footprints on a cold solver's legal board using human relation odds."""
from collections import Counter, defaultdict
from functools import lru_cache
import math
import random

from backpack_ai.joint_benchmark import boot_delta, seeded
from backpack_ai.provenance import atomic_json
from backpack_v2.board_ops import is_valid_layout_fast, item_aff_masks
from backpack_v2.gems import battle_key, check_gem_inventory
from backpack_v2.late_experiment import checked_read, confirm, panel
from backpack_v2.reward_data import OUT, FROZEN
from backpack_v2.reward_train import read, baselines
from backpack_v2.semantics import get_catalog


class Slots:
    def __init__(self, board):
        self.board = board
        self.items = board['items']
        self.cat = get_catalog()
        self.specs = [self.cat.spec_of(e['id']) for e in self.items]
        self.keys = [s.key for s in self.specs]
        self.crafted = [bool(e.get('crafted') or e.get('effects')) for e in self.items]
        self.initial = [(i,e.get('r',0)//90) for i,e in enumerate(self.items)]
        bags,gear = {},{}
        classes = defaultdict(list)
        for i,(e,sp) in enumerate(zip(self.items,self.specs)):
            shape = min(tuple(sorted(cells)) for cells in sp.occ_cells)
            classes[sp.is_bag,shape].append(i)
            r,c = e['at']
            for dr,dc in sp.occ_cells[self.initial[i][1]]:
                (bags if sp.is_bag else gear)[r+dr,c+dc]=i
        self.groups = list(classes.values())
        self.orient = {}
        self.hits = {}
        self.bag_contacts = defaultdict(set)
        for cell,i in gear.items():
            self.bag_contacts[bags[cell]].add(i)
        for slots in self.groups:
            for pos in slots:
                at = self.items[pos]['at']
                fixed = set(self.specs[pos].occ_cells[self.initial[pos][1]])
                for item in slots:
                    sp = self.specs[item]
                    rotations = [rot for rot in range(4) if set(sp.occ_cells[rot])==fixed]
                    self.orient[pos,item]=rotations
                    for rot in rotations:
                        hits = []
                        for color,cells in enumerate(sp.aff_cells[rot]):
                            seen = set()
                            for dr,dc in cells:
                                cell = at[0]+dr,at[1]+dc
                                index = gear.get(cell)
                                if index is None:
                                    if sp.key=='Holy Spear' and cell in bags:
                                        hits.append((color,-1))
                                elif index!=pos:
                                    seen.add(index)
                            hits.extend((color,idx) for idx in sorted(seen))
                        self.hits[pos,item,rot]=hits
        self.mobile = [g for g in self.groups if len(g)>1 or any(len(self.orient[i,i])>1 for i in g)]

    def edges(self, layout):
        for pos,(item,rot) in enumerate(layout):
            name = self.keys[item]
            if name in ('Fanny Pack','Engineer Box'):
                for idx in self.bag_contacts[pos]:
                    target = layout[idx][0]
                    if self.cat.bag_compatible(self.specs[item].idx,self.specs[target].idx):
                        yield (name,4,self.keys[target])
            for color,idx in self.hits[pos,item,rot]:
                if idx<0:
                    yield (name,color,'<empty>')
                else:
                    other = layout[idx][0]
                    if self.cat.star_compatible(self.specs[item].idx,self.specs[other].idx,color,self.crafted[other]):
                        yield (name,color,self.keys[other])

    def randomize(self,rng):
        layout = list(self.initial)
        for slots in self.mobile:
            for pos,item in zip(slots,rng.sample(slots,len(slots))):
                layout[pos]=(item,rng.choice(self.orient[pos,item]))
        return layout

    def altered(self,layout,rng):
        group = rng.choice(self.mobile)
        p = rng.choice(group)
        q = rng.choice(group)
        changed = list(layout)
        a,b = layout[p][0],layout[q][0]
        changed[p]=(b,rng.choice(self.orient[p,b]))
        changed[q]=(a,rng.choice(self.orient[q,a]))
        return changed

    def pack(self,layout):
        # Preserve replay instance order. Only change the assigned coordinates and rotation.
        active = list(self.items)
        for pos,(item,rot) in enumerate(layout):
            active[item]={**self.items[item],'at':self.items[pos]['at'],'r':rot*90}
        board = {**self.board,'items':active}
        if not is_valid_layout_fast(active,board.get('storage',[]),self.cat):
            raise ValueError('footprint mismatch')
        check_gem_inventory(board,self.board)
        return board


def train_prior():
    observed, null = Counter(),Counter()
    for board in read(OUT/'bank.json'):
        slots = Slots(board)
        observed.update(slots.edges(slots.initial))
        rng = random.Random(seeded('null',board['name']))
        for _ in range(3):
            null.update(slots.edges(slots.randomize(rng)))
    return {edge: max(-2.,min(3.,math.log((n+2)/(null[edge]/3+2)))) for edge,n in observed.items()}


def proposals(slots,weights,rng,goal=None):
    if not slots.mobile:
        return [slots.board]
    def value(arr):
        edges = list(slots.edges(arr))
        if goal is not None:
            counts = Counter(edges)
            return sum(min(n,goal[e]) for e,n in counts.items())
        return sum(weights.get(e,0.)+.12 for e in edges)
    boards = [slots.board]
    seen = {battle_key(slots.board,slots.cat)}
    for turn in range(8):
        current = slots.randomize(rng) if turn%3==2 else slots.initial
        score = high = value(current)
        champion = current
        for step in range(180):
            candidate = slots.altered(current,rng)
            new = value(candidate)
            if new>high:
                high,champion=new,candidate
            temperature = .05+.9*(1-step/180)
            if new>=score or rng.random()<math.exp((new-score)/temperature):
                current,score = candidate,new
        board = slots.pack(champion)
        key = battle_key(board,slots.cat)
        if key not in seen:
            seen.add(key)
            boards.append(board)
    return boards


def diagnose():
    prior = train_prior()
    refs = baselines()
    pools = {k:checked_read(FROZEN,k+'-train.json') for k in ('search','confirmation')}
    rows = []
    for state in [s for s in read(OUT/'screen.json') if s['round']>=13]:
        path=OUT/'assignment-diagnostic'/state['name'].replace(':','_')/'row.json'
        if path.exists():
            rows.append(read(path))
            continue
        base = refs[state['name']]
        slots = Slots(base)
        expert = Slots(state)
        goal = Counter(expert.edges(expert.initial))
        plans = {k:panel(state,v,k,32 if k=='search' else 128,seeded('assign',k,state['name'])) for k,v in pools.items()}
        finals = {'v3':base,'human':state}
        for tag,target in [('learned',None),('human-relations',goal)]:
            variants = proposals(slots,prior,random.Random(seeded(state['name'])),target)
            trial = confirm(variants,plans['search'],threads=1,live=True,untrusted=[],output=path.parent/'oracle-select')
            finals[tag] = variants[max(range(len(variants)),key=lambda i:trial[i]['win_rate'])]
        result = confirm(list(finals.values()),plans['confirmation'],threads=1,live=True,untrusted=[],output=path.parent/'oracle-confirm')
        row={'name':state['name'],'round':state['round'],'group':state['group'],
             'outcomes':{k:v['outcomes'] for k,v in zip(finals,result)},'schedule':result[0]['schedule_digest']}
        atomic_json(path,row)
        rows.append(row)
    report = {}
    for low in (13,16):
        subset = [r for r in rows if r['round']>=low]
        report[f'R{low}-18']={k:boot_delta([{'group':r['group'],'delta':(sum(r['outcomes'][k])-sum(r['outcomes']['v3']))/128}
                             for r in subset]) for k in ('human','learned','human-relations')}
    atomic_json(OUT/'assignment-diagnostic/report.json',report)
    print(report)


if __name__=='__main__':
    diagnose()
