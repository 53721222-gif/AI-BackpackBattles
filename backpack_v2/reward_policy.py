"""Sample legal item priorities, human relations, reserved cells and socket edits."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
import math

import torch
from torch import nn

from backpack_ai.provenance import digest
from backpack_v2.board_ops import (extract_inventory_parts, get_placement_table, is_valid_layout_fast,
                                  item_aff_masks, item_occ_mask, pack_bags_contiguous, pack_remaining_items)
from backpack_v2.gems import check_gem_inventory, gem_neighbors, prepare_gem_pool
from backpack_v2.semantics import get_catalog


def cold_inventory(state):
    bags, items = extract_inventory_parts(prepare_gem_pool(state))
    return {**state, 'items': sorted(bags+items, key=digest), 'storage':[], 'gem_pool':[]}


def mask(entry, cat):
    return item_occ_mask(cat.spec_of(entry['id']), *entry['at'], entry.get('r',0))


def mine(boards):
    """Keep relative transforms and real empty spear stars; discard source coordinates."""
    cat = get_catalog()
    counts = Counter()
    for board in boards:
        entries = board['items']
        graph = cat.compile_board(board)
        neighbors = defaultdict(set)
        for u,v,t,f in zip(graph.edge_src,graph.edge_dst,graph.edge_type,graph.edge_feat):
            if t > 4 or not f[8]:
                continue
            if t == 4 and entries[u]['id'] not in ('Fanny Pack','Engineer Box'):
                continue
            neighbors[int(v if t == 4 else u)].add(int(u if t == 4 else v))
        for u, linked in neighbors.items():
            anchor = entries[u]
            ar,ac = anchor['at']
            empty = []
            if anchor['id'] == 'Holy Spear':
                for dr,dc in cat.spec_of(anchor['id']).aff_cells[anchor.get('r',0)//90][0]:
                    r,c = ar+dr,ac+dc
                    if 0<=r<7 and 0<=c<9 and graph.bag_occ[r,c]>=0 and graph.item_occ[r,c]<0:
                        empty.append((dr,dc))
            ordered = sorted(linked,key=lambda i:(entries[i]['id'],entries[i]['at']))[:6]
            for n in range(1,min(3,len(ordered))+1):
                for group in combinations(ordered,n):
                    parts = tuple((entries[i]['id'],entries[i]['at'][0]-ar,entries[i]['at'][1]-ac,
                                   entries[i].get('r',0)) for i in (u,*group))
                    counts[parts,tuple(empty)] += 1
    selected = []
    quotas = Counter()
    for (parts,empty),count in counts.most_common():
        key = (parts[0][0],len(parts),bool(empty),any(cat.spec_of(p[0]).is_bag for p in parts))
        if quotas[key] < 12:
            selected.append((parts,empty,count))
            quotas[key] += 1
    return selected


class Library:
    def __init__(self, rows):
        self.by_anchor = defaultdict(list)
        for parts,empty,count in rows:
            parts = tuple(tuple(x) for x in parts)
            self.by_anchor[parts[0][0]].append((parts,empty,count))
        self.cat = get_catalog()

    @lru_cache(maxsize=512)
    def matches(self, inventory):
        counts = dict(inventory)
        return [rel for key in counts for rel in self.by_anchor.get(key,())
                if all(n <= counts.get(k,0) for k,n in Counter(p[0] for p in rel[0]).items())]


ACTIONS = ('place','relation','reserve','store','keep','swap','attach','place_gem','store_gem','detach')


@dataclass
class Action:
    kind: str
    members: list
    placed: list
    occupied: int = 0
    reserved: int = 0
    support: int = 0
    frequency: int = 0
    board: dict | None = None
    removed: tuple = ()

    def prior(self):
        return {'relation':1.2,'store':-1.2,'reserve':0.2,'keep':0.4}.get(self.kind,0.) + 0.2*self.support


class RewardPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(get_catalog().specs),16)
        self.net = nn.Sequential(nn.Linear(80+len(ACTIONS)+16,48),nn.Tanh(),nn.Linear(48,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,actions,remaining,round_id,free):
        cat = get_catalog()
        def pooled(ids):
            idx = torch.tensor([cat.spec_of(k).idx for k in ids],dtype=torch.long)
            return self.embedding(idx).mean(0)
        context = pooled(e['id'] for e in remaining) if remaining else self.embedding.weight.new_zeros(16)
        def sockets(entries):
            terms = []
            for entry in entries:
                for slot,gem in enumerate(entry.get('gems',[])):
                    if isinstance(gem,str):
                        host = self.embedding.weight[cat.spec_of(entry['id']).idx]
                        stone = self.embedding.weight[cat.spec_of(gem).idx]
                        terms.append(host*stone/(1+slot))
            return torch.stack(terms).sum(0) if terms else context.new_zeros(16)

        rows = []
        for a in actions:
            names = [e['id'] for e in a.placed]
            names.extend(g for e in a.placed for g in e.get('gems',[]) if isinstance(g,str))
            emb = pooled(names) if names else context
            onehot = [float(a.kind==label) for label in ACTIONS]
            values = [round_id/18,free/63,len(remaining)/40,len(a.members)/4,a.occupied.bit_count()/12,
                      a.reserved.bit_count()/6,a.support/4,math.log1p(a.frequency)/8,
                      sum(cat.spec_of(e['id']).sps for e in a.placed)/8,
                      sum(cat.spec_of(e['id']).dps for e in a.placed)/30]
            anchor = a.placed[0] if a.placed else {}
            core = self.embedding.weight[cat.spec_of(anchor['id']).idx] if anchor else context
            r,c = anchor.get('at',(-1,-1))
            rot = anchor.get('r',0)//90
            values.extend([r/6,c/8,*[float(i==rot) for i in range(4)]])
            fitted = sockets(a.placed)
            removed = sockets(a.removed)
            rows.append(torch.cat((core,emb,context,fitted,removed,context.new_tensor(onehot+values))))
        return self.net(torch.stack(rows)).flatten()


def choose(actions, remaining, state, free, model, rng, logs):
    logits = torch.tensor([a.prior() for a in actions])
    if model is not None:
        logits = logits + model(actions,remaining,state['round'],free.bit_count())
    index = rng.choices(range(len(actions)),weights=logits.detach().softmax(0).tolist())[0]
    if model is not None:
        logs.append(logits.log_softmax(0)[index])
    return actions[index]


def choices(remaining,bags,free,library,rng):
    cat = library.cat
    by_name = defaultdict(list)
    for i,e in enumerate(remaining):
        by_name[e['id']].append(i)
    bag_masks = defaultdict(set)
    for e in bags:
        bag_masks[e['id']].add(mask(e,cat))
    actions = []
    for i in rng.sample(range(len(remaining)), min(10,len(remaining))):
        e = remaining[i]
        spec = cat.spec_of(e['id'])
        legal = [p for p in get_placement_table().get(spec.idx) if p.occ_mask & ~free == 0]
        if legal:
            p = rng.choice(legal)
            placed = [{**e,'at':[p.r,p.c],'r':p.rot_deg}]
            support = sum(bool(m & p.occ_mask) for m in bag_masks['Fanny Pack']) if spec.has_cooldown else 0
            actions.append(Action('place',[i],placed,p.occ_mask,support=support))
            if e['id']=='Holy Spear' and p.aff_masks[0] & free:
                actions.append(Action('reserve',[i],placed,p.occ_mask,p.aff_masks[0]&free,support))
        if not spec.mandatory_static:
            actions.append(Action('store',[i],[e]))
    inventory = Counter(x['id'] for x in remaining+bags)
    eligible = library.matches(tuple(sorted(inventory.items())))
    for parts,empty,count in rng.sample(eligible,min(len(eligible),48)):
        if parts[0][0] not in by_name:
            continue
        # Anchor positions are generated on the target bag layer.
        spec = cat.spec_of(parts[0][0])
        places = [p for p in get_placement_table().get(spec.idx)
                  if p.rot_deg==parts[0][3] and p.occ_mask & ~free == 0]
        rng.shuffle(places)
        for p in places[:12]:
            selected,placed,occupied,reserved = [],[],0,0
            for name,dr,dc,rot in parts:
                pos = [p.r+dr,p.c+dc]
                sp = cat.spec_of(name)
                om = item_occ_mask(sp,*pos,rot)
                if sp.is_bag:
                    if om not in bag_masks[name]:
                        break
                    continue
                idx = next((i for i in by_name[name] if i not in selected),None)
                if idx is None or om < 0 or om & (~free | occupied):
                    break
                selected.append(idx)
                placed.append({**remaining[idx],'at':pos,'r':rot})
                occupied |= om
            else:
                for dr,dc in empty:
                    r,c = p.r+dr,p.c+dc
                    if not (0<=r<7 and 0<=c<9 and free & (1<<(r*9+c))):
                        break
                    reserved |= 1<<(r*9+c)
                else:
                    actions.append(Action('relation',selected,placed,occupied,reserved,
                                          len(parts)-1,count))
                    break
        if sum(a.kind=='relation' for a in actions)>=8:
            break
    return actions


def propose(state, rng, library, model=None, bag_pool=None):
    state = cold_inventory(state)
    cat = library.cat
    bags,remaining = extract_inventory_parts(state,cat)
    packed = rng.choice(bag_pool) if bag_pool else pack_bags_contiguous(bags,rng)
    if packed is None:
        return None, []
    bags,bag_mask = packed
    placed,storage,logs = [],[],[]
    blocked = 0
    reserved = 0
    for _ in range(3):
        actions = choices(remaining,bags,bag_mask & ~blocked,library,rng)
        if not actions:
            break
        a = choose(actions,remaining,state,bag_mask & ~blocked,model,rng,logs)
        if a.kind=='store':
            storage.extend(a.placed)
        else:
            placed.extend(a.placed)
            blocked |= a.occupied | a.reserved
            reserved |= a.reserved
        remaining = [e for i,e in enumerate(remaining) if i not in a.members]
    filled, waiting, _ = pack_remaining_items(bags,bag_mask,placed,blocked,remaining,rng)
    board = {**state,'items':bags+filled,'storage':storage+waiting}
    if not is_valid_layout_fast(board['items'],board['storage'],cat):
        return None,[]
    actions = [Action('keep',[],[],board=board)]
    for neighbor in gem_neighbors(board,rng,cat,limit=8):
        kind = neighbor['_origin'][4:]
        kind = {'place':'place_gem','store':'store_gem'}.get(kind,kind)
        if reserved and any(not cat.spec_of(e['id']).is_bag and mask(e,cat) & reserved for e in neighbor['items']):
            continue
        original = board['items']+board['storage']
        old = Counter(digest(e) for e in original)
        changed = []
        for e in neighbor['items']+neighbor['storage']:
            key = digest(e)
            if old[key]:
                old[key] -= 1
            else:
                changed.append(e)
        removed = []
        for e in original:
            key = digest(e)
            if old[key]:
                old[key] -= 1
                removed.append(e)
        actions.append(Action(kind,[],changed,board=neighbor,removed=tuple(removed)))
    board = choose(actions,board['items'],state,bag_mask & ~blocked,model,rng,logs).board
    check_gem_inventory(board,state)
    return board,logs
