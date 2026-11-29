"""Retile only the bag layer while preserving every occupied item, socket, rotation and free cell."""
from collections import Counter, defaultdict
import json
import math
import random

from ortools.sat.python import cp_model

from backpack_ai.joint_benchmark import boot_delta, seeded
from backpack_ai.provenance import atomic_json
from backpack_v2.board_ops import get_placement_table, is_valid_layout_fast
from backpack_v2.gems import battle_key, check_gem_inventory
from backpack_v2.late_experiment import checked_read, confirm, panel
from backpack_v2.reward_data import BASE, OUT, FROZEN
from backpack_v2.reward_policy import mask
from backpack_v2.reward_train import read, baselines
from backpack_v2.semantics import get_catalog


def layers(board):
    cat = get_catalog()
    groups = defaultdict(list)
    active = []
    for index,e in enumerate(board['items']):
        if cat.spec_of(e['id']).is_bag:
            groups[e['id']].append((index,e,mask(e,cat)))
        else:
            active.append((e['id'],mask(e,cat)))
    return groups,active


def contacts(board):
    cat = get_catalog()
    groups,active=layers(board)
    counts = Counter()
    for name,entries in groups.items():
        valid = [(k,m) for k,m in active if cat.bag_compatible(cat.spec_of(name).idx,cat.spec_of(k).idx)]
        for _,_,bm in entries:
            counts.update((name,k) for k,m in valid if m&bm)
    return counts


def learn(excluded):
    human,solver=Counter(),Counter()
    for line in (BASE/'campaign/train-2000.jsonl').open():
        row=json.loads(line)
        if row['state']['round']<9 or row['state']['group'] in excluded:
            continue
        candidates={b['origin']:b for b in row['candidates']}
        if 'human' in candidates and 'v3' in candidates:
            human.update(contacts(candidates['human']))
            solver.update(contacts(candidates['v3']))
    return {key:math.log((human[key]+5)/(solver[key]+5)) for key in human.keys()|solver.keys()}


def retile(board,weights,rng,goal=None):
    cat=get_catalog()
    groups,active=layers(board)
    full=0
    for entries in groups.values():
        for _,_,bm in entries:
            full |= bm
    # Equal named bags can have distinct persistent fields. Keep their original instances
    # and order on reconstruction, assigning unchanged placements first.
    variables={}
    cell_terms=defaultdict(list)
    edge_terms=defaultdict(list)
    objectives=[]
    model=cp_model.CpModel()
    for name,entries in groups.items():
        sp=cat.spec_of(name)
        valid=[(k,m) for k,m in active if cat.bag_compatible(sp.idx,cat.spec_of(k).idx)]
        original={m for _,_,m in entries}
        placements={}
        for place in get_placement_table().get(sp.idx):
            bm=place.occ_mask
            if bm in placements or bm & ~full:
                continue
            var=model.new_bool_var('')
            placements[bm]=(var,place)
            model.add_hint(var,int(bm in original))
            remaining=bm
            while remaining:
                bit=remaining & -remaining
                cell_terms[bit].append(var)
                remaining-=bit
            bonus=rng.uniform(-.3,.3)
            for target,m in valid:
                if m & bm:
                    edge=(name,target)
                    edge_terms[edge].append(var)
                    bonus+=weights.get(edge,0.)+.15
            objectives.append((round(bonus*100) if goal is None else round(bonus*3))*var)
        model.add(sum(v for v,p in placements.values())==len(entries))
        variables[name]=placements
    for terms in cell_terms.values():
        model.add_exactly_one(terms)
    if goal is not None:
        for edge,terms in edge_terms.items():
            desired=goal[edge]
            loss=model.new_int_var(0,len(terms)+desired,'')
            model.add_abs_equality(loss,sum(terms)-desired)
            objectives.append(-100*loss)
    model.maximize(sum(objectives))
    solver=cp_model.CpSolver()
    solver.parameters.max_time_in_seconds=.45
    solver.parameters.num_search_workers=1
    solver.parameters.random_seed=rng.randrange(1<<29)
    solver.parameters.randomize_search=True
    if solver.solve(model) not in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        return None
    items=list(board['items'])
    for name,entries in groups.items():
        places={bm:p for bm,(v,p) in variables[name].items() if solver.value(v)}
        moved=[]
        for idx,e,bm in entries:
            if bm in places:
                del places[bm]
            else:
                moved.append((idx,e))
        for (idx,e),p in zip(moved,places.values(),strict=True):
            items[idx]={**e,'at':[p.r,p.c],'r':p.rot_deg}
    result={**board,'items':items}
    check_gem_inventory(result,board)
    if not is_valid_layout_fast(items,result.get('storage',[]),cat):
        raise RuntimeError('invalid bag-only reconstruction')
    return result


def diagnose():
    subset=[b for b in read(OUT/'screen.json') if b['round']>=13]
    weights=learn({b['group'] for b in subset})
    base=baselines()
    pools={k:checked_read(FROZEN,k+'-train.json') for k in ('search','confirmation')}
    results=[]
    for s in subset:
        folder=OUT/'bag-assignment'/s['name'].replace(':','_')
        path=folder/'row.json'
        if path.exists():
            results.append(read(path))
            continue
        start=base[s['name']]
        plans={k:panel(s,v,k,n,seeded('bag-only',k,s['name'])) for (k,v),n in zip(pools.items(),(32,128))}
        finals={'v3':start,'human':s}
        counts={}
        for arm,goal in [('trained',None),('human-contacts',contacts(s))]:
            rng=random.Random(seeded(s['name'],'bag-only'))
            options={battle_key(start,get_catalog()):start}
            for _ in range(8):
                candidate=retile(start,weights,rng,goal)
                if candidate is not None:
                    options.setdefault(battle_key(candidate,get_catalog()),candidate)
            boards=list(options.values())
            scores=confirm(boards,plans['search'],threads=1,live=True,untrusted=[],output=folder/'select')
            finals[arm]=boards[max(range(len(boards)),key=lambda i:scores[i]['win_rate'])]
            counts[arm]=len(boards)
        bouts=confirm(list(finals.values()),plans['confirmation'],threads=1,live=True,untrusted=[],output=folder/'confirm')
        row={'name':s['name'],'group':s['group'],'round':s['round'],'counts':counts,
             'outcomes':{k:b['outcomes'] for k,b in zip(finals,bouts)},'schedule':bouts[0]['schedule_digest']}
        atomic_json(path,row)
        results.append(row)
    summary={}
    for lo in (13,16):
        subset=[r for r in results if r['round']>=lo]
        summary[f'R{lo}-18']={a:boot_delta([{'group':r['group'],'delta':
             (sum(r['outcomes'][a])-sum(r['outcomes']['v3']))/128} for r in subset])
             for a in ('trained','human-contacts','human')}
    atomic_json(OUT/'bag-assignment/report.json',summary)


if __name__=='__main__':
    diagnose()
