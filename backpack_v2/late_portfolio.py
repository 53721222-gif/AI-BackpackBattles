"""Compare late-game restart and footprint-reassignment portfolios at the same eight CPU threads."""
from concurrent.futures import ProcessPoolExecutor, wait
from functools import lru_cache
import random
import time

from backpack_ai.budget import schedule
from backpack_ai.joint_benchmark import boot_delta, seeded
from backpack_ai.joint_data import match_panel
from backpack_ai.provenance import atomic_json
from backpack_v2.board_ops import assemble_for_sim, get_placement_table
from backpack_v2.gems import battle_key, check_gem_inventory
from backpack_v2.late_experiment import _context, _native_baseline, checked_read, confirm, panel
from backpack_v2.lns import _TrackedCand, _advance_evaluations
from backpack_v2.relation_assignment import Slots, proposals, train_prior
from backpack_v2.reward_data import OUT, FROZEN
from backpack_v2.reward_policy import cold_inventory
from backpack_v2.reward_train import read
from backpack_v2.semantics import get_catalog
from backpack_v2.solver import solve_state
from native_sim.sim import get_simulator


@lru_cache(None)
def context(threads):
    return _context(FROZEN,threads,None,None)


def initialize_lane():
    context(4)
    get_placement_table()
    get_simulator()


def lane(state,opponents,seed,deadline):
    remaining = deadline-time.monotonic()
    if remaining<2:
        return []
    result = solve_state(state,opponents,seed=seed,budget_s=remaining,ctx=context(4),
                         method='v3',live_deferred=True,return_trace=True)
    ordered = [result['board']]+[r['board'] for r in sorted(result['trace'],
                            key=lambda r:(r['eval_count'],r['win_rate']),reverse=True)]
    seen,boards = set(),[]
    for b in ordered:
        key = battle_key(b,get_catalog())
        if key not in seen:
            seen.add(key)
            boards.append(b)
        if len(boards)==3:
            break
    return boards


def race(boards,plan,deadline):
    cat,sim = get_catalog(),get_simulator()
    selected,seen = [],set()
    for b in boards:
        key = battle_key(b,cat)
        if key not in seen:
            selected.append(_TrackedCand(b,key,'portfolio',0))
            seen.add(key)
    if not selected:
        raise ValueError('empty lane pool')
    top = selected
    winner = top[0]
    shared_fights = 0
    latency = []
    work = 0
    for n,keep in ((8,4),(24,3),(48,2),(80,1)):
        work += _advance_evaluations(top,n,plan,rnd=boards[0]['round'],below_master=boards[0]['rating']<400,
                         n_threads=8,sim=sim,cat=cat,live_deferred=True,deadline=deadline,latency=latency)
        if any(c.eval_count!=n for c in top):
            break
        top = sorted(top,key=lambda c:(c.wins_sum,c.hp_margin_sum),reverse=True)[:keep]
        winner = top[0]
        shared_fights = n
    return winner.board,{'shared_fights':shared_fights,'fights':work,'candidates':len(selected)}


def measure(state,pool,prior,pools):
    source=cold_inventory(state)
    search,_ = match_panel(state,pools['search'],'search')
    confirm_plan = panel(state,pools['confirmation'],'confirmation',128,seeded('portfolio-confirm',state['name']))
    seed=seeded('portfolio',state['name'])
    finals,times,stats={'human':state},{},{}
    for arm,live in [('v3',False),('v3-live',True)]:
        start=time.monotonic()
        result=solve_state(source,search,seed=seed,budget_s=28,ctx=context(8),method='v3',
                   live_deferred=live,simulator=None if live else _native_baseline(FROZEN))
        finals[arm]=result['board']
        times[arm]=time.monotonic()-start
    start=time.monotonic()
    shuffled=random.Random(seed).sample(search,len(search))
    # The final vote uses opponent identities unseen during either lane's search.
    cutoff=max(1,len(shuffled)//3)
    judges,discovery=shuffled[:cutoff],shuffled[cutoff:]
    if not discovery:
        raise ValueError('cannot isolate final voters')
    tasks=[pool.submit(lane,source,discovery,seeded(seed,i),start+19.0) for i in (0,1)]
    sim=get_simulator()
    plan=[(sim.pack_side(assemble_for_sim(o)),s) for o,s in schedule(judges,80,seed)]
    lanes=[future.result() for future in tasks]
    if not all(lanes):
        raise RuntimeError('a restart failed to return a legal layout')
    elapsed=time.monotonic()-start
    base=[boards[0] for boards in lanes]
    for arm in ('restarts','reassign'):
        branch_start=time.monotonic()
        candidates=list(base)
        if arm=='restarts':
            for boards in lanes:
                candidates.extend(boards[1:3])
        else:
            for i,b in enumerate(base):
                slots=Slots(b)
                variants=proposals(slots,prior,random.Random(seeded(seed,i,'assign')))
                ranked=sorted(variants[1:],key=lambda v:strength(Slots(v),prior),reverse=True)
                candidates.extend(ranked[:2])
        # Each branch pays its own complete generation and selection cost.
        deadline=branch_start+max(0.,27.5-elapsed)
        finals[arm],stats[arm]=race(candidates,plan,deadline)
        times[arm]=elapsed+time.monotonic()-branch_start
    for b in finals.values():
        check_gem_inventory(b,state)
    target=OUT/'portfolio-screen'/state['name'].replace(':','_')
    results=confirm(list(finals.values()),confirm_plan,threads=8,live=True,untrusted=[],output=target/'oracle')
    row={'name':state['name'],'round':state['round'],'group':state['group'],'seconds':times,'racing':stats,
         'schedule':results[0]['schedule_digest'],'outcomes':{k:r['outcomes'] for k,r in zip(finals,results)}}
    atomic_json(target/'row.json',row)
    return row


def strength(slots,weights):
    return sum(weights.get(e,0.)+.12 for e in slots.edges(slots.initial))


def screen():
    rows=read(OUT/'screen.json')
    pools={k:checked_read(FROZEN,k+'-train.json') for k in ('search','confirmation')}
    prior=train_prior()
    context(8)
    get_placement_table()
    measured=[]
    with ProcessPoolExecutor(max_workers=2,initializer=initialize_lane) as pool:
        # Model and table initialization are process startup, reported separately from a warm service request.
        wait([pool.submit(initialize_lane) for _ in range(2)])
        for state in rows:
            if state['round']<13:
                continue
            path=OUT/'portfolio-screen'/state['name'].replace(':','_')/'row.json'
            measured.append(read(path) if path.exists() else measure(state,pool,prior,pools))
    report = {}
    for lo in (13,16):
        subset=[row for row in measured if row['round']>=lo]
        report[f'R{lo}-18']={arm+' vs '+base:boot_delta([{'group':r['group'],'delta':
            (sum(r['outcomes'][arm])-sum(r['outcomes'][base]))/128} for r in subset])
            for arm in ('v3','v3-live','restarts','reassign') for base in ('human','v3','v3-live') if arm!=base}
    report['max_seconds']={arm:max(r['seconds'][arm] for r in measured) for arm in measured[0]['seconds']}
    atomic_json(OUT/'portfolio-screen/report.json',report)


if __name__=='__main__':
    screen()
