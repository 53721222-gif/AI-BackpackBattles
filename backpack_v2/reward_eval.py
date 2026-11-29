"""Cold 28s matched arms, independent shortlist measurement and promotion decisions."""
import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import time

import torch

from backpack_ai.board import validate_layout
from backpack_ai.budget import schedule
from backpack_v2.board_ops import assemble_for_sim, extract_inventory_parts, pack_bags_contiguous
from backpack_v2.lns import _TrackedCand, _advance_evaluations
from native_sim.sim import get_simulator
from backpack_ai.joint_benchmark import boot_delta, seeded
from backpack_ai.joint_data import file_digest, match_panel
from backpack_ai.provenance import atomic_json, digest
from backpack_v2.gems import battle_key, check_gem_inventory
from backpack_v2.late_experiment import _context, _native_baseline, checked_read, confirm, panel
from backpack_v2.reward_data import BASE, FROZEN, OUT
from backpack_v2.reward_policy import Library, RewardPolicy, cold_inventory, propose
from backpack_v2.reward_train import read
from backpack_v2.solver import solve_state
from engine.data import load_items


@lru_cache(None)
def resources(role):
    split = 'train' if role=='screen' else 'development'
    return (_context(FROZEN,1,None,None),Library(read(OUT/'patterns.json')),
            {p:checked_read(FROZEN,f'{p}-{split}.json') for p in ('search','labels','confirmation')})


@lru_cache(None)
def policy(tag):
    path = OUT/tag/'policy.pt'
    if read(OUT/tag/'complete.json')['sha256']!=file_digest(path):
        raise ValueError('missing or changed trained policy')
    net = RewardPolicy()
    net.load_state_dict(torch.load(path,weights_only=True)['model'])
    return net.eval()


def controlled_race(source, search, library, model, seed):
    """C and D have identical proposal slots and a 192-fight budget (8x12 + 4x12 + 2x24)."""
    start = time.monotonic()
    deadline = start + 27.5
    sim = get_simulator()
    rng = random.Random(seed)
    plan = schedule(search,48,seed)
    packed = [(sim.pack_side(assemble_for_sim(o)),s) for o,s in plan]
    bags,_ = extract_inventory_parts(source)
    tilings = [p for _ in range(3) if (p:=pack_bags_contiguous(bags,rng))]
    attempts = 0
    pool,seen = [],set()
    with torch.no_grad():
        while len(pool)<8 and time.monotonic()<deadline-3 and attempts<96:
            attempts += 1
            b,_ = propose(source,rng,library,model,tilings)
            if b is None:
                continue
            key = battle_key(b,library.cat)
            if key not in seen:
                seen.add(key)
                pool.append(_TrackedCand(b,key,'direct',0))
    if not pool:
        return None, {'complete':False,'fights':0,'candidates':0}
    top = pool
    best = pool[0]
    fights = 0
    latency = []
    for count,keep in ((12,4),(24,2),(48,1)):
        fights += _advance_evaluations(top,count,packed,rnd=source['round'],below_master=source['rating']<400,
                        n_threads=1,sim=sim,cat=library.cat,live_deferred=True,deadline=deadline,latency=latency)
        if any(c.eval_count!=count for c in top):
            break
        top = sorted(top,key=lambda c:(c.wins_sum,c.hp_margin_sum),reverse=True)[:keep]
        best = top[0]
    seconds = time.monotonic()-start
    return best.board, {'complete':len(pool)==8 and fights==192 and best.eval_count==48 and seconds<=28,
                        'fights':fights,'candidates':len(pool),'seconds':seconds}


def measure(job):
    state,role,arm,identity = job
    folder = OUT/'evaluation'/role/state['name'].replace(':','_')/arm
    path = folder/'result.json'
    if path.exists():
        data = read(path)
        if data['identity']!=identity:
            raise ValueError(f'incompatible evaluation {path}')
        return data
    ctx,library,pools = resources(role)
    model = policy(arm) if arm.startswith(('human-','mixed-')) else None
    builder = None
    if arm=='C' or model is not None:
        def builder(state,rng,tilings):
            return propose(state,rng,library,model,tilings)[0]
    search,_ = match_panel(state,pools['search'],'search')
    start = time.monotonic()
    source = cold_inventory(state)
    # Frozen v3 has exactly the frozen engine and its original deadline behavior.
    v3 = arm in ('A','A-live')
    with torch.no_grad():
        solved = solve_state(source,search,seed=seeded('direct-solve',state['name']),ctx=ctx,
              budget_s=28,method='v3' if v3 else 'joint',live_deferred=arm!='A',
              simulator=_native_baseline(FROZEN) if arm=='A' else None,
              return_trace=True,legacy_stamina=arm=='joint-legacy',
              proposal_builder=builder)
    winner = solved['board']
    check_gem_inventory(winner,state)
    if not validate_layout(winner['items'],load_items()).valid:
        raise ValueError('invalid online output')
    elapsed = time.monotonic()-start
    seen,boards = set(),[]
    trace = sorted(solved['trace'],key=lambda x:(x['eval_count'],x['win_rate']),reverse=True)
    for candidate in [winner]+[r['board'] for r in trace]:
        key = battle_key(candidate,library.cat)
        if key in seen:
            continue
        seen.add(key)
        check_gem_inventory(candidate,state)
        boards.append(candidate)
        if len(boards)==8:
            break
    independent = panel(state,pools['labels'],'labels',32,seeded('direct-selector',state['name']))
    confirmation = panel(state,pools['confirmation'],'confirmation',128,seeded('direct-confirm',state['name']))
    ratings = confirm(boards,independent,threads=1,live=True,untrusted=[],output=folder/'selector')
    best = max(range(len(boards)),key=lambda i:ratings[i]['win_rate'])
    final = confirm([winner,boards[best]],confirmation,threads=1,live=True,untrusted=[],output=folder/'confirm')
    data = {'identity':identity,'arm':arm,'state':state['name'],'group':state['group'],'round':state['round'],
            'online':final[0]['outcomes'],'pool':final[1]['outcomes'],'schedule':final[0]['schedule_digest'],
            'elapsed':elapsed,'shortlist':len(boards),'selected_index':best,
            'fights':solved['total_sims'],'seen':solved['unique_seen'],'origin':solved['origin'],
            'board':winner,'pool_board':boards[best],'shortlist_keys':[battle_key(b,library.cat) for b in boards],
            'selector_wins':[sum(r['outcomes']) for r in ratings]}
    if arm=='C' or model is not None:
        control,work = controlled_race(source,search,library,model,seeded('fixed-work',state['name']))
        data['fixed_work'] = work
        if control is not None:
            outcome = confirm([control],confirmation,threads=1,live=True,untrusted=[],output=folder/'fixed-confirm')
            data['fixed'] = outcome[0]['outcomes']
    atomic_json(path,data)
    return data


def contrast(results, arm, base, field, low, high):
    paired = []
    for state,arms in results.items():
        a,b = arms[arm],arms[base]
        if not low<=a['round']<=high:
            continue
        if field=='fixed' and not (a['fixed_work']['complete'] and b['fixed_work']['complete']):
            continue
        if a['schedule']!=b['schedule'] or len(a[field])!=128 or len(b[field])!=128:
            raise RuntimeError('paired panel mismatch')
        if field=='pool' and min(a['shortlist'],b['shortlist'])!=8:
            continue
        paired.append({'group':a['group'],'delta':(sum(a[field])-sum(b[field]))/128})
    report = boot_delta(paired)
    if len(paired)>1:
        report['without_largest']=(sum(r['delta'] for r in paired)-max(r['delta'] for r in paired))/(len(paired)-1)
    return report


def evaluate(role, workers=3, mixed=False):
    if role not in ('screen','development'):
        raise ValueError('unsupported role')
    rows = read(OUT/('independent-development.json' if role=='development' else 'screen.json'))
    if not rows:
        raise ValueError('no independent development inventories')
    screen = read(OUT/'screen-report.json') if role=='development' else None
    seeds = [f'human-{s}' for s in (17,29,43)]
    arms = ['A','A-live','joint-legacy','B','C'] + (seeds if screen is None else [screen['selected_seed']])
    if mixed:
        if role!='development' or not read(OUT/'development-report.json')['selfplay_eligible']:
            raise ValueError('positive human development result required')
        arms.append(screen['selected_seed'].replace('human','mixed'))
    paths = [Path(__file__), *[Path(__file__).with_name(s+'.py') for s in
             ('lns','solver','late_ops','reward_policy','reward_data','reward_train')],
             OUT/'split.json',OUT/'independent-development-meta.json',OUT/'patterns.json',FROZEN/'manifest.json',BASE/'oracle-live-final/report.json']
    version = digest([file_digest(p) for p in paths])
    jobs = []
    for r in rows:
        for arm in sorted(arms,key=lambda a:seeded('arm-order',r['name'],a)):
            checkpoint = read(OUT/arm/'complete.json')['sha256'] if arm.startswith(('human-','mixed-')) else None
            jobs.append((r,role,arm,digest([version,role,r['name'],arm,checkpoint])))
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(measure,jobs,chunksize=1):
            results.setdefault(row['state'],{})[row['arm']]=row
    comparisons = {}
    for arm in arms:
        for base in dict.fromkeys(['A','C','joint-legacy','B','A-live']):
            if arm==base:
                continue
            comparisons[arm+' vs '+base] = {field:{band:contrast(results,arm,base,field,lo,hi)
                  for band,lo,hi in [('R1-12',1,12),('R13-18',13,18),('R16-18',16,18)]}
                  for field in ('online','pool')}
    report = {'role':role,'identity':version,'counts':len(rows),'comparisons':comparisons,
              'late_latency':{a:max(x[a]['elapsed'] for x in results.values() if x[a]['round']>=13) for a in arms},
              'matched_work':{a:sum(x[a]['fights']==x['C']['fights'] for x in results.values()) for a in arms}}
    report['equal_work_vs_retrieval'] = {
        arm:{band:contrast(results,arm,'C','fixed',low,18) for band,low in [('R16-18',16),('R13-18',13)]}
        for arm in arms if arm.startswith(('human-','mixed-'))}
    if role=='screen':
        selected = max(seeds,key=lambda a:comparisons[a+' vs C']['online']['R16-18']['mean'])
        report['selected_seed']=selected
        d = comparisons[selected+' vs C']
        report['seed_beats_retrieval']=all(d[f]['R16-18']['mean']>0 for f in ('online','pool'))
    else:
        selected = screen['selected_seed']
        d = comparisons[selected+' vs A']['online']
        report['selfplay_eligible'] = all(d[b]['mean']>0 and comparisons[selected+' vs C']['online'][b]['mean']>0
                                         for b in ('R16-18','R13-18'))
        report['winrate_gates'] = {a:all(comparisons[a+' vs A']['online'][b]['mean']>=threshold
                 and comparisons[a+' vs A']['online'][b]['ci95'][0]>0 for b,threshold in [('R16-18',.03),('R13-18',.02)])
                 and comparisons[a+' vs A']['online']['R1-12']['ci95'][0]>=-.01 for a in arms if a!='A'}
        if mixed:
            other = selected.replace('human','mixed')
            report['selfplay_vs_human']={b:contrast(results,other,selected,'online',lo,hi)
                       for b,lo,hi in [('R16-18',16,18),('R13-18',13,18),('R1-12',1,12)]}
    atomic_json(OUT/(role+('-mixed' if mixed else '')+'-report.json'),report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('role',choices=['screen','development'])
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--mixed',action='store_true')
    args=p.parse_args()
    evaluate(args.role,args.workers,args.mixed)
