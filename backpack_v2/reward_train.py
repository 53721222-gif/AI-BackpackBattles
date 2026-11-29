"""Paired REINFORCE on eight independently generated layouts per inventory."""
import argparse
import json
import random
from pathlib import Path

import torch

from backpack_ai.budget import schedule
from backpack_ai.joint_benchmark import seeded
from backpack_ai.joint_data import file_digest, match_panel
from backpack_ai.provenance import atomic_json, digest
from backpack_v2.board_ops import extract_inventory_parts, pack_bags_contiguous
from backpack_v2.gems import battle_key, check_gem_inventory, prepare_gem_pool
from backpack_v2.late_experiment import checked_read, confirm
from backpack_v2.reward_data import BASE, FROZEN, OUT, prepare
from backpack_v2.reward_policy import Library, RewardPolicy, cold_inventory, mine, propose


def read(path):
    return json.loads(path.read_text())


def index_bank():
    manifest = prepare()
    target = OUT/'patterns.json'
    inputs = {'bank':manifest['files']['bank.json'],'extractor':file_digest(Path(__file__).with_name('reward_policy.py'))}
    if target.exists() and read(OUT/'patterns-meta.json')['inputs']==inputs:
        if file_digest(target)!=read(OUT/'patterns-meta.json')['checksum']:
            raise ValueError('corrupted relation library')
        return
    rows = mine(read(OUT/'bank.json'))
    atomic_json(target, rows)
    atomic_json(OUT/'patterns-meta.json',{'inputs':inputs,'checksum':file_digest(target),'count':len(rows)})


def baselines():
    result = {}
    with (BASE/'campaign/train-2000.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            ref = next(c for c in row['candidates'] if c['origin']=='v3')
            result[row['state']['name']] = {**row['state'],**{k:ref[k] for k in ('items','storage','gem_pool')}}
    return result


def train(seed, mixed=False):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = RewardPolicy()
    optimizer = torch.optim.Adam(model.parameters(),lr=0.002)
    rows = read(OUT/'train.json')
    refs = baselines()
    pool = checked_read(FROZEN,'labels-train.json')
    library = Library(read(OUT/'patterns.json'))
    oracle = read(BASE/'oracle-live-final/report.json')
    if not oracle['passed']:
        raise RuntimeError('directed oracle gate failed')
    from native_sim.sim import get_simulator
    if oracle['library'] != file_digest(Path(get_simulator().lib._name)):
        raise ValueError('simulation library differs from oracle audit')
    tag = ('mixed' if mixed else 'human')+'-'+str(seed)
    folder = OUT/tag
    folder.mkdir(parents=True,exist_ok=True)
    checkpoint = folder/'policy.pt'
    identity = digest([seed,mixed,file_digest(OUT/'split.json'),file_digest(OUT/'patterns.json'),
                       file_digest(Path(__file__)),file_digest(Path(__file__).with_name('reward_policy.py')),oracle['library'],file_digest(BASE/'campaign/train-2000.jsonl')])
    start = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint,weights_only=True)
        if saved['identity']!=identity:
            raise ValueError('incompatible training checkpoint')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        start = saved['step']
    for step in range(start,2*len(rows)):
        epoch, offset = divmod(step,len(rows))
        order = sorted(rows,key=lambda r:seeded('train-order',epoch,r['name']))
        state = order[offset]
        rng = random.Random(seeded(seed,step,state['name']))
        base = refs[state['name']]
        check_gem_inventory(base,state)
        plan_seed = seeded('reward-panel',epoch,state['name'])
        human,_ = match_panel(state,pool,'labels')
        plan = schedule(human,32,plan_seed)
        if mixed:
            # 32/5 = 6.4 frozen opponents per step, exactly 20% across each five updates.
            count = (32*(step+1))//5 - (32*step)//5
            opponents = [refs[r['name']] for r in rows if r['round']==state['round']
                         and r['group']!=state['group'] and r['run']!=state['run']]
            old = schedule(opponents,count,plan_seed)
            plan[:count] = old
        source = cold_inventory(state)
        bags,_ = extract_inventory_parts(source)
        tilings = [p for _ in range(3) if (p:=pack_bags_contiguous(bags,rng)) is not None]
        boards, log_probs, seen = [],[],set()
        for _ in range(192):
            board,logs = propose(source,rng,library,model,tilings)
            if board is None:
                continue
            key = battle_key(board,library.cat)
            if key in seen:
                continue
            seen.add(key)
            boards.append(board)
            log_probs.append(torch.stack(logs).sum())
            if len(boards)==8:
                break
        if len(boards)!=8:
            raise RuntimeError(f'{state["name"]}: only {len(boards)} unique valid proposals')
        results = confirm([base,*boards],plan,threads=3,live=True,untrusted=[],output=folder/'oracle'/str(step))
        target = torch.tensor([r['win_rate']-results[0]['win_rate'] for r in results[1:]])
        loss = -(torch.stack(log_probs)*target).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        atomic_json(folder/'steps'/f'{step:04}.json',{'step':step,'name':state['name'],'round':state['round'],
                    'schedule':[(o['name'],s) for o,s in plan],'outcomes':[r['outcomes'] for r in results],
                    'layouts':[battle_key(b,library.cat) for b in [base,*boards]],'loss':loss.item()})
        tmp = checkpoint.with_suffix('.tmp')
        torch.save({'identity':identity,'step':step+1,'model':model.state_dict(),'optimizer':optimizer.state_dict()},tmp)
        tmp.replace(checkpoint)
        if (step+1)%20==0:
            print(f'{tag} {step+1}/{2*len(rows)}',flush=True)
    atomic_json(folder/'complete.json',{'steps':2*len(rows),'seed':seed,'mixed':mixed,'sha256':file_digest(checkpoint)})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=(17,29,43))
    parser.add_argument('--mixed',action='store_true')
    args = parser.parse_args()
    if args.seed is None:
        index_bank()
    else:
        if args.mixed and not read(OUT/'development-report.json')['selfplay_eligible']:
            parser.error('mixed training requires positive human development result')
        train(args.seed,args.mixed)
