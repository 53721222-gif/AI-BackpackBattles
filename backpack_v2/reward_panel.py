"""Check whether matchup-stratified racing improves ranking at identical fight counts."""
from collections import Counter
from functools import lru_cache
import json
import math

import numpy as np
import torch
from torch import nn

from backpack_ai.joint_benchmark import boot_delta, seeded
from backpack_ai.provenance import atomic_json
from backpack_v2.late_experiment import checked_read
from backpack_v2.reward_data import BASE, FROZEN, OUT
from backpack_v2.semantics import get_catalog


def features(board):
    cat = get_catalog()
    vec = np.zeros(cat.n_items+11,np.float32)
    for e in board['items']+board.get('storage',[]):
        vec[cat.spec_of(e['id']).idx] += 1
        for g in e.get('gems',[]):
            if isinstance(g,str):
                vec[cat.spec_of(g).idx] += 1
    vec[:cat.n_items] = np.log1p(vec[:cat.n_items])
    characters = ('Ranger','Berserker','Reaper','Pyromancer','Mage','Adventurer','Engineer')
    if board['character'] in characters:
        vec[cat.n_items+characters.index(board['character'])]=1
    vec[-4:] = (board['round']/18, board.get('health_override',200)/350,
                board.get('snapshot_stamina',5)/10, min(2.,board.get('rating',450)/500))
    return vec


class MatchupNet(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(n,48),nn.SiLU(),nn.Linear(48,24))
        self.predict = nn.Sequential(nn.Linear(72,32),nn.SiLU(),nn.Linear(32,2))

    def forward(self,x,y):
        a,b = self.encode(x),self.encode(y)
        return self.predict(torch.cat((a,b,a*b),dim=-1))


def train():
    torch.manual_seed(741)
    rng = np.random.default_rng(741)
    pool = checked_read(FROZEN,'labels-train.json')
    opp_id = {o['name']:i for i,o in enumerate(pool)}
    y = torch.from_numpy(np.stack([features(o) for o in pool]))
    xs, rows, signals = [],[],[]
    with (BASE/'campaign/train-2000.jsonl').open() as stream:
        for i,line in enumerate(stream):
            r = json.loads(line)
            base = next(c for c in r['candidates'] if c['origin']=='v3')
            xs.append(features({**r['state'],**base}))
            wins = np.array(base['outcomes'][:32],np.float32)
            # No promoted-only candidates or selection-dependent later fights in this target.
            comparisons = [c['outcomes'][:32] for c in r['candidates'] if c['origin'] not in ('v3','human')]
            if not comparisons:
                continue
            flip = np.mean(np.abs(wins-np.array(comparisons)),axis=0)
            rows.extend((i,opp_id[name]) for name,seed in r['schedule'][:32])
            signals.extend(zip(wins,flip))
    x = torch.from_numpy(np.stack(xs))
    indices = np.array(rows)
    target = torch.from_numpy(np.array(signals,np.float32))
    net = MatchupNet(x.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02)
    for _ in range(10):
        for ix in np.array_split(rng.permutation(len(indices)),math.ceil(len(indices)/512)):
            pair = indices[ix]
            pred = net(x[pair[:,0]],y[pair[:,1]])
            loss = nn.functional.binary_cross_entropy_with_logits(pred,target[ix])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


def estimate(outcomes,eligible,pred,n,rng,mode):
    if mode=='uniform':
        return outcomes[:,rng.choice(eligible,n,replace=False)].mean(1)
    # Known stratum population weights target the original human opponent distribution.
    # Allocate extra fights where candidate win/loss differences have higher variance.
    sort_col = 0 if mode=='win-strata' else 1
    groups = np.array_split(eligible[np.argsort(pred[eligible,sort_col],kind='stable')],4)
    counts = np.ones(4,dtype=int)
    weights = np.array([len(g)*np.sqrt(.02+pred[g,1].mean()) for g in groups])
    for _ in range(n-4):
        idx = np.argmax([w*w/(k*(k+1)) if k<len(g) else -1 for g,k,w in zip(groups,counts,weights)])
        counts[idx] += 1
    return sum(len(g)/len(eligible)*outcomes[:,rng.choice(g,nc,replace=False)].mean(1)
               for g,nc in zip(groups,counts))


def run():
    torch.set_num_threads(1)
    net = train()
    pool = {o['name']:features(o) for o in checked_read(FROZEN,'confirmation-validation.json')}
    rows = []
    for line in (BASE/'campaign/labels-validation/labels.jsonl').open():
        record = json.loads(line)
        st,cs = record['state'],record['candidates']
        base = next(c for c in cs if c['origin']=='v3')
        # Exclude the human reference, explicit teacher and deliberately weak label.
        options = [c for c in cs if c['origin'] not in ('human','teacher','hard_negative')]
        assert all(c['eval_count']==128 for c in options)
        outcomes = np.array([c['outcomes'] for c in options])
        ids = np.array([o for o,_ in record['schedule']])
        opponents = torch.from_numpy(np.stack([pool[k] for k in ids]))
        with torch.no_grad():
            x = torch.from_numpy(features({**st,**base})).expand(len(ids),-1)
            pred = net(x,opponents).sigmoid().numpy()
        sums = Counter()
        for split in range(16):
            rng = np.random.default_rng(seeded('panel-fold',split,st['name']))
            groups = rng.permutation(np.unique(ids))
            left = np.isin(ids,groups[::2])
            for selector in (left,~left):
                available,hold = np.flatnonzero(selector),np.flatnonzero(~selector)
                actual = outcomes[:,hold].mean(1)
                for n in (8,20):
                    for mode in ('uniform','win-strata','flip-strata'):
                        scores = estimate(outcomes,available,pred,n,rng,mode)
                        sums[f'{n}:{mode}'] += actual[np.argmax(scores)]/32
        rows.append({'name':st['name'],'group':st['group'],'round':st['round'],'scores':dict(sums)})
    report = {}
    for lo,hi in ((1,12),(13,18),(16,18)):
        subset = [r for r in rows if lo<=r['round']<=hi]
        report[f'R{lo}-{hi}'] = {
            f'{n}:{mode}':boot_delta([{'group':r['group'],'delta':r['scores'][f'{n}:{mode}']-
                              r['scores'][f'{n}:uniform']} for r in subset])
            for n in (8,20) for mode in ('win-strata','flip-strata')}
    atomic_json(OUT/'panel-diagnostic'/ 'rows.json',rows)
    atomic_json(OUT/'panel-diagnostic'/ 'report.json',report)
    print(json.dumps(report))


if __name__=='__main__':
    run()
