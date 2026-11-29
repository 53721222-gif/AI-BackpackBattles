"""Small evolutionary shopping controller. No imitation or neural updates.

Every coefficient starts unbiased and is searched by complete-game fitness.
This controller receives only the current public observation, never the shop
RNG state, future offers, the real upcoming opponent, or its battle result.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import random

from backpack_v2.semantics import D_ITEM_FEAT,get_catalog

KINDS=('buy','sell','lock','reroll','end')
ITEM_KINDS=KINDS[:3]
STATE_FIELDS=('round','wins','hearts','gold')
STATE_DIM=8
ITEM_DIM=D_ITEM_FEAT+4
GENOME_DIM=len(KINDS)*STATE_DIM+len(ITEM_KINDS)*ITEM_DIM


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Genome:
    coefficients: tuple

    def __post_init__(self):
        if len(self.coefficients)!=GENOME_DIM or not all(math.isfinite(x) for x in self.coefficients):
            raise ValueError('Invalid evolutionary controller parameters')

    @property
    def identifier(self):return fingerprint(self.coefficients)[:20]

    @classmethod
    def random(cls,rng):
        values=[rng.gauss(0,.35) for _ in range(GENOME_DIM)]
        for kind in range(len(KINDS)):
            values[kind*STATE_DIM]=rng.gauss(0,1.5)
        return cls(tuple(values))

    def offspring(self,other,rng,*,mutation_rate=.12,mutation_sigma=.4):
        values=[a if rng.random()<.5 else b for a,b in zip(self.coefficients,other.coefficients)]
        touched=[]
        for i in range(len(values)):
            if rng.random()<mutation_rate:
                values[i]+=rng.gauss(0,mutation_sigma);touched.append(i)
        # Spend a fixed part of variation on the small public-state block,
        # rather than letting the larger metadata block drown it out.
        for _ in range(4):
            i=rng.randrange(len(KINDS)*STATE_DIM);values[i]+=rng.gauss(0,mutation_sigma)
        if not touched:
            i=rng.randrange(len(values));values[i]+=rng.gauss(0,mutation_sigma)
        return Genome(tuple(values))

    def to_record(self):return dict(identifier=self.identifier,coefficients=list(self.coefficients))

    @classmethod
    def from_record(cls,row):
        genome=cls(tuple(row['coefficients']))
        if row.get('identifier',genome.identifier)!=genome.identifier:raise ValueError('Genome checksum mismatch')
        return genome


def legal_actions(obs):
    if obs['terminated'] or obs['phase']!='shop':raise ValueError('Shopping is closed')
    actions=[dict(type='end')]
    for i,offer in enumerate(obs['offers']):
        if offer and offer['price']<=obs['gold']:actions.append(dict(type='buy',slot=i))
        if offer and not obs['special_shop']:
            actions.append(dict(type='lock',slot=i,locked=not offer['locked']))
    for location in ('items','storage'):
        actions.extend(dict(type='sell',location=location,index=i) for i in range(len(obs['inventory'].get(location,[]))))
    if obs['gold']>=obs['reroll_cost']:actions.append(dict(type='reroll'))
    return actions


def state_features(obs,step,max_actions):
    if obs.get('policy_scalar_schema')!=list(STATE_FIELDS):raise ValueError('Required buying-state schema changed')
    r,w,h,g=(float(obs[k]) for k in STATE_FIELDS)
    if obs['policy_scalars']!=[obs[k] for k in STATE_FIELDS]:raise ValueError('Buying scalars are stale')
    active=len(obs['inventory']['items']);stored=len(obs['inventory'].get('storage',[]))
    return (1.,r/18,w/10,h/5,g/(20+g),step/max_actions,active/64,stored/(1+active+stored))


def item_features(obs,action):
    if action['type']=='sell':
        entry=obs['inventory'][action['location']][action['index']]
        price=get_catalog().spec_of(entry['id']).feat[12]*20
        sale=locked=False
    else:
        offer=obs['offers'][action['slot']];entry=dict(id=offer['item'])
        price=offer['price'];sale=offer['sale'];locked=offer['locked']
    counts=Counter(e['id'] for f in ('items','storage') for e in obs['inventory'].get(f,[]))
    return tuple(float(x) for x in get_catalog().spec_of(entry['id']).feat)+(
        float(price)/(1+obs['gold']),counts[entry['id']]/10,float(sale),float(locked))


def draw(scores,rng):
    # Hierarchical sampling keeps the number of sellable items from implicitly
    # multiplying the probability of selling versus buying or ending the turn.
    peak=max(scores);weights=[math.exp(max(-40,s-peak)) for s in scores]
    value=rng.random()*sum(weights);acc=0.
    for i,w in enumerate(weights):
        acc+=w
        if value<acc:return i
    return len(scores)-1


class EvolutionPolicy:
    def __init__(self,genome):self.genome=genome

    def choose(self,obs,*,rng,step,max_actions):
        groups=defaultdict(list)
        for action in legal_actions(obs):groups[action['type']].append(action)
        state=state_features(obs,step,max_actions);genes=self.genome.coefficients
        kinds=[kind for kind in KINDS if groups[kind]]
        scores=[]
        for kind in kinds:
            off=KINDS.index(kind)*STATE_DIM
            scores.append(sum(a*b for a,b in zip(genes[off:off+STATE_DIM],state)))
        kind=kinds[draw(scores,rng)];choices=groups[kind]
        if kind not in ITEM_KINDS:return choices[0]
        off=len(KINDS)*STATE_DIM+ITEM_KINDS.index(kind)*ITEM_DIM
        vector=genes[off:off+ITEM_DIM]
        scores=[sum(a*b for a,b in zip(vector,item_features(obs,action))) for action in choices]
        return choices[draw(scores,rng)]


def load_archived_buyer(path,*,run_seed,mode='portfolio'):
    """Choose a complete-game controller before seeing that game's future."""
    from pathlib import Path
    row=json.loads(Path(path).read_text())
    if row.get('objective')!='actual_total_wins':raise ValueError('Archive has the wrong optimization objective')
    if mode=='champion':genome=Genome.from_record(row['champion'])
    elif mode=='portfolio':
        if not row['cells']:raise ValueError('Empty diversity archive')
        cells=sorted(row['cells'],key=lambda e:tuple(e['niche']))
        genome=Genome.from_record(random.Random(fingerprint(['archive-choice',run_seed])).choice(cells)['genome'])
    else:raise ValueError('Unknown archive deployment mode')
    return EvolutionPolicy(genome)


