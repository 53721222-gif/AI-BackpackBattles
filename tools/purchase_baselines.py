"""Offline controls only; never used as evolutionary parents or deployment."""
from collections import defaultdict
from backpack_v2.purchase_policy import legal_actions


class UniformPolicy:
    def choose(self,obs,*,rng,step,max_actions):
        groups=defaultdict(list)
        for action in legal_actions(obs):groups[action['type']].append(action)
        return rng.choice(groups[rng.choice(sorted(groups))])


class BuyFourBaseline:
    """Uniformly buy up to four affordable offers, with no item preferences."""
    def choose(self,obs,*,rng,step,max_actions):
        affordable=[a for a in legal_actions(obs) if a['type']=='buy']
        if step<4 and affordable:return rng.choice(affordable)
        return dict(type='end')
