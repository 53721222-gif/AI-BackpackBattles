"""Absorbing, finite-lives arena rules. No shopping or combat strength assumptions."""
from dataclasses import dataclass,asdict
import math


@dataclass(frozen=True)
class RunRules:
    initial_hearts: int = 5
    max_hearts: int = 5
    subclass_round: int = 8
    survival_wins: int = 10
    max_rounds: int = 18
    clear_bonus: float = 0.0

    def __post_init__(self):
        if (self.initial_hearts,self.max_hearts,self.subclass_round,self.survival_wins,self.max_rounds)!=(5,5,8,10,18):
            raise ValueError('Only the real five-heart18-round arena profile is supported')
        if not math.isfinite(self.clear_bonus) or not 0<=self.clear_bonus<=.05:
            raise ValueError('Optional once-only10-win bonus must be in [0,.05]')


@dataclass(frozen=True)
class RunProgress:
    round: int = 1
    wins: int = 0
    losses: int = 0
    hearts: int = 5
    gold: int = 0
    survival: bool = False
    subclass_heart_granted: bool = False
    survival_heart_granted: bool = False
    terminated: bool = False
    termination_reason: str | None = None
    rounds_played: int = 0

    def observation(self):
        # These fields are mandatory buying-policy inputs, even with no network.
        return asdict(self)


def terminal_score(progress,rules=RunRules()):
    """Undiscounted total real wins; no gold, hearts or longevity surrogate."""
    return float(progress.wins)+rules.clear_bonus*int(progress.wins>=rules.survival_wins)


def settle_battle(progress,won,*,rules=RunRules()):
    """Apply a single completed battle; early death is absorbing before round8 heal."""
    if progress.terminated:raise ValueError('Run already ended; no more battles or income')
    if type(won) is not bool:raise ValueError('won must be an explicit completed win/loss boolean')
    if not 1<=progress.round<=rules.max_rounds:raise ValueError('Invalid active round')
    if not 0<progress.hearts<=rules.max_hearts:raise ValueError('Invalid active heart count')
    if progress.wins+progress.losses!=progress.round-1:raise ValueError('Inconsistent cumulative record')
    values=asdict(progress);events=[];old_score=terminal_score(progress,rules)
    values['rounds_played']=progress.round
    if won:values['wins']+=1;events.append('win')
    else:values['losses']+=1;values['hearts']-=1;events.append('heart_lost')
    if values['hearts']==0:
        values.update(terminated=True,termination_reason='zero_hearts')
        result=RunProgress(**values)
        return result,terminal_score(result,rules)-old_score,events+['run_ended']
    if values['wins']>=rules.survival_wins and not values['survival_heart_granted']:
        values['survival']=True;values['survival_heart_granted']=True
        values['hearts']=min(rules.max_hearts,values['hearts']+1)
        events.append('survival_entered')
    if progress.round==rules.max_rounds:
        values.update(terminated=True,termination_reason='round_limit')
        result=RunProgress(**values)
        return result,terminal_score(result,rules)-old_score,events+['run_ended']
    values['round']+=1
    if values['round']==rules.subclass_round and not values['subclass_heart_granted']:
        values['hearts']=min(rules.max_hearts,values['hearts']+1)
        values['subclass_heart_granted']=True;events.append('subclass_round_heart')
    result=RunProgress(**values)
    return result,terminal_score(result,rules)-old_score,events
