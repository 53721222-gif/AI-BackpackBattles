"""Bronze train/monitor partitions and explicit, non-automatic curriculum gates."""
from dataclasses import dataclass,asdict
import json
from pathlib import Path
from backpack_v2.ranked_pool import repository
from backpack_v2.purchase_pool import seed_for
ROOT=Path(__file__).resolve().parents[1]
POOL=ROOT/'output/backpack_v2/stage3_2c_1/ranked-pools'


def bronze_repository(role):
    if role not in ('training','monitor','confirmation'):raise ValueError('Unknown buying split')
    repo=repository(json.loads((POOL/'tier-1.json').read_text()),1)
    if role!='confirmation':
        selected={g for g in repo.groups['fitness'] if (seed_for('ppo-actual-split-v1',g)%5==0)==(role=='monitor')}
        for rnd in range(1,19):
            repo.human['fitness'][rnd]=[o for o in repo.human['fitness'][rnd] if o.group in selected]
            if not repo.human['fitness'][rnd]:raise ValueError('Missing independent PPO train/monitor round')
        repo.groups['fitness']=selected
    return repo


def scenarios(seeds,role='training',panel_size=4):
    repo=bronze_repository(role)
    return repo.scenarios(seeds,purpose='confirmation' if role=='confirmation' else 'fitness',panel_size=panel_size,history_fraction=0)


@dataclass(frozen=True)
class Curriculum:
    tier: int = 1
    silver_mix: tuple = (.8,.1,.1) # current tier / Bronze / completed historical AI
    minimum_confirmation: int = 24
    bronze_mean_wins: float = 8.
    bronze_clear_rate: float = .25
    bronze_r12_rate: float = .5
    silver_feedback_mean_wins: float = 13.
    automatic_promotion: bool = False
    placement_feedback_enabled: bool = False
    def bronze_eligible(self,metrics):
        return metrics['n']>=self.minimum_confirmation and metrics['mean_wins']>=self.bronze_mean_wins and metrics['clear10']/metrics['n']>=self.bronze_clear_rate and metrics['r12']/metrics['n']>=self.bronze_r12_rate and metrics['paired_vs_random_ci95'][0]>0
    def placement_feedback_eligible(self,metrics,*,user_approved=False):
        return user_approved and self.tier>=2 and metrics['n']>=self.minimum_confirmation and metrics['mean_wins']>=self.silver_feedback_mean_wins
    def record(self):return asdict(self)
