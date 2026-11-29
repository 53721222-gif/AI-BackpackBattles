"""Silver whole-game partitions and balanced, result-independent initial states."""
from dataclasses import dataclass
from functools import lru_cache
import json
import random
from backpack_v2.buy_ppo_data import POOL
from backpack_v2.ranked_pool import repository
from backpack_v2.purchase_pool import Scenario, seed_for
from backpack_v2.live_shop_v5 import SUPPORTED_LOADOUTS


@dataclass(frozen=True)
class LoadoutScenario(Scenario):
    loadout: int = 0

    def to_record(self):
        return dict(super().to_record(), loadout=self.loadout)


@lru_cache(maxsize=3)
def silver_repository(role):
    if role not in ('training', 'monitor', 'confirmation'):
        raise ValueError('Unknown buying split')
    repo = repository(json.loads((POOL / 'tier-2.json').read_text()), 2)
    if role != 'confirmation':
        selected = {g for g in repo.groups['fitness']
                    if (seed_for('ppo-actual-split-v1', g) % 5 == 0) == (role == 'monitor')}
        for rnd in range(1, 19):
            repo.human['fitness'][rnd] = [o for o in repo.human['fitness'][rnd] if o.group in selected]
            if not repo.human['fitness'][rnd]:
                raise ValueError('Missing independent Silver train/monitor round')
        repo.groups['fitness'] = selected
    return repo


def scenarios(seeds, role='training', panel_size=4, loadouts=None):
    seeds = list(seeds)
    if loadouts is None:
        loadouts = [random.Random(seed_for('v5-initial-state', s)).choice(SUPPORTED_LOADOUTS) for s in seeds]
    if len(loadouts) != len(seeds) or any(n not in SUPPORTED_LOADOUTS for n in loadouts):
        raise ValueError('Unsupported/mismatched initial-state plan')
    cases = silver_repository(role).scenarios(seeds, purpose='confirmation' if role == 'confirmation' else 'fitness',
                                            panel_size=panel_size, history_fraction=0)
    return tuple(LoadoutScenario(s.seed, s.actual, s.search, n) for s, n in zip(cases, loadouts))


def balanced_loadouts(count, namespace):
    if count % len(SUPPORTED_LOADOUTS):
        raise ValueError('Balanced evaluation requires complete initial-state blocks')
    result = list(SUPPORTED_LOADOUTS) * (count // len(SUPPORTED_LOADOUTS))
    random.Random(seed_for('v5-balanced-evaluation', namespace)).shuffle(result)
    return result
