"""Native-combat smoke of real early exits, without a purchasing policy.

This checks lifecycle wiring only. It is not a strength benchmark or full shop
parity test. Historical opponents come exclusively from the frozen train pool.
"""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backpack_v2.shop_env import ShopEnv


def main():
    pool_path = ROOT / 'output/backpack_v2/late119b/frozen/search-train.json'
    pool = json.loads(pool_path.read_text())
    by_round = {r: [s for s in pool if s['round'] == r] for r in range(1, 19)}
    runs = []
    for seed in range(8):
        env = ShopEnv(seed=seed)
        while not env.progress.terminated:
            rnd = env.progress.round
            opponents = by_round[rnd]
            opponent = opponents[(seed * 37 + rnd * 13) % len(opponents)]
            env.end_shop()
            env.fight_against(opponent, seed=17000 + seed * 100 + rnd)
        assert len(env.combat_log) == env.progress.rounds_played
        assert env.progress.hearts == 0 or env.progress.rounds_played == 18
        assert sum(env.rewards) == env.score() == env.progress.wins
        for action in (env.end_shop, env.reroll):
            try:
                action()
            except ValueError:
                pass
            else:
                raise AssertionError('Action accepted after terminal')
        runs.append(dict(seed=seed,
                         driver='no purchases; real native combat lifecycle smoke, not buying-policy evaluation',
                         progress=env.progress.observation(), score=env.score(), rewards=env.rewards,
                         combats=env.combat_log, ledger=env.ledger))
    report = dict(runs=runs, count=len(runs), actual_fights=sum(len(r['combats']) for r in runs),
                  termination_rounds=dict(Counter(r['progress']['round'] for r in runs)),
                  live_deferred=True, purchase_policy_evaluation=False)
    target = ROOT / 'output/backpack_v2/stage3_1/native-lifecycle-smoke.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'runs'}))


if __name__ == '__main__':
    main()
