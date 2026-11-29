"""Original rank boundaries; never relabel high-rated boards as an easier pool."""
from collections import defaultdict
from functools import lru_cache
import math
from backpack_v2.shop_catalog import ROOT,constant
from backpack_v2.purchase_pool import OpponentRepository,seed_for


@lru_cache(maxsize=1)
def boundaries():return tuple(constant((ROOT/'oracle/Core/Game.gd').read_text(),'leagueThresholds')[:5])


def tier_of(rating):
    rating=float(rating)
    if not math.isfinite(rating) or rating<0:raise ValueError('Invalid ranked opponent rating')
    return min(5,sum(rating>=value for value in boundaries()))


def role_of(group):
    bucket=seed_for('stage3.2-whole-game-v1',group)%10
    return 'search' if bucket<5 else 'fitness' if bucket<8 else 'confirmation'


def distribution(boards):
    rows=defaultdict(list)
    for board in boards:rows[(tier_of(board['rating']),role_of(board['group']),int(board['round']))].append(float(board['rating']))
    return {str(tier):{role:{str(rnd):dict(count=len(values:=rows[(tier,role,rnd)]),mean_rating=sum(values)/len(values) if values else None)
            for rnd in range(1,19)} for role in ('search','fitness','confirmation')} for tier in range(1,6)}


def repository(boards,tier):
    if tier not in range(1,6):raise ValueError('Ranked tier must be 1..5')
    selected=[b for b in boards if tier_of(b['rating'])==tier]
    # Constructor rejects missing round/role coverage. No cross-tier fallback.
    return OpponentRepository(selected)
