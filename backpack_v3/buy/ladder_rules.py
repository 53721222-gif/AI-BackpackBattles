"""Ranked scoring and matchmaking against an offline bank of recorded runs."""

from __future__ import annotations

from bisect import bisect_right
from math import isclose
from collections import Counter
from typing import Dict, Sequence, Tuple

from backpack_ai.snapshots import CLASS_NAMES

BORDERS: Tuple[int, ...] = (0, 50, 120, 200, 300, 400, 480, 550, 850)


def league_of(rating: float) -> int:
    return min(7, max(0, bisect_right(BORDERS, rating) - 1))


def rating_change(
    start_rating: float,
    wins: int,
    losses: int,
    hearts: int,
    survival: bool,
    perfect10: bool,
    *,
    bonus: bool = True,
) -> float:
    """Exact official Game.gd ranked rating delta."""
    if not (
        0.0 <= start_rating <= 849.5 and 0 <= hearts <= 5 and 0 <= wins + losses <= 18
    ):
        raise ValueError((start_rating, wins, losses, hearts))
    points = 2.0 * wins - losses * (0.5 if hearts > 0 else 1.0)
    if survival:
        extra = (3.75 if perfect10 else 0.0) + (
            12.0 if losses == 0 else (7.0 if hearts > 0 else 0.0)
        )
        points += extra * (0.6 if start_rating >= 400.0 else 1.0)
    else:
        points += 7.5 if losses == 0 else (5.0 if hearts > 0 else 0.0)
    d = (start_rating + points) * 0.96 - start_rating
    y = start_rating + 0.63 * d * (0.6 if d < 0.0 else 1.0)
    idx = league_of(y)
    if bonus and idx > league_of(start_rating):
        y += 0.1 * (BORDERS[idx + 1] - BORDERS[idx])
    return min(849.5, max(0.0, y)) - start_rating


def episode_rating_deltas(
    start_rating: float,
    round_results: Sequence[bool],
    *,
    bonus: bool = True,
) -> Dict[str, float]:
    """Compute exact net rating under:
    - 'continue_all': always enter survival at 10 wins (standard 18-round play)
    - 'stop_at_10': always cash out upon reaching 10 wins
    - 'oracle_10': counterfactual best of stop vs continue (upper bound diagnostic)
    """
    w, l, h = 0, 0, 5
    reached_10 = False
    stop_delta: float | None = None
    perfect10 = False
    survival = False

    for rnd, won in enumerate(round_results, start=1):
        if won:
            w += 1
        else:
            l += 1
            h -= 1
        if h == 0:
            break
        if w == 10 and not reached_10:
            reached_10 = True
            perfect10 = l == 0
            stop_delta = rating_change(
                start_rating, w, l, h, False, perfect10, bonus=bonus
            )
            survival = True
            h = min(5, h + 1)
        if rnd == 18:
            break
        if rnd == 7 and h > 0:
            h = min(5, h + 1)

    cont_delta = rating_change(start_rating, w, l, h, survival, perfect10, bonus=bonus)
    if stop_delta is None:
        stop_delta = cont_delta
    return {
        "continue_all": float(cont_delta),
        "stop_at_10": float(stop_delta),
        "oracle_10": float(max(cont_delta, stop_delta)),
        "reached_10": float(reached_10),
        "survived_18": float(len(round_results) == 18 and h > 0),
    }


def match_score(opp, rating, target, counts=None, recent=(), encounters=None):
    """RunDatabase.gd sortOpponents, before independent tie-breaking noise."""
    wins = opp["prior_wins"]
    diff = wins - target
    score = max(10 * diff, -5 * diff) + 1000 * (wins == 10)
    if opp["rating"] == -1000:
        score += 1000
    else:
        gap = abs(rating - opp["rating"])
        score += min(1, gap / 1000) + 12 * (gap > 150)
    if counts is not None:
        cls = opp["character"]
        n = counts[cls]
        score += 0.1 * ((n == max(counts.values())) - (n == min(counts.values())))
        if recent and recent[-1] == cls:
            score += 0.2
            if len(recent) >= 2 and recent[-2] == cls:
                score += 22
    age = (encounters or {}).get(opp.get("opponent_name_key"), 999)
    if age <= 12:
        score += (1100 if age < 5 else 131) + 12 - age
    elif age <= 22:
        score += 0.2
    elif age <= 32:
        score += 0.1
    return score


class AuthenticMatchmaker:
    """Sample a cache of runs before filtering by round for complete banks."""

    def __init__(self, bank, *, cache_size=500):
        self.cache_size = cache_size
        self.by_round = {}
        self.complete = getattr(bank, "complete_runs", False)
        for tiers in bank.opps.values():
            for rnd, boards in tiers.items():
                dst = self.by_round.setdefault(int(rnd), {})
                for b in boards:
                    dst[b["run"]] = b
        self.keys = tuple(self.by_round.get(1, {}))
        self.pools = {rnd: list(rows.values()) for rnd, rows in self.by_round.items()}

    def sample_matched(
        self,
        *,
        cur_rating,
        round_num,
        player_wins,
        k,
        rng,
        recent_classes=None,
        recent_names=None,
        strict_min_rating=None,
        cache_keys=None,
    ):
        rec = recent_classes or ()
        counts = Counter(dict.fromkeys(CLASS_NAMES, 0))
        counts.update(rec)
        names = recent_names or ()
        ages = {name: len(names) - i for i, name in enumerate(names)}
        pool = self.pools.get(round_num)
        if not pool:
            raise ValueError(f"No opponents for round {round_num}")
        out = []
        for _ in range(k):
            if self.complete:
                keys = (
                    cache_keys
                    if cache_keys is not None
                    else rng.sample(self.keys, min(self.cache_size, len(self.keys)))
                )
                lookup = self.by_round[round_num]
                candidates = [lookup[key] for key in keys if key in lookup]
            else:
                candidates = rng.sample(pool, min(self.cache_size, len(pool)))
            if strict_min_rating is not None:
                candidates = [o for o in candidates if o["rating"] >= strict_min_rating]
            if not candidates:
                raise ValueError(f"No eligible opponents for round {round_num}")
            inspect = rng.random() < 0.8
            target = max(0, player_wins - int(cur_rating < 400 and rng.random() < 0.5))

            def score(o):
                return (
                    match_score(
                        o, cur_rating, target, counts if inspect else None, rec, ages
                    )
                    + rng.random() * 0.05
                )

            out.append(min(candidates, key=score))
        return out


def _self_test() -> None:
    assert isclose(rating_change(400.0, 10, 4, 2, False, False), 3.8304, abs_tol=1e-6)
    assert isclose(rating_change(400.0, 0, 5, 0, False, False), -7.8624, abs_tol=1e-6)
    assert isclose(
        rating_change(399.0, 10, 4, 2, False, False), 3.8556 + 8.0, abs_tol=1e-6
    )
    d1 = episode_rating_deltas(400.0, [False] * 5)
    assert isclose(d1["continue_all"], -7.8624, abs_tol=1e-6)
    d2 = episode_rating_deltas(400.0, [True] * 10 + [False] * 5)
    assert d2["stop_at_10"] > d2["continue_all"]
    print("ladder_rules self-test PASSED!")


if __name__ == "__main__":
    _self_test()
