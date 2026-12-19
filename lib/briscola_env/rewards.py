"""Terminal reward for one finished game; the only reward the learner sees.

reward = outcome + POINTS_WEIGHT * own_points / 120

``outcome`` is rank-based and zero-sum in [-1, 1]. With 2 players it is win +1, draw 0, loss -1.
With n players the best score gets +1 and the worst -1, evenly spaced in between, and tied seats
share the average of the positions they occupy. ``mode="winner"`` instead gives the single top
score +1 (split on ties) and everyone else 0 - sparser, and ignores second place.
"""

from __future__ import annotations

from typing import Sequence

TOTAL_POINTS = 120
POINTS_WEIGHT = 0.25


def outcomes(scores: Sequence[int], mode: str = "rank") -> list[float]:
    n = len(scores)
    if mode == "winner":
        top = max(scores)
        k = sum(1 for s in scores if s == top)
        return [1 / k if s == top else 0.0 for s in scores]
    if mode != "rank":
        raise ValueError(f"unknown mode: {mode}")
    order = sorted(scores, reverse=True)
    result = []
    for s in scores:
        first = order.index(s)
        tied = order.count(s)
        avg_pos = first + (tied - 1) / 2
        result.append(1 - 2 * avg_pos / (n - 1))
    return result


def terminal_rewards(
    scores: Sequence[int], mode: str = "rank", points_weight: float = POINTS_WEIGHT
) -> list[float]:
    return [
        o + points_weight * s / TOTAL_POINTS
        for o, s in zip(outcomes(scores, mode), scores)
    ]
