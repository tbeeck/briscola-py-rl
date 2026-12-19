"""Opponents for ``SelfPlayEnv``.

``SnapshotPool`` keeps frozen copies of past policies. At the start of each game every
opponent seat independently gets either the live policy or a uniformly drawn snapshot, so the
learner keeps facing older strategies it might otherwise forget how to beat.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Sequence

import numpy as np

from lib.briscola.briscola import BriscolaCard
from lib.briscola.game import BriscolaGame
from lib.eval import ModelAgent


class SnapshotPool:
    """Live policy plus up to ``max_size`` frozen snapshots, chosen per seat per game.

    ``p_live`` is the probability that a seat plays the live policy instead of a snapshot.
    """

    def __init__(self, model, max_size: int = 20, p_live: float = 0.5, seed: int = 0):
        self.live = ModelAgent(model, deterministic=False, seed=seed)
        self.snapshots: list[ModelAgent] = []
        self.max_size = max_size
        self.p_live = p_live
        self.rng = np.random.default_rng(seed)
        self.assignment: dict[int, ModelAgent] = {}

    def add_snapshot(self, model) -> None:
        """Freeze a copy of ``model``'s current policy into the pool (oldest dropped when full)."""
        frozen = SimpleNamespace(policy=copy.deepcopy(model.policy))
        seed = int(self.rng.integers(2**31))
        self.snapshots.append(ModelAgent(frozen, deterministic=False, seed=seed))
        if len(self.snapshots) > self.max_size:
            self.snapshots.pop(0)

    def new_game(self, seats: Sequence[int]) -> None:
        """Assign an agent to each opponent seat for the coming game."""
        self.assignment = {}
        for s in seats:
            if not self.snapshots or self.rng.random() < self.p_live:
                self.assignment[s] = self.live
            else:
                self.assignment[s] = self.snapshots[int(self.rng.integers(len(self.snapshots)))]

    def act(self, games: Sequence[BriscolaGame]) -> list[BriscolaCard]:
        return [self.assignment.get(g.action_on, self.live).act([g])[0] for g in games]
