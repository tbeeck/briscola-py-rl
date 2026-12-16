"""Evaluation harness.

Design rules (see docs/plan.md, Step 2):
- Winners come from real game points (``BriscolaGame.winners()``), never shaped rewards.
- Ties split credit: a k-way tie at the top gives each tied seat 1/k of a win.
- Every cell reports a 95% Wilson interval; compare to the *measured* per-seat random
  baseline (``random_baseline``), not a hard-coded 1/n.
- Deals are a pure function of (seed, game index), so different seats / agents are compared
  on identical deals.
- Games are stepped in lockstep so model inference is batched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from lib.briscola.briscola import BriscolaCard
from lib.briscola.game import BriscolaGame
from lib.briscola_env.embedding import (
    card_embedding,
    card_reverse_embedding,
    full_cards_embedding,
    game_embedding,
)


class RandomAgent:
    """Uniformly random legal card."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, games: Sequence[BriscolaGame]) -> list[BriscolaCard]:
        out = []
        for g in games:
            hand = g.players[g.action_on].hand
            out.append(hand[int(self.rng.integers(len(hand)))])
        return out


def _winner_index_after(g: BriscolaGame) -> int:
    """Index within g.trick of the winning card, using the engine's rule."""
    trump, lead = g.trump_suit(), g.lead_suit()
    best = 0
    for i in range(1, len(g.trick)):
        c, w = g.trick[i], g.trick[best]
        if c.suit == trump and w.suit != trump:
            best = i
        elif c.suit == w.suit and c.suit in (trump, lead) and c.strength() > w.strength():
            best = i
        elif c.suit == lead and w.suit not in (trump, lead):
            best = i
    return best


class HeuristicAgent:
    """A simple, deterministic Briscola player with no card counting.

    Lead: dump the cheapest card (non-points, non-trump first).
    Respond: take the trick with the cheapest winning card when it is worth it
    (non-trump winner: trick has points or the winner is worth 0; trump winner: trick >= 10,
    or >= 4 with a 0-point trump). Otherwise dump the cheapest card.
    """

    @staticmethod
    def _dump_key(c: BriscolaCard, trump: str):
        return (c.score() > 0, c.suit == trump, c.strength())

    def _choose(self, g: BriscolaGame) -> BriscolaCard:
        hand = g.players[g.action_on].hand
        trump = g.trump_suit()
        if not g.trick:
            return min(hand, key=lambda c: self._dump_key(c, trump))
        points = sum(c.score() for c in g.trick)
        winners = []
        for c in hand:
            g.trick.append(c)
            wins = _winner_index_after(g) == len(g.trick) - 1
            g.trick.pop()
            if wins:
                winners.append(c)
        non_trump = sorted((c for c in winners if c.suit != trump), key=BriscolaCard.strength)
        trumps = sorted((c for c in winners if c.suit == trump), key=BriscolaCard.strength)
        if non_trump:
            c = non_trump[0]
            if points > 0 or c.score() == 0:
                return c
        if trumps:
            c = trumps[0]
            if points >= 10 or (points >= 4 and c.score() == 0):
                return c
        return min(hand, key=lambda c: self._dump_key(c, trump))

    def act(self, games: Sequence[BriscolaGame]) -> list[BriscolaCard]:
        return [self._choose(g) for g in games]


class ModelAgent:
    """A MaskablePPO policy. ``embed(game, seat) -> obs`` must match how it was trained."""

    def __init__(
        self,
        model,
        deterministic: bool = True,
        seed: int = 0,
        embed: Callable[[BriscolaGame, int], np.ndarray] = game_embedding,
    ):
        self.model = model
        self.deterministic = deterministic
        self.embed = embed
        self.rng = np.random.default_rng(seed)
        model.policy.set_training_mode(False)

    @classmethod
    def load(cls, path: str, **kwargs) -> "ModelAgent":
        from sb3_contrib import MaskablePPO

        return cls(MaskablePPO.load(path, device="cpu"), **kwargs)

    def probs(self, games: Sequence[BriscolaGame]):
        import torch as th

        obs = np.stack([self.embed(g, g.action_on) for g in games])
        mask = np.stack(
            [full_cards_embedding(g.players[g.action_on].hand) for g in games]
        ).astype(bool)
        with th.no_grad():
            tensor, _ = self.model.policy.obs_to_tensor(obs)
            dist = self.model.policy.get_distribution(tensor, action_masks=mask)
            return dist.distribution.probs.cpu().numpy(), mask

    def act(self, games: Sequence[BriscolaGame]) -> list[BriscolaCard]:
        probs, _ = self.probs(games)
        if self.deterministic:
            actions = probs.argmax(1)
        else:
            actions = [self.rng.choice(40, p=p / p.sum()) for p in probs]
        out = []
        for g, a in zip(games, actions):
            card = card_reverse_embedding(int(a))
            assert card in g.players[g.action_on].hand, "model chose an illegal card"
            out.append(card)
        return out


@dataclass(frozen=True)
class GameResult:
    """Final points per seat, and the seat that led the first trick."""

    scores: tuple[int, ...]
    first: int

    @property
    def winners(self) -> list[int]:
        top = max(self.scores)
        return [i for i, s in enumerate(self.scores) if s == top]


def play_games(
    agents: Sequence,
    n_games: int,
    seed: int = 0,
    first_player: Callable[[int], int] | None = None,
) -> list[GameResult]:
    """Play ``n_games`` with ``agents[seat]`` choosing for each seat.

    The deal and starting seat of game ``i`` depend only on (seed, i), so the same call with
    different agents plays identical deals. Agents sharing an object are batched together.
    """
    n = len(agents)
    firsts = [(first_player(i) if first_player else i % n) for i in range(n_games)]
    games = [
        BriscolaGame(players=n, goes_first=firsts[i], seed=_game_seed(seed, i))
        for i in range(n_games)
    ]
    active = list(range(n_games))
    while active:
        groups: dict[int, tuple[object, list[int]]] = {}
        for i in active:
            agent = agents[games[i].action_on]
            groups.setdefault(id(agent), (agent, []))[1].append(i)
        for agent, idxs in groups.values():
            for i, card in zip(idxs, agent.act([games[i] for i in idxs])):
                games[i].play(card)
        still = []
        for i in active:
            g = games[i]
            if g.should_score_trick():
                g.score_trick()
            if g.needs_redeal():
                g.redeal()
            if not g.game_over():
                still.append(i)
        active = still
    return [
        GameResult(tuple(p.score() for p in g.players), first)
        for g, first in zip(games, firsts)
    ]


def _game_seed(seed: int, i: int) -> int:
    return seed * 1_000_003 + i


def wilson(successes: float, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """(estimate, lo, hi) Wilson interval. ``successes`` may be fractional (ties)."""
    if n == 0:
        return 0.0, 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class SeatStats:
    """One seat's results: outright wins, shared-top ties, and win rate with a k-way tie counted as 1/k."""

    n: int
    wins: int
    ties: int
    rate: float
    lo: float
    hi: float
    mean_points: float

    def __str__(self) -> str:
        return (
            f"{100 * self.rate:.1f}% [{100 * self.lo:.1f}, {100 * self.hi:.1f}] "
            f"(W {self.wins} T {self.ties} / {self.n}, {self.mean_points:.1f} pts)"
        )


def seat_stats(results: Sequence[GameResult], seat: int) -> SeatStats:
    credit, wins, ties = 0.0, 0, 0
    for r in results:
        w = r.winners
        if seat in w:
            credit += 1 / len(w)
            if len(w) == 1:
                wins += 1
            else:
                ties += 1
    n = len(results)
    rate, lo, hi = wilson(credit, n)
    mean_points = float(np.mean([r.scores[seat] for r in results])) if n else 0.0
    return SeatStats(n, wins, ties, rate, lo, hi, mean_points)


def significantly_better(a: SeatStats, baseline: SeatStats) -> bool:
    """True when ``a``'s interval lies entirely above ``baseline``'s interval."""
    return a.lo > baseline.hi


def random_baseline(n_players: int, n_games: int, seed: int = 0) -> list[SeatStats]:
    """Per-seat win rate of all-random play. Should be flat (1/n_players) on a fair engine."""
    agent = RandomAgent(seed)
    results = play_games([agent] * n_players, n_games, seed)
    return [seat_stats(results, s) for s in range(n_players)]


def evaluate_by_seat(
    agent,
    opponent_factory: Callable[[int], object],
    n_players: int,
    n_games: int,
    seed: int = 0,
) -> list[list[SeatStats]]:
    """``agent`` in each seat against ``opponent_factory(seed)`` in the others.

    Returns ``out[model_seat][player] -> SeatStats`` (every player's stats in that setup).
    The same deals are used for every model seat, and ``opponent_factory`` is called per
    setup with a fixed seed.
    """
    out = []
    for model_seat in range(n_players):
        opponent = opponent_factory(seed + 1)
        agents = [agent if s == model_seat else opponent for s in range(n_players)]
        results = play_games(agents, n_games, seed)
        out.append([seat_stats(results, s) for s in range(n_players)])
    return out
