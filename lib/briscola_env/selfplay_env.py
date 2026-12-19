"""Single-seat Gymnasium env for training with SB3.

The learner controls one seat; every other seat is played internally by an opponent agent
(anything with ``act(games) -> cards``, e.g. the agents in ``lib.eval``). SB3 therefore sees
only the learner's own turns, so each (obs, action, reward, next_obs) transition is from one
player's perspective and bootstrapping never crosses seats.

The only reward is the terminal one from ``lib.briscola_env.rewards``, delivered on the
learner's last action (the opponents finish the game inside that same ``step``).
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from lib.briscola.game import BriscolaGame
from lib.briscola_env.embedding import (
    EMBEDDING_SHAPE,
    card_reverse_embedding,
    full_cards_embedding,
    game_embedding,
)
from lib.briscola_env.rewards import terminal_rewards
from lib.eval import RandomAgent


class SelfPlayEnv(gym.Env):
    metadata = {"name": "briscola", "render_modes": []}

    def __init__(
        self,
        num_players: int = 2,
        opponent=None,
        learner_seat: int | None = None,
        reward_mode: str = "rank",
    ):
        """``learner_seat=None`` draws a random seat each game. ``opponent`` defaults to random
        play; call ``set_opponent`` to swap in the current policy (self-play) or a pool.
        An opponent with a ``new_game(opponent_seats)`` method is told about each new game."""
        super().__init__()
        self.num_players = num_players
        self.fixed_seat = learner_seat
        self.reward_mode = reward_mode
        self.opponent = opponent
        self.observation_space = spaces.Box(0.0, 1.0, shape=EMBEDDING_SHAPE, dtype=np.float32)
        self.action_space = spaces.Discrete(40)
        self.game: BriscolaGame | None = None
        self.learner_seat = 0

    def set_opponent(self, opponent) -> None:
        self.opponent = opponent

    def _opponent(self):
        if self.opponent is None:
            self.opponent = RandomAgent(int(self.np_random.integers(2**31)))
        return self.opponent

    def _advance(self) -> None:
        """Play opponent turns until it is the learner's turn or the game is over."""
        g = self.game
        while True:
            if g.should_score_trick():
                g.score_trick()
            if g.needs_redeal():
                g.redeal()
            if g.game_over() or g.action_on == self.learner_seat:
                return
            g.play(self._opponent().act([g])[0])

    def _obs(self) -> np.ndarray:
        return game_embedding(self.game, self.learner_seat)

    def action_mask(self) -> np.ndarray:
        return full_cards_embedding(self.game.players[self.learner_seat].hand).astype(bool)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.learner_seat = (
            self.fixed_seat
            if self.fixed_seat is not None
            else int(self.np_random.integers(self.num_players))
        )
        self.game = BriscolaGame(
            players=self.num_players,
            goes_first=int(self.np_random.integers(self.num_players)),
            seed=int(self.np_random.integers(2**32)),
        )
        new_game = getattr(self._opponent(), "new_game", None)
        if new_game is not None:
            new_game([s for s in range(self.num_players) if s != self.learner_seat])
        self._advance()
        return self._obs(), {}

    def step(self, action):
        g = self.game
        g.play(card_reverse_embedding(int(action)))
        self._advance()
        if g.game_over():
            scores = [p.score() for p in g.players]
            reward = terminal_rewards(scores, self.reward_mode)[self.learner_seat]
            info = {"scores": scores, "learner_seat": self.learner_seat}
            return self._obs(), float(reward), True, False, info
        return self._obs(), 0.0, False, False, {}
