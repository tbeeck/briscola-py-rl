import numpy as np
from gymnasium import spaces

from lib.briscola.game import BriscolaGame
from lib.briscola_env.rewards import terminal_rewards
from lib.briscola_env.embedding import (
    EMBEDDING_SHAPE,
    card_reverse_embedding,
    full_cards_embedding,
    game_embedding,
)
from pettingzoo import AECEnv


def player_id(player: str) -> int:
    return int(player.replace("player_", ""))


class BriscolaEnv(AECEnv):
    """Custom Environment that follows gym interface."""

    metadata = {"name": "briscola", "render_modes": ["ansi"], "is_parallelizable": True}

    def __init__(self, num_players=4, reward_mode="rank"):
        super().__init__()
        self.reward_mode = reward_mode
        self.num_players = num_players
        self.possible_agents = [f"player_{i}" for i in range(self.num_players)]
        self.render_mode = "ansi"
        self.observation_spaces = {
            name: spaces.Dict(
                {
                    "observation": spaces.Box(
                        low=0, high=1, shape=EMBEDDING_SHAPE, dtype=np.float32
                    ),
                    "action_mask": spaces.Box(
                        low=0, high=1, shape=(40,), dtype=np.int8
                    ),
                }
            )
            for name in self.possible_agents
        }
        self.action_spaces = {
            name: spaces.Discrete(40) for name in self.possible_agents
        }

    def reset(self, seed=None, options=None):
        if seed is not None or not hasattr(self, "_rng"):
            self._rng = np.random.default_rng(seed)
        starting_player = int(self._rng.integers(self.num_players))
        game_seed = int(self._rng.integers(2**32))
        self.game = BriscolaGame(
            players=self.num_players, goes_first=starting_player, seed=game_seed
        )

        self.agents = self.possible_agents[:][: self.num_players]
        self.observations = {agent: self.observe(agent) for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {"tricks": 0, "wins": 0} for agent in self.agents}
        self.rewards = {agent: 0 for agent in self.agents}
        self._cumulative_rewards = {name: 0 for name in self.agents}

        self.agent_selection = self.agents[starting_player]

    def set_game_result(self):
        scores = [p.score() for p in self.game.players]
        winners = self.game.winners()
        for i, reward in enumerate(terminal_rewards(scores, self.reward_mode)):
            agent = self.agents[i]
            self.rewards[agent] += reward
            self.terminations[agent] = True
            if i in winners:
                self.infos[agent]["wins"] += 1 / len(winners)

    def step(self, action):
        if self.terminations[self.agent_selection]:
            return self._was_dead_step(action)
        # Rewards are per-step deltas: clear last step's before computing this step's.
        self.rewards = {agent: 0 for agent in self.agents}
        self._cumulative_rewards[self.agent_selection] = 0
        played_card = card_reverse_embedding(action)
        self.game.play(played_card)
        if self.game.should_score_trick():
            winner = self.game.score_trick()
            self.infos[self.agents[winner]]["tricks"] += 1

        if self.game.needs_redeal():
            self.game.redeal()

        if self.game.game_over():
            self.set_game_result()

        self._accumulate_rewards()
        self.observations = {agent: self.observe(agent) for agent in self.agents}
        self.agent_selection = self.agents[self.game.action_on]

    def observe(self, agent):
        agent_id = player_id(agent)
        player_hand = np.array(
            full_cards_embedding(self.game.players[agent_id].hand), dtype=np.int8
        )

        return {
            "observation": game_embedding(self.game, agent_id),
            "action_mask": player_hand,
        }

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        # 40 possible cards to play
        # need to mask the space to the available cards in hand
        return self.action_spaces[agent]

    def action_mask(self):
        return self.observe(self.agent_selection)["action_mask"]
