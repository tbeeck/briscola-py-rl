import numpy as np
from gymnasium import spaces

from lib.briscola.briscola import BriscolaCard
from lib.briscola.game import BriscolaGame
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

    def __init__(self, num_players=4):
        super().__init__()
        self.num_players = num_players
        self.possible_agents = [f"player_{i}" for i in range(self.num_players)]
        self.render_mode = "ansi"
        self.observation_spaces = {
            name: spaces.Dict(
                {
                    "observation": spaces.Box(
                        low=0, high=255, shape=EMBEDDING_SHAPE, dtype=np.uint8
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
        placements = self.game.leaders()
        placement_rewards = [120, 0, 0, 0]
        for i in range(len(placements)):
            _score, p = placements[i]
            if i == 0:
                self.infos[self.agents[p]]["wins"] += 1
            a = self.agents[p]
            self.rewards[a] += placement_rewards[i]
            self.terminations[a] = True

    def set_trick_result(self, winner_idx, who_played_what: list[tuple[int, BriscolaCard]]):
        trick_points = sum(card.score() for _, card in who_played_what)
        self.rewards[self.agents[winner_idx]] += trick_points
        self.infos[self.agents[winner_idx]]["tricks"] += 1
        for player_idx, card in who_played_what:
            if player_idx == winner_idx:
                continue
            # Punish for playing a valuable card and not winning the trick
            self.rewards[self.agents[player_idx]] -= card.score()

    def step(self, action):
        if self.terminations[self.agent_selection]:
            return self._was_dead_step(action)
        self._cumulative_rewards[self.agent_selection] = 0
        played_card = card_reverse_embedding(action)
        self.game.play(played_card)
        if self.game.should_score_trick():
            who_played_what = list(zip(self.game.trick_order(), list(self.game.trick)))
            winner = self.game.score_trick()
            self.set_trick_result(winner, who_played_what)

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
