import numpy as np
import pytest

from lib.briscola_env.briscola_env import BriscolaEnv
from lib.briscola_env.rewards import terminal_rewards
from lib.briscola_env.selfplay_env import SelfPlayEnv
from lib.eval import HeuristicAgent


def _random_legal(mask, rng):
    return int(rng.choice(np.flatnonzero(mask)))


@pytest.mark.parametrize("players", [2, 4])
def test_selfplay_env_delivers_exactly_one_terminal_reward(players):
    rng = np.random.default_rng(0)
    env = SelfPlayEnv(players)
    for game in range(300):
        env.reset(seed=game)
        rewards, steps, terminal = [], 0, False
        while not terminal:
            _, r, terminal, truncated, info = env.step(_random_legal(env.action_mask(), rng))
            rewards.append(r)
            steps += 1
            assert not truncated
        assert steps == 40 // players
        assert all(r == 0 for r in rewards[:-1])
        expected = terminal_rewards(info["scores"])[info["learner_seat"]]
        assert rewards[-1] == pytest.approx(expected)
        assert sum(info["scores"]) == 120


@pytest.mark.parametrize("players", [2, 4])
def test_selfplay_env_is_always_the_learners_turn_and_mask_is_legal(players):
    rng = np.random.default_rng(1)
    env = SelfPlayEnv(players)
    for game in range(100):
        env.reset(seed=game)
        done = False
        while not done:
            assert env.game.action_on == env.learner_seat
            mask = env.action_mask()
            assert mask.sum() == len(env.game.players[env.learner_seat].hand)
            _, _, done, _, _ = env.step(_random_legal(mask, rng))


def test_selfplay_env_covers_every_seat_and_is_reproducible():
    env = SelfPlayEnv(4)
    seats = set()
    for game in range(100):
        env.reset(seed=game)
        seats.add(env.learner_seat)
    assert seats == {0, 1, 2, 3}

    def trace(seed):
        e = SelfPlayEnv(2, learner_seat=0)
        obs, _ = e.reset(seed=seed)
        return obs.tolist(), e.game.briscola.suit, e.game.action_on

    assert trace(5) == trace(5)


def test_selfplay_env_accepts_any_opponent_and_fixed_seat():
    env = SelfPlayEnv(2, opponent=HeuristicAgent(), learner_seat=1)
    env.reset(seed=0)
    assert env.learner_seat == 1
    rng = np.random.default_rng(0)
    done = False
    while not done:
        _, _, done, _, _ = env.step(_random_legal(env.action_mask(), rng))


@pytest.mark.parametrize("players", [2, 4])
def test_aec_rewards_are_per_step_deltas_and_sum_to_terminal(players):
    rng = np.random.default_rng(2)
    env = BriscolaEnv(num_players=players)
    for game in range(100):
        env.reset(seed=game)
        seen = {a: 0.0 for a in env.possible_agents}
        nonzero_steps = 0
        for agent in env.agent_iter():
            obs, reward, term, trunc, info = env.last()
            seen[agent] += reward
            if term or trunc:
                break
            env.step(_random_legal(obs["action_mask"], rng))
            nonzero_steps += any(v != 0 for v in env.rewards.values())
        scores = [p.score() for p in env.game.players]
        expected = terminal_rewards(scores)
        # rewards only appear on the final step, never as a running total
        assert nonzero_steps == 1
        for i, a in enumerate(env.possible_agents):
            assert env.rewards[a] == pytest.approx(expected[i])
