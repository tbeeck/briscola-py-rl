import numpy as np
import pytest

from lib.briscola.game import BriscolaGame
from lib.eval import (
    GameResult,
    HeuristicAgent,
    ModelAgent,
    RandomAgent,
    play_games,
    random_baseline,
    seat_stats,
    significantly_better,
    wilson,
)


def test_wilson_known_values():
    p, lo, hi = wilson(50, 100)
    assert p == 0.5 and lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert wilson(0, 0) == (0.0, 0.0, 1.0)
    p, lo, hi = wilson(0, 50)
    assert p == 0 and lo == 0 and 0 < hi < 0.1


def test_seat_stats_splits_ties():
    results = [
        GameResult((60, 60), 0),  # tie
        GameResult((70, 50), 0),  # seat0 wins
        GameResult((40, 80), 1),  # seat1 wins
        GameResult((61, 59), 1),  # seat0 wins
    ]
    s0, s1 = seat_stats(results, 0), seat_stats(results, 1)
    assert (s0.wins, s0.ties, s0.rate) == (2, 1, pytest.approx(2.5 / 4))
    assert (s1.wins, s1.ties, s1.rate) == (1, 1, pytest.approx(1.5 / 4))
    assert s0.rate + s1.rate == pytest.approx(1.0)
    assert s0.mean_points == pytest.approx((60 + 70 + 40 + 61) / 4)


def test_four_way_tie_credit():
    r = [GameResult((30, 30, 30, 30), 0)]
    assert seat_stats(r, 2).rate == pytest.approx(0.25)


def test_play_games_scores_sum_to_120_and_all_cards_played():
    results = play_games([RandomAgent(1)] * 4, 50, seed=3)
    assert all(sum(r.scores) == 120 for r in results)
    results = play_games([RandomAgent(1)] * 2, 50, seed=3)
    assert all(sum(r.scores) == 120 for r in results)


def test_same_deals_across_agents_and_deterministic():
    a = play_games([HeuristicAgent(), HeuristicAgent()], 40, seed=5)
    b = play_games([HeuristicAgent(), HeuristicAgent()], 40, seed=5)
    assert a == b
    # deal is a function of (seed, i): first-player rotation is the only other input
    assert [r.first for r in a] == [i % 2 for i in range(40)]


def test_random_baseline_is_flat_on_fair_engine():
    # Each seat's rate must be within 4 sigma of 1/n (the old engine was off by 5-10 points).
    for n in (2, 4):
        games = 8000
        sigma = (1 / n * (1 - 1 / n) / games) ** 0.5
        for s in random_baseline(n, games, seed=99):
            assert abs(s.rate - 1 / n) < 4 * sigma, (n, str(s))


def test_heuristic_beats_random():
    h, r = HeuristicAgent(), RandomAgent(2)
    res = play_games([h, r], 1500, seed=7)
    assert significantly_better(seat_stats(res, 0), seat_stats(play_games([r, r], 1500, seed=7), 0))


def test_model_agent_plays_only_legal_cards_and_batches():
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
    from sb3_contrib.common.wrappers import ActionMasker

    from lib.action_mask_wrapper import SB3ActionMaskWrapper
    from lib.briscola_env.briscola_env import BriscolaEnv

    env = SB3ActionMaskWrapper(BriscolaEnv(num_players=2))
    env.reset(seed=0)
    env = ActionMasker(env, lambda e: e.action_mask())
    model = MaskablePPO(MaskableActorCriticPolicy, env, n_steps=64, batch_size=32)
    for det in (True, False):
        agent = ModelAgent(model, deterministic=det, seed=1)
        res = play_games([agent, RandomAgent(3)], 30, seed=2)  # asserts legality inside act()
        assert all(sum(r.scores) == 120 for r in res)
