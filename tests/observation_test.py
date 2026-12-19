import numpy as np
import pytest

from lib.briscola.briscola import BriscolaCard
from lib.briscola.game import BriscolaGame
from lib.briscola_env.embedding import (
    EMBEDDING_SHAPE,
    OBS_LAYOUT,
    card_embedding,
    game_embedding,
)
from lib.briscola_env.selfplay_env import SelfPlayEnv


def _states(players, games, seed=0):
    """Yield (game, seat-to-act) at every decision point of random games."""
    rng = np.random.default_rng(seed)
    for g in range(games):
        game = BriscolaGame(players=players, seed=g)
        while not (game.game_over() and not game.trick):
            if game.should_score_trick():
                game.score_trick()
                if game.needs_redeal():
                    game.redeal()
                continue
            yield game, game.action_on
            hand = game.players[game.action_on].hand
            game.play(hand[int(rng.integers(len(hand)))])


@pytest.mark.parametrize("players", [2, 4])
def test_shape_dtype_and_range(players):
    for game, seat in _states(players, 40):
        obs = game_embedding(game, seat)
        assert obs.shape == EMBEDDING_SHAPE and obs.dtype == np.float32
        assert obs.min() >= 0.0 and obs.max() <= 1.0


@pytest.mark.parametrize("players", [2, 4])
def test_no_hidden_information_leaks(players):
    """Re-deal the opponents' hands and the deck from the same pool: the view must not change."""
    rng = np.random.default_rng(3)
    checked = 0
    for game, seat in _states(players, 25):
        before = game_embedding(game, seat)
        others = [i for i in range(players) if i != seat]
        pool = [c for i in others for c in game.players[i].hand] + list(game.deck.cards)
        sizes = [len(game.players[i].hand) for i in others]
        order = rng.permutation(len(pool))
        pool = [pool[i] for i in order]
        for i, size in zip(others, sizes):
            game.players[i].hand = pool[:size]
            pool = pool[size:]
        game.deck.cards = pool
        np.testing.assert_array_equal(before, game_embedding(game, seat))
        checked += 1
    assert checked > 100


@pytest.mark.parametrize("players", [2, 4])
def test_unseen_covers_opponent_hands_and_counts_match(players):
    for game, seat in _states(players, 30):
        obs = game_embedding(game, seat)
        unseen = obs[OBS_LAYOUT["unseen"]]
        opp_cards = [c for i, p in enumerate(game.players) if i != seat for c in p.hand]
        assert all(unseen[card_embedding(c)] == 1 for c in opp_cards)
        assert unseen.sum() == len(opp_cards) + len(game.deck.cards)
        hand = obs[OBS_LAYOUT["hand"]]
        assert not (hand * unseen).any()
        assert not (obs[OBS_LAYOUT["played"]] * unseen).any()
        assert not (obs[OBS_LAYOUT["trick"]] * unseen).any()


def test_deck_block_and_present_mask():
    for players, undealt in ((2, 34), (4, 28)):
        game = BriscolaGame(players=players, seed=1)
        obs = game_embedding(game, 0)
        assert obs[OBS_LAYOUT["deck"]][0] == pytest.approx(undealt / 40)
        assert obs[OBS_LAYOUT["present"]].tolist() == [1.0] * players + [0.0] * (4 - players)


def test_trick_blocks_and_empty_trick_is_distinct_from_card_zero():
    game = BriscolaGame(players=4, seed=2)
    empty = game_embedding(game, 0)
    assert empty[OBS_LAYOUT["trick"]].sum() == 0
    assert empty[OBS_LAYOUT["lead_suit"]].sum() == 0
    assert empty[OBS_LAYOUT["trick_len"]][0] == 1

    game.trick = [BriscolaCard("cups", 1)]  # card index 0 and 11 points
    obs = game_embedding(game, 1)
    assert obs[OBS_LAYOUT["trick"]][0] == 1
    assert obs[OBS_LAYOUT["lead_suit"]].tolist() == [1, 0, 0, 0]
    assert obs[OBS_LAYOUT["trick_len"]].tolist() == [0, 1, 0, 0]
    assert obs[OBS_LAYOUT["trick_points"]][0] == pytest.approx(11 / 30)


def test_scores_are_relative_to_the_viewer_and_sum_to_one_at_the_end():
    game = BriscolaGame(players=4, seed=0)
    for i, p in enumerate(game.players):
        p.pile = [BriscolaCard("coins", 1)] * i  # seat i has 11*i points
    obs = game_embedding(game, 2)
    scores = obs[OBS_LAYOUT["scores"]]
    assert scores.tolist() == pytest.approx([22 / 120, 33 / 120, 0.0, 11 / 120])

    env = SelfPlayEnv(4, learner_seat=1)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    done = False
    while not done:
        obs, _, done, _, _ = env.step(int(rng.choice(np.flatnonzero(env.action_mask()))))
    assert obs[OBS_LAYOUT["scores"]].sum() == pytest.approx(1.0)
    assert obs[OBS_LAYOUT["played"]].sum() == 40


def test_observation_is_in_the_env_space():
    env = SelfPlayEnv(2)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
