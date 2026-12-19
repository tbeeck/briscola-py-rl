import pytest

from lib.briscola_env.rewards import outcomes, terminal_rewards


def test_two_player_win_draw_loss():
    assert outcomes([70, 50]) == [1.0, -1.0]
    assert outcomes([60, 60]) == [0.0, 0.0]


def test_four_player_rank_outcomes_are_evenly_spaced_and_zero_sum():
    assert outcomes([50, 30, 20, 20]) == pytest.approx([1.0, 1 / 3, -2 / 3, -2 / 3])
    assert sum(outcomes([50, 30, 20, 20])) == pytest.approx(0)
    assert outcomes([40, 30, 20, 30]) == pytest.approx([1.0, 0.0, -1.0, 0.0])
    assert outcomes([30, 30, 30, 30]) == pytest.approx([0, 0, 0, 0])


def test_winner_mode_splits_ties():
    assert outcomes([70, 30, 10, 10], "winner") == [1.0, 0.0, 0.0, 0.0]
    assert outcomes([40, 40, 20, 20], "winner") == [0.5, 0.5, 0.0, 0.0]


def test_points_term_is_small_and_never_flips_the_outcome():
    for scores in ([61, 59], [60, 60], [90, 30], [31, 29, 30, 30]):
        r = terminal_rewards(scores)
        o = outcomes(scores)
        for ri, oi, s in zip(r, o, scores):
            assert ri == pytest.approx(oi + 0.25 * s / 120)
    # losing with 59 points still ranks below winning with 61
    win, lose = terminal_rewards([61, 59])
    assert win > lose


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        outcomes([1, 2], "nope")
