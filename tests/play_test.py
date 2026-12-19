import pytest

from lib.eval import HeuristicAgent, RandomAgent
from play_1v1 import describe, latest_model, play
from lib.briscola.game import BriscolaGame


def test_scripted_human_game_completes_and_hides_the_ai_hand():
    out = []
    winners = play(
        HeuristicAgent(), human_seat=0, players=2, seed=1,
        ask=lambda prompt: "1", say=out.append,
    )
    text = "\n".join(out)
    assert "Final scores" in text and winners
    assert text.count("You played") == 20
    assert "hand=" not in text  # BriscolaGame.__repr__ prints every hand; we must not


def test_invalid_input_is_retried():
    answers = iter(["", "x", "9", "0", "1"] + ["1"] * 40)
    out = []
    play(RandomAgent(0), human_seat=1, players=2, seed=2, ask=lambda p: next(answers), say=out.append)
    assert out.count("Not a valid choice.") == 4


def test_describe_shows_only_own_hand():
    game = BriscolaGame(players=2, seed=3)
    text = describe(game, 0)
    for card in game.players[1].hand:
        assert str(card) not in text.split("Your hand:")[1]
    assert all(str(c) in text for c in game.players[0].hand)


def test_latest_model_errors_when_none(tmp_path):
    with pytest.raises(FileNotFoundError):
        latest_model(str(tmp_path))
