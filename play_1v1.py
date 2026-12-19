"""Play Briscola against a trained model in the terminal.

    python play_1v1.py --model models/<name>.zip [--players 2] [--seat 0]

Only what you could see at a real table is printed: your hand, the cards on the table, the
briscola, the deck size and both scores. The model is a MaskablePPO trained on the current
observation (see lib/briscola_env/embedding.py).
"""

import argparse
import glob
import os
import time
from typing import Callable

from lib.briscola.game import BriscolaGame
from lib.eval import ModelAgent


def latest_model(models_dir: str = "models", players: int | None = None) -> str:
    pattern = f"*{players}p*.zip" if players else "*.zip"
    paths = glob.glob(os.path.join(models_dir, pattern))
    if not paths:
        raise FileNotFoundError(f"no models matching {pattern} in {models_dir}/")
    return max(paths, key=os.path.getmtime)


def describe(game: BriscolaGame, seat: int) -> str:
    me = game.players[seat]
    lines = [
        f"Briscola: {game.briscola}   Deck: {len(game.deck.cards)}",
        f"Table: {[str(c) for c in game.trick] or '-'}",
        "Scores: " + "  ".join(f"P{i}{'*' if i == seat else ''}={p.score()}" for i, p in enumerate(game.players)),
        "Your hand: " + "  ".join(f"{i + 1}:{c}" for i, c in enumerate(me.hand)),
    ]
    return "\n".join(lines)


def play(
    agent,
    human_seat: int = 0,
    players: int = 2,
    seed: int | None = None,
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
    pause: float = 0.0,
) -> list[int]:
    """Play one game; returns the winning seat(s). `ask`/`say` are injectable for tests."""
    game = BriscolaGame(players=players, goes_first=0, seed=seed)
    while not (game.game_over() and not game.trick):
        if game.should_score_trick():
            trick, order = list(game.trick), game.trick_order()
            winner = game.score_trick()
            say(f"Trick {[(f'P{s}', str(c)) for s, c in zip(order, trick)]} -> P{winner}")
            if game.needs_redeal():
                game.redeal()
            continue
        seat = game.action_on
        if seat == human_seat:
            say("----\n" + describe(game, seat))
            hand = game.players[seat].hand
            while True:
                choice = ask(f"Select a card to play (1-{len(hand)}): ").strip()
                if choice.isdigit() and 1 <= int(choice) <= len(hand):
                    break
                say("Not a valid choice.")
            card = hand[int(choice) - 1]
            say(f"You played {card}")
        else:
            card = agent.act([game])[0]
            say(f"P{seat} (AI) played {card}")
            time.sleep(pause)
        game.play(card)
    scores = [p.score() for p in game.players]
    winners = [i for i, s in enumerate(scores) if s == max(scores)]
    say(f"Final scores: {scores}. " + ("Draw." if len(winners) > 1 else f"Winner: P{winners[0]}."))
    return winners


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="path to a .zip; default: newest in models/")
    parser.add_argument("--players", type=int, default=2, choices=[2, 4])
    parser.add_argument("--seat", type=int, default=0)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    path = args.model or latest_model(players=args.players)
    print("Using model:", path)
    play(
        ModelAgent.load(path, deterministic=True),
        human_seat=args.seat,
        players=args.players,
        seed=args.seed,
        pause=0.3,
    )


if __name__ == "__main__":
    main()
