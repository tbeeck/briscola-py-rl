# Briscola-py

RL for briscola, using PPO. 2 players, or 4 players free-for-all.

Play against the models in your browser: open `web/index.html` (no server needed). You can also play against the 2 or 4 player models in the terminal with `play_1v1.py`.

The 4 player model on https://briscola.io is the old one (see `models/legacy/`), it hasn't been updated yet.

Export model for other platforms: https://stable-baselines3.readthedocs.io/en/master/guide/export.html#export-to-onnx (`lib/onnxable.py` does this, with the action mask applied inside the graph)

```
uv sync
uv run pytest
uv run python train.py --players 4 --opponent pool --steps 2000000
uv run python play_1v1.py --model models/<name>.zip
```

# Achievements

## Best model

The best model trained here is still the 1v1 case. When briscola is played 1v1, the game becomes zero sum, making it better suited for PPO. The model wins 74% of games against random play from either seat (5000 games per seat), and beats the old 1v1 model 62-64% head to head.

<img src="assets/winrates_2p.png" width="474" alt="2 player model win rates by position vs random" />

Compared to random vs random

<img src="assets/random_2p.png" width="474" alt="All random policy win rates by position" />

Random vs random is now flat at about 50% per seat. The old chart showed 45/55 because the engine always dealt the briscola to the last seat, which also inflated the old model's numbers.

The 4-player model now clearly outperforms random play from each starting position, winning 32-33% against three random players (25% is a fair share). The old 4-player model turned out to be no better than random once measured on the fixed engine.

<img src="assets/winrates_4p.png" width="474" alt="4 player model win rates by position vs random" />

Neither model beats a simple 20-line heuristic bot yet (lead your cheapest card, take a trick cheaply when it has points). The 1v1 model wins 43% against it, and the 4-player model wins 14-16% against three of them.

## Takeaways

Basing the reward function on the number of points gained per turn looked much more effective than a simple 1st/2nd/3rd place reward, but that turned out to be a bug. The reward PPO actually saw was a running total, the win bonus only showed up when the winner made the last move (41% of 1v1 games, 19.5% of 4-player games), and each seat's value was trained toward the opponent's next state. With that fixed, a reward for the final result only (plus a small points term) works better.

The bigger win was the observation. The model had no idea what the score was or which cards had already been played. Adding those took the 1v1 model from about 58% to 72% against random.

Evaluating on 500 games wasn't enough (about ±4 points), so everything is now 5000 games per seat with confidence intervals, compared against a heuristic bot and not just random.

CFR is probably not the right next step for the 4-player case, even with the similarity to poker. Bigger training runs, mixing the heuristic bot into self-play, and search at play time (sampling the other players' hands) look more promising.
