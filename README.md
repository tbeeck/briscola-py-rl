# Briscola-py

Reinforcement learning for Briscola (2 players, or 4 players free-for-all) with MaskablePPO self-play.
See `docs/architecture.md` for how it fits together (local notes, not committed).

## Layout

- `lib/briscola/`: rules engine (`BriscolaGame`)
- `lib/briscola_env/`: observation (`embedding.py`), terminal reward (`rewards.py`), `SelfPlayEnv` for training, PettingZoo `BriscolaEnv`
- `lib/eval.py`: evaluation harness (random / heuristic / model agents, Wilson intervals, per-seat baselines)
- `lib/onnxable.py`: ONNX export (the action mask is applied inside the graph)
- `train_and_eval.ipynb`: train, export, evaluate, log to MLflow
- `play_1v1.py`: play against a model in the terminal

```
uv sync
uv run pytest
uv run python play_1v1.py --model models/<name>.zip
```

## How it trains

One learner seat plays against opponents run inside the environment (the current policy, for self-play), so each
training transition is from a single player's perspective. The only reward is at the end of the game: a rank-based
outcome (win +1, draw 0, loss -1 in 2 players) plus a small points term. The observation includes the cards in
hand, on the table, already played and still unseen, the briscola, the deck size and every player's score.

## Results

Evaluated with `lib/eval.py`: 5000 games per cell, winners decided by game points, ties split, identical deals
for every seat. 2 players, 1M training steps, two seeds (win rate, seat 0 / seat 1):

| Opponent | Win rate |
|---|---|
| Random | 73% / 73% and 72% / 71% |
| Heuristic bot (greedy, no card counting) | 41% / 42% and 40% / 41% |

The heuristic bot itself beats random 76% / 78%, so these models beat random but are still weaker than a simple
hand-written strategy. 4 players has not been retrained with the current setup yet.

The checkpoints in `models/legacy/` predate the engine, reward and observation fixes and don't load with the current
code; see `models/legacy/README.md`. Earlier claims here (a "clear advantage" for 1v1, and that per-trick shaping
helped) were measured with a reward pipeline that fed PPO running totals and often dropped the win bonus, and on an
engine that always dealt the briscola to the last seat. They did not survive re-measurement.

Play against an older 4-player model on https://briscola.io

## Ideas

- Retrain 4-player free-for-all and a checkpoint pool for self-play.
- Search (PIMC / ISMCTS with a learned value) rather than a pure policy network.
- ONNX export notes: https://stable-baselines3.readthedocs.io/en/master/guide/export.html#export-to-onnx
