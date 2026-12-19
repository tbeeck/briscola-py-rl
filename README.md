# Briscola-py

Reinforcement learning for Briscola (2 players, or 4 players free-for-all) with MaskablePPO self-play.
See `docs/architecture.md` for how it fits together (local notes, not committed).

## Layout

- `lib/briscola/`: rules engine (`BriscolaGame`)
- `lib/briscola_env/`: observation (`embedding.py`), terminal reward (`rewards.py`), `SelfPlayEnv` for training, PettingZoo `BriscolaEnv`
- `lib/eval.py`: evaluation harness (random / heuristic / model agents, Wilson intervals, per-seat baselines)
- `lib/onnxable.py`: ONNX export (the action mask is applied inside the graph)
- `lib/briscola_env/opponents.py`: `SnapshotPool` (self-play against frozen past policies)
- `train.py`: train, export ONNX, evaluate, write a JSON report (`--mlflow` to log the run)
- `train_and_eval.ipynb`: notebook version of the same flow
- `play_1v1.py`: play against a model in the terminal
- `web/`: play in the browser against the models, the heuristic bot or random (see `web/README.md`)

```
uv sync
uv run pytest
uv run python train.py --players 4 --opponent pool --steps 2000000
uv run python play_1v1.py --model models/<name>.zip
open web/index.html          # play in the browser, no server needed
```

## How it trains

One learner seat plays against opponents run inside the environment (the current policy, for self-play), so each
training transition is from a single player's perspective. The only reward is at the end of the game: a rank-based
outcome (win +1, draw 0, loss -1 in 2 players) plus a small points term. The observation includes the cards in
hand, on the table, already played and still unseen, the briscola, the deck size and every player's score.

## Results

Evaluated with `lib/eval.py`: 5000 games per seat, winners decided by game points, ties split, identical deals
for every seat. Win rates are per seat (range over seats). Models are 2M training steps; the committed ones are in
`models/` with their JSON reports.

**2 players** (per-seat baseline 50%), `models/briscola_2p_self_2000k_s1`:

| Opponent | Win rate |
|---|---|
| Random | 74% |
| Heuristic bot (greedy, no card counting) | 43% |
| Legacy 2p model, head-to-head | 62-64% |

**4 players free-for-all** (per-seat baseline 25%), `models/briscola_4p_pool_2000k_s0`:

| Opponents | Win rate |
|---|---|
| 3 random | 32-33% |
| 3 heuristic bots | 14-16% |
| 3 legacy 4p models | 28-29% |

For reference, the heuristic bot wins 76-78% vs random in 2p and 44-46% vs three randoms in 4p; the legacy 4p model
is at the random level (26%). The new models beat the legacy ones clearly but are still weaker than the heuristic.
Across two seeds each, 2M steps did no better than 1M in 2p, and the snapshot pool made no consistent difference.

The checkpoints in `models/legacy/` predate the engine, reward and observation fixes and don't load with the current
code; see `models/legacy/README.md`. Earlier claims here (a "clear advantage" for 1v1, and that per-trick shaping
helped) were measured with a reward pipeline that fed PPO running totals and often dropped the win bonus, and on an
engine that always dealt the briscola to the last seat. They did not survive re-measurement.

Play against the legacy 4-player model on https://briscola.io

## Ideas

- Larger rollouts / network, parallel envs (current settings are small: 160-step rollouts, 64x64 MLP).
- Mix heuristic and random opponents into self-play.
- Search (PIMC / ISMCTS with a learned value) rather than a pure policy network.
- ONNX export notes: https://stable-baselines3.readthedocs.io/en/master/guide/export.html#export-to-onnx
