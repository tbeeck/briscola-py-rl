# Legacy checkpoints

Trained before the engine, reward and observation fixes (see the repo history before `d0b903e`).
They **do not load with the current code**:

| | Legacy | Current |
|---|---|---|
| Observation | 86 dims, uint8, raw ordinals | 222 dims, float32 in [0, 1] (`lib/briscola_env/embedding.py`) |
| Engine | briscola always dealt to the last seat | winner draws first |
| Reward | running-total shaping (buggy) | terminal rank outcome + points |

To evaluate one anyway, use the original layout:

```python
from lib.eval import ModelAgent
from lib.briscola_env.legacy_embedding import legacy_embedding_86
agent = ModelAgent.load("models/legacy/<name>.zip", embed=legacy_embedding_86)
```

- `briscola_1M_1v1_BigSuccess_20250429-095721.zip`: 2 players. On the fixed engine it wins 61% / 62% (seat 0 / 1)
  against random and 45% / 47% against the heuristic bot (5000 games each).
- `briscola_4p_1M_20250501-181557.zip` and `-probdist.onnx`: 4 players, free-for-all. Measured on the old engine it
  was within ~2 points of random in every seat. The ONNX has no action mask and takes an 86-dim input.
