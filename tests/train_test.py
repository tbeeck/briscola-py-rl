"""Snapshot pool and the train.py entry point."""

import json

import pytest
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from lib.briscola_env.opponents import SnapshotPool
from lib.briscola_env.selfplay_env import SelfPlayEnv


def _model(players):
    env = ActionMasker(SelfPlayEnv(players), lambda e: e.action_mask())
    return env, MaskablePPO("MlpPolicy", env, n_steps=64, batch_size=32, seed=0)


def test_pool_assigns_live_until_snapshots_exist():
    env, model = _model(4)
    pool = SnapshotPool(model, seed=0)
    pool.new_game([1, 2, 3])
    assert all(a is pool.live for a in pool.assignment.values())


def test_pool_snapshots_are_frozen_and_capped():
    env, model = _model(2)
    pool = SnapshotPool(model, max_size=2, p_live=0.0, seed=0)
    for _ in range(3):
        pool.add_snapshot(model)
    assert len(pool.snapshots) == 2
    snap = pool.snapshots[0].model.policy
    before = [p.clone() for p in snap.parameters()]
    env.unwrapped.set_opponent(pool)
    model.learn(128)
    assert all((a == b).all() for a, b in zip(before, snap.parameters()))
    assert snap is not model.policy


def test_pool_games_complete():
    env, model = _model(4)
    pool = SnapshotPool(model, p_live=0.3, seed=1)
    pool.add_snapshot(model)
    env.unwrapped.set_opponent(pool)
    env.reset(seed=3)
    for _ in range(20):
        obs, r, done, _, info = env.step(env.action_masks().nonzero()[0][0])
        if done:
            assert sum(info["scores"]) == 120
            assert set(pool.assignment) == {0, 1, 2, 3} - {info["learner_seat"]}
            return
    pytest.fail("game did not finish")


@pytest.mark.parametrize("opponent", ["self", "pool"])
def test_train_script_writes_outputs(tmp_path, opponent):
    import train

    train.main(
        ["--players", "2", "--steps", "320", "--eval-games", "20", "--opponent", opponent,
         "--snapshot-every", "160", "--out", str(tmp_path), "--tag", "t"]
    )
    report = json.loads((tmp_path / "briscola_2p_t.json").read_text())
    assert (tmp_path / "briscola_2p_t.zip").exists()
    assert (tmp_path / "briscola_2p_t.onnx").exists()
    assert len(report["vs_heuristic"]) == 2 and "rank" in report["reward"]
