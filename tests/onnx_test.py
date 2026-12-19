import numpy as np
import pytest

ort = pytest.importorskip("onnxruntime")
import torch as th
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from sb3_contrib.common.wrappers import ActionMasker

from lib.briscola.game import BriscolaGame
from lib.briscola_env.embedding import OBS_LAYOUT, game_embedding
from lib.briscola_env.selfplay_env import SelfPlayEnv
from lib.onnxable import export_onnx


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    env = ActionMasker(SelfPlayEnv(2), lambda e: e.action_mask())
    model = MaskablePPO(MaskableActorCriticPolicy, env, n_steps=64, batch_size=32, seed=0)
    path = str(tmp_path_factory.mktemp("onnx") / "m")
    model.save(path)
    onnx_path = export_onnx(path + ".zip")
    return model, ort.InferenceSession(onnx_path), onnx_path


def test_io_names_and_shapes(exported):
    _, sess, _ = exported
    assert [i.name for i in sess.get_inputs()] == ["input"]
    assert sess.get_inputs()[0].shape[1] == 222
    assert [o.name for o in sess.get_outputs()] == ["dist", "values"]


def test_matches_pytorch_masked_distribution_and_masks_cards_not_in_hand(exported):
    model, sess, _ = exported
    for seed in range(30):
        game = BriscolaGame(players=2, seed=seed)
        obs = game_embedding(game, game.action_on)
        probs, values = sess.run(None, {"input": obs[None].astype(np.float32)})
        hand = obs[OBS_LAYOUT["hand"]] > 0.5

        assert probs.shape == (1, 40) and probs.sum() == pytest.approx(1.0, abs=1e-5)
        assert probs[0][~hand].max() == 0.0
        with th.no_grad():
            t, _ = model.policy.obs_to_tensor(obs[None])
            dist = model.policy.get_distribution(t, action_masks=hand[None])
            ref = dist.distribution.probs.numpy()
            ref_value = model.policy.predict_values(t).numpy()
        np.testing.assert_allclose(probs, ref, atol=1e-5)
        np.testing.assert_allclose(values, ref_value, atol=1e-5)


def test_batches_work(exported):
    _, sess, _ = exported
    obs = np.stack([game_embedding(BriscolaGame(players=2, seed=s), 0) for s in range(5)])
    probs, values = sess.run(None, {"input": obs.astype(np.float32)})
    assert probs.shape == (5, 40) and values.shape == (5, 1)
