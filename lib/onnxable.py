import torch as th
from typing import Tuple

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from lib.briscola_env.embedding import OBS_LAYOUT

HAND = OBS_LAYOUT["hand"]
MASKED_LOGIT = -1e9


class OnnxableMaskableACPolicy(th.nn.Module):
    """Policy wrapper for ONNX export. Input: one observation (see `game_embedding`).

    Outputs the action probabilities over the 40 cards and the state value. The action mask is
    applied inside the graph: it is the `hand` block of the observation, so cards not in hand
    get probability 0 and the consumer needs no separate mask input.
    """

    def __init__(
        self,
        policy: MaskableActorCriticPolicy,
        share_features_extractor=True,
    ):
        super().__init__()
        self.policy = policy
        self.share_features_extractor = share_features_extractor

    def forward(self, obs: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        features = self.policy.extract_features(obs)
        if self.share_features_extractor:
            latent_pi, latent_vf = self.policy.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.policy.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.policy.mlp_extractor.forward_critic(vf_features)

        values = self.policy.value_net(latent_vf)
        logits = self.policy.action_net(latent_pi)
        legal = obs[:, HAND] > 0.5
        probs = th.softmax(th.where(legal, logits, th.full_like(logits, MASKED_LOGIT)), dim=1)
        return probs, values


def export_onnx(model_path: str, dest: str | None = None, opset_version: int = 17) -> str:
    """Export a saved MaskablePPO to ONNX with input `input`, outputs `dist` and `values`."""
    dest = dest or f"{model_path.removesuffix('.zip')}-probdist.onnx"
    model = MaskablePPO.load(model_path, device="cpu")
    onnx_policy = OnnxableMaskableACPolicy(model.policy)
    dummy_input = th.zeros(1, *model.observation_space.shape)
    dummy_input[:, HAND] = 1.0
    th.onnx.export(
        onnx_policy,
        dummy_input,
        dest,
        opset_version=opset_version,
        input_names=["input"],
        output_names=["dist", "values"],
        dynamic_axes={"input": {0: "batch"}, "dist": {0: "batch"}, "values": {0: "batch"}},
    )
    return dest
