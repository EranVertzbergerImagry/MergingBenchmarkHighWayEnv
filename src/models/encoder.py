"""The DQN's ego-attention encoder as a Stable-Baselines3 feature extractor.

``EgoAttentionExtractor`` is rl-agents' ``EgoAttentionNetwork`` (configured by ``model_conf.json``) without its
output MLP: ego embedding + others embedding + ``EgoAttention``, i.e. ``forward_attention``. It maps an observation
(batch, vehicles, features) to the attended ego feature (batch, attention_layer.feature_size), 64-d by default.
The output MLP of the DQN ([64, 64]) becomes the hidden layers of each SB3 actor / critic head (``net_arch``).

The trunk's parameter names are those of the DQN's ``value_net``, so the trunk of a DQN checkpoint can be loaded
with ``load_dqn_trunk`` (used to prove the encoder is the same; Step 1 trains from scratch).
"""
import copy

import numpy as np
import torch
from rl_agents.agents.common.models import model_factory
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

DQN_HEAD_PREFIX = "output_layer."


def trunk_state_dict(state_dict):
    """Drop the DQN's output-MLP parameters from an ``EgoAttentionNetwork`` state dict."""
    return {k: v for k, v in state_dict.items() if not k.startswith(DQN_HEAD_PREFIX)}


class EgoAttentionExtractor(BaseFeaturesExtractor):

    def __init__(self, observation_space, model_cfg):
        cfg = copy.deepcopy(model_cfg)
        if cfg.get("type") != "EgoAttentionNetwork":
            raise ValueError(f"expected an EgoAttentionNetwork model config, got {cfg.get('type')}")
        cfg["in"] = int(np.prod(observation_space.shape))
        cfg["out"] = 1  # the output layer is built by rl-agents and then discarded
        trunk = model_factory(cfg)
        super().__init__(observation_space, features_dim=cfg["attention_layer"]["feature_size"])
        trunk.output_layer = nn.Identity()
        self.trunk = trunk

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        features, _ = self.trunk.forward_attention(observations)
        return features

    def get_attention_matrix(self, observations: torch.Tensor) -> torch.Tensor:
        """Ego attention weights, shape (batch, heads, 1, vehicles)."""
        return self.trunk.get_attention_matrix(observations)

    def load_dqn_trunk(self, dqn_state_dict):
        """Load the embedding + attention weights of a DQN ``value_net`` state dict (its output MLP is ignored)."""
        self.trunk.load_state_dict(trunk_state_dict(dqn_state_dict))
