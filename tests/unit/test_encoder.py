"""EgoAttentionExtractor = the DQN's ego-attention trunk as an SB3 feature extractor."""
import numpy as np
import pytest
import torch
from gymnasium import spaces

import helpers as H
from src.models.encoder import EgoAttentionExtractor, trunk_state_dict

OBS_SPACE = spaces.Box(-np.inf, np.inf, (15, 9), np.float32)


@pytest.fixture
def extractor(ref_config):
    torch.manual_seed(0)
    return EgoAttentionExtractor(OBS_SPACE, ref_config["agent"]["model"]).eval()


def _obs(n, seed=0):
    obs, _ = H.random_observations(n, seed)
    return torch.tensor(obs)


@pytest.mark.parametrize("batch", [1, 7])
def test_output_shape(extractor, batch):
    assert extractor.features_dim == 64
    assert extractor(_obs(batch)).shape == (batch, 64)


def test_no_dqn_head_left(extractor):
    assert not any(k.startswith("output_layer.") for k in extractor.trunk.state_dict())


def test_permutation_invariance_over_other_vehicles(extractor):
    x = _obs(16)
    perm = torch.cat([torch.tensor([0]), 1 + torch.randperm(14, generator=torch.Generator().manual_seed(1))])
    with torch.no_grad():
        torch.testing.assert_close(extractor(x), extractor(x[:, perm]), atol=1e-6, rtol=0)


def test_absent_vehicles_do_not_matter(extractor):
    x = _obs(16)
    noisy = x.clone()
    absent = noisy[:, :, 0] < 0.5
    noisy[absent] = torch.randn(int(absent.sum()), 9) * 5
    noisy[:, :, 0][absent] = 0.0
    with torch.no_grad():
        torch.testing.assert_close(extractor(x), extractor(noisy), atol=1e-6, rtol=0)


def test_gradients_reach_every_trunk_parameter(extractor):
    extractor.train()
    extractor(_obs(8)).pow(2).sum().backward()
    for name, p in extractor.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_rejects_other_model_types(ref_config):
    cfg = dict(ref_config["agent"]["model"], type="MultiLayerPerceptron")
    with pytest.raises(ValueError):
        EgoAttentionExtractor(OBS_SPACE, cfg)


def test_same_encoder_as_the_reference_dqn(extractor, ref_agent):
    """Loaded with the reference DQN's trunk weights, the extractor computes exactly the DQN's attended feature
    and attention matrix, on synthetic and on real observations."""
    agent, env = ref_agent
    net = agent.value_net
    assert sum(p.numel() for p in extractor.parameters()) == sum(
        v.numel() for v in trunk_state_dict(net.state_dict()).values())
    extractor.load_dqn_trunk(net.state_dict())
    real = []
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        real.append(obs)
        for _ in range(3):
            obs, *_ = env.step(1)
            real.append(obs)
    for x in (_obs(200), torch.tensor(np.stack(real))):
        x = x.to(agent.device)
        with torch.no_grad():
            expected, expected_att = net.forward_attention(x)
            torch.testing.assert_close(extractor.to(agent.device)(x), expected, atol=1e-6, rtol=0)
            torch.testing.assert_close(extractor.get_attention_matrix(x), expected_att, atol=1e-6, rtol=0)
