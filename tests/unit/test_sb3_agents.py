"""SAC / TD3 / PPO agents on the ego-attention encoder: construction, interface, checkpoints, reproducibility."""
import numpy as np
import pytest
import torch

import helpers as H
from src.models.encoder import EgoAttentionExtractor
from src.models.models import ChecksumError, load_policy
from src.models.sb3_agents import actor_extractor, build_sb3_agent, critic_extractors, load_sb3_agent
from src.simulation.env_factory import make_env

ALGOS = H.CONTINUOUS_ALGOS


@pytest.fixture(params=ALGOS)
def setup(request):
    config = H.tiny_training_config(request.param)
    env = make_env(config["env"])
    yield request.param, config, env
    env.close()


def _params(agent):
    return torch.cat([p.detach().flatten().cpu() for p in agent.model.policy.parameters()])


def _observations(env, n=10):
    obs = []
    for seed in range(n):
        o, _ = env.reset(seed=100 + seed)
        obs.append(o)
    return obs


def test_uses_separate_ego_attention_encoders(setup):
    algo, config, env = setup
    agent = build_sb3_agent(config["agent"], env, seed=0)
    actor, critics = actor_extractor(agent.model), critic_extractors(agent.model)
    assert isinstance(actor, EgoAttentionExtractor)
    assert all(isinstance(c, EgoAttentionExtractor) and c is not actor for c in critics)
    assert agent.algo == algo.split("_")[0]


def test_profile_hyperparameters_are_applied(setup):
    algo, config, env = setup
    model = build_sb3_agent(config["agent"], env, seed=0).model
    assert model.gamma == 0.95
    for key, value in config["agent"]["hyperparameters"].items():
        if key == "ent_coef" and value == "auto":
            continue
        actual = getattr(model, key)
        if key in ("learning_rate", "clip_range") and callable(actual):
            actual = actual(1.0)
        if key == "train_freq":
            actual = actual.frequency
        assert actual == pytest.approx(value), key
    if algo == "td3":
        assert model.action_noise is not None
        np.testing.assert_allclose(model.action_noise._sigma, [config["agent"]["action_noise"]["sigma"]])


def test_head_architecture_mirrors_dqn_output_mlp(setup):
    algo, config, env = setup
    model = build_sb3_agent(config["agent"], env, seed=0).model
    linear_sizes = [m.out_features for m in model.policy.actor.latent_pi if isinstance(m, torch.nn.Linear)] \
        if algo == "sac" else None
    if algo == "sac":
        assert linear_sizes == [64, 64]
    assert model.policy.net_arch in ([64, 64], {"pi": [64, 64], "qf": [64, 64]}, {"pi": [64, 64], "vf": [64, 64]})


def test_act_shape_bounds_and_determinism(setup):
    _, config, env = setup
    agent = build_sb3_agent(config["agent"], env, seed=0).eval()
    for obs in _observations(env):
        actions = [agent.act(obs) for _ in range(3)]
        assert actions[0].shape == (1,) and actions[0].dtype == np.float32
        assert -1.0 <= actions[0][0] <= 1.0
        np.testing.assert_array_equal(actions[0], actions[1])
        np.testing.assert_array_equal(actions[0], actions[2])


def test_attention_shape(setup):
    _, config, env = setup
    agent = build_sb3_agent(config["agent"], env, seed=0)
    assert agent.attention(_observations(env, 1)[0]).shape == (2, 1, 15)


def test_short_training_runs_and_is_reproducible(setup):
    """A few hundred seeded steps on CPU: every update path runs and two runs give identical weights."""
    _, config, _ = setup
    weights = []
    for _ in range(2):
        env = make_env(config["env"])
        env.reset(seed=0)
        agent = build_sb3_agent(config["agent"], env, seed=0)
        before = _params(agent)
        agent.model.learn(96)
        weights.append(_params(agent))
        env.close()
    assert not torch.equal(before, weights[0])  # learning happened
    assert torch.equal(weights[0], weights[1])


def test_different_seeds_give_different_weights(setup):
    _, config, env = setup
    a = build_sb3_agent(config["agent"], env, seed=0)
    b = build_sb3_agent(config["agent"], env, seed=1)
    assert not torch.equal(_params(a), _params(b))


def test_save_load_roundtrip_with_checksum(setup, tmp_path):
    _, config, env = setup
    agent = build_sb3_agent(config["agent"], env, seed=0).eval()
    path = agent.save(tmp_path / "agent.zip")
    assert (tmp_path / "agent.zip.sha256").exists()
    loaded = load_policy(config["agent"], path, env=None)
    for obs in _observations(env):
        np.testing.assert_array_equal(agent.act(obs), loaded.act(obs))
    with open(path, "ab") as f:
        f.write(b"corrupted")
    with pytest.raises(ChecksumError):
        load_sb3_agent(config["agent"], path)


def test_save_requires_zip(tmp_path):
    config = H.tiny_training_config("sac")
    env = make_env(config["env"])
    with pytest.raises(ValueError):
        build_sb3_agent(config["agent"], env, seed=0).save(tmp_path / "agent.tar")
    env.close()


def test_load_policy_dispatch(tmp_path):
    with pytest.raises(ValueError):
        load_policy({}, tmp_path / "x.pt", env=None)


def test_unknown_algo_raises():
    config = H.continuous_test_config("sac")
    config["agent"]["algo"] = "a3c"
    env = make_env(config["env"])
    with pytest.raises(ValueError):
        build_sb3_agent(config["agent"], env)
    env.close()


def test_agent_runs_through_the_evaluation_pipeline(setup, tmp_path):
    """Same evaluation code as the DQN: run_evaluation only needs act() / eval()."""
    from src.evaluate.evaluate import run_evaluation
    _, config, env = setup
    agent = build_sb3_agent(config["agent"], env, seed=0)
    rows = run_evaluation(config["env"], agent, episodes=3, seed_base=10_000)
    assert len(rows) == 3 and all(r["outcome"] in ("arrived", "crashed", "stall") for r in rows)
    assert rows == run_evaluation(config["env"], agent, episodes=3, seed_base=10_000)
