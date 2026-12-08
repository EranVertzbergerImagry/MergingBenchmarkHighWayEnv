"""Experiment 2 (PPO with a tanh-squashed Gaussian): SquashedGaussianPPOPolicy, its distribution, the ppo_v3 profile
and its diagnostics. The numbered sections are the acceptance gates of EXP2_PPO_SQUASHED_GAUSSIAN.md."""
import copy
import csv
import math

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.vec_env import DummyVecEnv

import helpers as H
from src.common.config import continuous_profiles, load_config
from src.models.models import load_policy
from src.models.ppo_policies import (BoundedMeanPolicy, SquashedGaussianPPOPolicy, TanhLatentGaussianDistribution,
                                     tanh_log_det_jacobian)
from src.models.sb3_agents import build_sb3_agent, policy_class
from src.simulation.env_factory import make_env
from src.train.sb3_callbacks import (SQUASHED_DIAG_FIELDS, SquashedPPODiagnosticsCallback, rollout_action_stats,
                                     squashed_action_stats)


@pytest.fixture
def v3():
    config = H.tiny_training_config("ppo_v3")
    env = make_env(config["env"])
    yield config, env
    env.close()


def _obs_batch(env, n=8):
    obs = []
    for seed in range(n):
        o, _ = env.reset(seed=300 + seed)
        obs.append(o)
    return torch.as_tensor(np.stack(obs), dtype=torch.float32)


def _latent_mu(policy, obs):
    features = BasePolicy.extract_features(policy, obs, policy.pi_features_extractor)
    return policy.action_net(policy.mlp_extractor.forward_actor(features))


def _shift_mean(policy, bias):
    """Push the latent mean toward ``bias`` (near-boundary samples for |bias| >~ 3)."""
    with torch.no_grad():
        policy.action_net.bias.fill_(bias)


# --- profile -------------------------------------------------------------------------------------------------
def test_ppo_v3_profile_is_ppo_v2_with_the_squashed_policy():
    v2, v3 = load_config(algo="ppo_v2"), load_config(algo="ppo_v3")
    assert "ppo_v3" in continuous_profiles()
    assert v3["profile"] == "ppo_v3" and v3["agent"]["algo"] == "ppo"
    assert v3["agent"]["policy_class"] == "SquashedGaussianPPOPolicy"
    v3_as_v2 = copy.deepcopy(v3)
    v3_as_v2["profile"], v3_as_v2["agent"]["policy_class"] = "ppo_v2", "BoundedMeanPolicy"
    assert v3_as_v2 == v2


def test_ppo_v3_has_the_settings_of_the_1m_step_ppo_v2_run():
    agent = load_config(algo="ppo_v3")["agent"]
    hp = agent["hyperparameters"]
    assert agent["learning_rate_schedule"] == {"type": "linear", "initial": 1e-4, "final": 1e-4}  # constant
    assert (hp["clip_range"], hp["target_kl"], hp["ent_coef"]) == (0.05, 0.0005, 0.0)
    assert (agent["n_envs"], hp["n_steps"], hp["batch_size"], hp["n_epochs"]) == (16, 256, 512, 5)
    assert (hp["gamma"], hp["gae_lambda"], hp["vf_coef"], hp["max_grad_norm"]) == (0.95, 0.95, 0.5, 0.5)
    assert agent["policy"] == {"net_arch": [64, 64], "share_features_extractor": False, "log_std_init": -1.0}


@pytest.mark.parametrize("algo", ["sac", "td3"])
def test_squashed_policy_is_ppo_only(algo):
    config = H.continuous_test_config(algo)
    config["agent"]["policy_class"] = "SquashedGaussianPPOPolicy"
    with pytest.raises(ValueError):
        policy_class(config["agent"])


def test_squashed_policy_rejects_sde(v3):
    config, env = v3
    config["agent"]["hyperparameters"]["use_sde"] = True
    with pytest.raises(ValueError):
        build_sb3_agent(config["agent"], env, seed=0)


def test_policy_structure_and_initial_std(v3):
    config, env = v3
    policy = build_sb3_agent(config["agent"], env, seed=0).model.policy
    assert isinstance(policy, SquashedGaussianPPOPolicy) and not isinstance(policy, BoundedMeanPolicy)
    assert type(policy.action_dist) is TanhLatentGaussianDistribution
    assert policy.squash_output
    assert torch.exp(policy.log_std).item() == pytest.approx(math.exp(-1.0), abs=1e-6)
    assert policy.log_std.requires_grad


# --- gate 1: bounded actions, shapes, mapping to the target speed --------------------------------------------
@pytest.mark.parametrize("bias", [0.0, 4.0, -50.0])
def test_actions_are_bounded_and_deterministic_action_is_tanh_mu(v3, bias):
    config, env = v3
    policy = build_sb3_agent(config["agent"], env, seed=0).model.policy
    _shift_mean(policy, bias)
    obs = _obs_batch(env)
    with torch.no_grad():
        mu = _latent_mu(policy, obs).numpy()
        dist = policy.get_distribution(obs)
    np.testing.assert_allclose(dist.distribution.mean.detach().numpy(), mu, rtol=1e-6)  # raw mean, no tanh
    det, _ = policy.predict(obs.numpy(), deterministic=True)
    assert det.shape == (8, 1) and det.dtype == np.float32
    np.testing.assert_allclose(det, np.tanh(mu), rtol=1e-6, atol=1e-7)  # one tanh, not two
    for _ in range(20):
        sampled, _ = policy.predict(obs.numpy(), deterministic=False)
        assert sampled.shape == (8, 1) and np.all(np.abs(sampled) <= 1.0)
    single, _ = policy.predict(obs[0].numpy(), deterministic=True)
    assert single.shape == (1,)


def test_executed_action_maps_to_the_target_speed(v3):
    config, env = v3
    agent = build_sb3_agent(config["agent"], env, seed=0)
    agent.eval()
    obs, _ = env.reset(seed=5)
    action = agent.act(obs)
    env.step(action)
    action_type = env.unwrapped.action_type
    assert action_type.last_u == pytest.approx(float(action[0]))
    assert action_type.last_target_speed == pytest.approx((float(action[0]) + 1.0) / 2.0 * 9.0)


# --- gate 2: change-of-variables log probability ----------------------------------------------------------------
def _reference_log_prob(z, mu, sigma):
    """Independent float64 reference: log N(z; mu, sigma) - log sech^2(z), sech^2(z) = 4 / (e^z + e^-z)^2."""
    z, mu = np.asarray(z, np.float64), np.asarray(mu, np.float64)
    log_normal = -0.5 * ((z - mu) / sigma) ** 2 - math.log(sigma) - 0.5 * math.log(2 * math.pi)
    log_sech2 = math.log(4.0) - 2.0 * np.logaddexp(np.abs(z), -np.abs(z))
    return log_normal - log_sech2


def test_log_prob_matches_independent_reference():
    sigma = math.exp(-1.0)
    z = torch.tensor([[-30.0], [-12.0], [-5.0], [-1.0], [0.0], [0.3], [2.0], [6.0], [9.5], [15.0], [30.0]])
    mu = torch.full_like(z, 0.7)
    dist = TanhLatentGaussianDistribution(1).proba_distribution(mu, torch.full((1,), math.log(sigma)))
    log_prob = dist.log_prob(z).numpy()
    assert np.all(np.isfinite(log_prob))
    expected = _reference_log_prob(z.numpy().ravel(), 0.7, sigma)
    np.testing.assert_allclose(log_prob, expected, rtol=1e-5, atol=1e-4)


def test_log_prob_matches_torch_tanh_transform_for_interior_actions():
    z = torch.linspace(-3, 3, 41).reshape(-1, 1)
    mu, log_std = torch.full_like(z, -0.4), torch.full((1,), -1.0)
    ours = TanhLatentGaussianDistribution(1).proba_distribution(mu, log_std).log_prob(z)
    ref = torch.distributions.TransformedDistribution(torch.distributions.Normal(mu, log_std.exp()),
                                                      [torch.distributions.TanhTransform()])
    np.testing.assert_allclose(ours.numpy(), ref.log_prob(torch.tanh(z)).squeeze(-1).numpy(), rtol=1e-4, atol=1e-4)


def test_log_det_jacobian_is_stable():
    z = torch.tensor([-100.0, -20.0, 0.0, 20.0, 100.0])
    j = tanh_log_det_jacobian(z)
    assert torch.all(torch.isfinite(j))
    assert j[2].item() == pytest.approx(0.0, abs=1e-7)
    assert j[3].item() == pytest.approx(math.log(4.0) - 2 * 20.0, abs=1e-5)  # log sech^2(z) ~ log 4 - 2|z|
    assert j[0].item() == pytest.approx(j[4].item())


def test_entropy_estimate_is_below_the_latent_gaussian_entropy():
    torch.manual_seed(0)
    mu, log_std = torch.zeros(20000, 1), torch.full((1,), -1.0)
    dist = TanhLatentGaussianDistribution(1).proba_distribution(mu, log_std)
    gaussian = 0.5 + 0.5 * math.log(2 * math.pi) - 1.0
    estimate = dist.entropy().mean().item()
    # H(tanh z) = H(z) + E[log(1 - tanh(z)^2)] < H(z); at sigma = e^-1 the expectation is about -0.12
    assert estimate < gaussian
    expected = gaussian + float(np.mean(tanh_log_det_jacobian(torch.randn(200000) * math.exp(-1.0)).numpy()))
    assert estimate == pytest.approx(expected, abs=0.01)


# --- gates 3 and 4: rollout collection and the PPO ratio ------------------------------------------------------
class _RecordExecuted(gym.Wrapper):
    """Records every action the env receives."""

    def __init__(self, env, log):
        super().__init__(env)
        self.log = log

    def step(self, action):
        self.log.append(np.array(action, copy=True))
        return self.env.step(action)


class _Noop(BaseCallback):
    def _on_step(self):
        return True


def _collect(config, bias, n_envs=2):
    logs = [[] for _ in range(n_envs)]
    venv = DummyVecEnv([lambda i=i: _RecordExecuted(make_env(config["env"]), logs[i]) for i in range(n_envs)])
    model = build_sb3_agent(config["agent"], venv, seed=0).model
    _shift_mean(model.policy, bias)
    model._setup_learn(10_000)
    callback = _Noop()
    callback.init_callback(model)
    assert model.collect_rollouts(venv, callback, model.rollout_buffer, model.n_steps)
    executed = np.stack([np.stack(log) for log in logs], axis=1)  # (n_steps, n_envs, 1)
    venv.close()
    return model, executed


@pytest.mark.parametrize("bias", [0.0, 3.5])
def test_rollout_stores_the_latent_of_the_executed_action(v3, bias):
    config, _ = v3
    model, executed = _collect(config, bias)
    buffer = model.rollout_buffer
    assert executed.shape == buffer.actions.shape
    assert np.all(np.abs(executed) <= 1.0)
    np.testing.assert_array_equal(executed, model.policy.unscale_action(buffer.actions))
    np.testing.assert_array_equal(executed, np.tanh(buffer.actions))
    if bias:
        assert np.mean(np.abs(executed) > 0.99) > 0.3  # the test really covers near-boundary actions


@pytest.mark.parametrize("bias", [0.0, 3.5, 8.0])
def test_old_log_prob_matches_a_fresh_evaluation_and_the_ratio_is_one(v3, bias):
    config, _ = v3
    model, _ = _collect(config, bias)
    buffer, policy = model.rollout_buffer, model.policy
    obs = torch.as_tensor(buffer.observations.reshape(-1, *buffer.obs_shape))
    z = torch.as_tensor(buffer.actions.reshape(-1, buffer.action_dim))
    old = torch.as_tensor(buffer.log_probs.reshape(-1))
    with torch.no_grad():
        _, new, entropy = policy.evaluate_actions(obs, z)
    assert torch.all(torch.isfinite(old)) and torch.all(torch.isfinite(new)) and torch.all(torch.isfinite(entropy))
    np.testing.assert_allclose(new.numpy(), old.numpy(), rtol=1e-5, atol=1e-5)
    ratio = torch.exp(new - old)
    np.testing.assert_allclose(ratio.numpy(), 1.0, atol=1e-4)
    assert policy.nonfinite_log_probs == 0


# --- gate 5: gradients -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("z", [0.3, -1.5, 3.0, 8.0, -12.0])
def test_actor_gradients_are_finite_and_nonzero(v3, z):
    config, env = v3
    policy = build_sb3_agent(config["agent"], env, seed=0).model.policy
    obs = _obs_batch(env, 4)
    _, log_prob, _ = policy.evaluate_actions(obs, torch.full((4, 1), z))
    assert torch.all(torch.isfinite(log_prob))
    log_prob.sum().backward()
    for name, param in (("action_net.weight", policy.action_net.weight), ("action_net.bias", policy.action_net.bias),
                        ("log_std", policy.log_std)):
        assert param.grad is not None and torch.all(torch.isfinite(param.grad)), name
        assert param.grad.abs().sum() > 0, name
    actor_encoder = [p.grad for p in policy.pi_features_extractor.parameters() if p.grad is not None]
    assert actor_encoder and all(torch.all(torch.isfinite(g)) for g in actor_encoder)


def test_log_prob_gradient_wrt_mean_is_the_gaussian_one():
    """d log pi / d mu = (z - mu) / sigma^2: the Jacobian term has no parameter gradient (no double tanh on mu)."""
    mu = torch.tensor([[0.2], [5.0]], requires_grad=True)
    z = torch.tensor([[0.7], [9.0]])
    dist = TanhLatentGaussianDistribution(1).proba_distribution(mu, torch.full((1,), -1.0))
    dist.log_prob(z).sum().backward()
    np.testing.assert_allclose(mu.grad.numpy(), ((z - mu.detach()) / math.exp(-2.0)).numpy(), rtol=1e-5)


# --- gate 6: save / load / resume ---------------------------------------------------------------------------------
def test_save_load_and_resume(v3, tmp_path):
    config, env = v3
    agent = build_sb3_agent(config["agent"], env, seed=0)
    agent.model.learn(64)
    agent.eval()
    path = agent.save(tmp_path / "agent.zip")
    loaded = load_policy(H.continuous_test_config("ppo")["agent"], path, env=None)
    policy, loaded_policy = agent.model.policy, loaded.model.policy
    assert isinstance(loaded_policy, SquashedGaussianPPOPolicy) and loaded_policy.squash_output
    assert type(loaded_policy.action_dist) is TanhLatentGaussianDistribution
    torch.testing.assert_close(loaded_policy.log_std, policy.log_std)
    for key, value in policy.state_dict().items():
        torch.testing.assert_close(loaded_policy.state_dict()[key], value, msg=key)
    for obs in _obs_batch(env).numpy():
        np.testing.assert_array_equal(agent.act(obs), loaded.act(obs))

    # resume: training continues and the optimizer steps
    from src.models.sb3_agents import load_sb3_agent
    from src.train.train_continuous import make_training_vec_env
    venv = make_training_vec_env(config["env"], config["agent"]["n_envs"], "dummy")
    resumed = load_sb3_agent(config["agent"], path, env=venv)
    before = copy.deepcopy(resumed.model.policy.action_net.state_dict())
    steps_before = sum(s.get("step", torch.tensor(0)).item() for s in resumed.model.policy.optimizer.state.values())
    resumed.model.learn(64, reset_num_timesteps=False)
    venv.close()
    after = resumed.model.policy.action_net.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)
    steps_after = sum(s["step"].item() for s in resumed.model.policy.optimizer.state.values())
    assert steps_after > steps_before


# --- diagnostics ---------------------------------------------------------------------------------------------------
def test_squashed_action_stats():
    stats = squashed_action_stats(np.array([0.0, 4.0, -4.0, 1.0]), np.array([0.0, 20.0, -0.5, 3.0]))
    assert stats["latent_mu_gt3_frac"] == 0.5 and stats["latent_mu_max"] == 4.0 and stats["latent_mu_min"] == -4.0
    assert stats["det_action_sat_frac"] == 0.5
    assert stats["sampled_action_sat_frac"] == 0.5  # tanh(20) = 1, tanh(3) = 0.995
    assert stats["sampled_action_gt0999_count"] == 1 and stats["sampled_action_at_bound_count"] == 1
    assert rollout_action_stats(np.tanh(np.array([20.0, -20.0, 0.0])))["saturation_frac"] == pytest.approx(2 / 3)


def test_squashed_diagnostics_callback_on_a_synthetic_buffer(v3, tmp_path):
    config, env = v3
    model = build_sb3_agent(config["agent"], env, seed=0).model
    model._setup_learn(100)
    buffer = model.rollout_buffer
    buffer.observations[:] = _obs_batch(env, 1).numpy()
    buffer.actions[:] = 20.0  # latent: every executed action is tanh(20) = 1.0
    with torch.no_grad():
        obs = torch.as_tensor(buffer.observations.reshape(-1, *buffer.obs_shape))
        buffer.log_probs[:] = model.policy.get_distribution(obs).log_prob(
            torch.as_tensor(buffer.actions.reshape(-1, 1))).numpy().reshape(buffer.log_probs.shape)
    cb = SquashedPPODiagnosticsCallback(tmp_path / "diag.csv")
    cb.init_callback(model)
    cb.on_training_start(locals(), globals())
    cb.on_rollout_end()
    values = model.logger.name_to_value
    assert values["diag/saturation_frac"] == 1.0 and values["diag/sat_high_frac"] == 1.0
    assert values["diag/sampled_action_at_bound_count"] == buffer.actions.size
    assert values["diag/latent_sigma"] == pytest.approx(math.exp(-1.0), abs=1e-6)
    assert values["diag/nonfinite_old_log_prob"] == 0
    # one optimizer step stands in for the update
    _, log_prob, _ = model.policy.evaluate_actions(obs[:4], torch.full((4, 1), 0.5))
    model.policy.optimizer.zero_grad()
    (-log_prob.mean()).backward()
    model.policy.optimizer.step()
    model.logger.record("train/entropy_loss", -0.3)
    cb.on_training_end()
    with open(tmp_path / "diag.csv") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == SQUASHED_DIAG_FIELDS and len(rows) == 1
    row = rows[0]
    assert float(row["entropy_estimate"]) == pytest.approx(0.3)
    assert float(row["actor_grad_norm"]) > 0 and np.isfinite(float(row["actor_grad_norm"]))
    assert int(row["nonfinite_grad_steps"]) == 0 and int(row["nonfinite_log_prob"]) == 0
    assert int(row["nonfinite_ratio"]) == 0 and np.isfinite(float(row["post_update_ratio_max_dev"]))
    assert float(row["post_update_ratio_max_dev"]) > 0  # the step changed the policy
    assert cb._hook is None and cb._pre_hook is None
