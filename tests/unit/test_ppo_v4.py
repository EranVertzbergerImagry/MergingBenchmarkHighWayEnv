"""Experiment 3 (PPO v4, state-dependent exploration): StateDependentStdSquashedGaussianPPOPolicy, the ppo_v4 profile,
its diagnostics and the architecture audit. See PPO_V4_STATE_DEPENDENT_STD.md."""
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
from src.models.policy_diagnostics import (DISTRIBUTION_STAT_KEYS, distribution_stats, probe_observations,
                                           squashed_policy_params)
from src.models.ppo_policies import (SquashedGaussianPPOPolicy, StateDependentStdSquashedGaussianPPOPolicy,
                                     TanhLatentGaussianDistribution, tanh_log_det_jacobian)
from src.models.sb3_agents import build_sb3_agent, load_sb3_agent, policy_class
from src.simulation.env_factory import make_env
from src.train.sb3_callbacks import (SQUASHED_DIAG_FIELDS, STATE_STD_DIAG_FIELDS, PPODiagnosticsCallback,
                                     SquashedPPODiagnosticsCallback, StateDependentPPODiagnosticsCallback)

POLICY = StateDependentStdSquashedGaussianPPOPolicy


@pytest.fixture
def v4():
    config = H.tiny_training_config("ppo_v4")
    env = make_env(config["env"])
    yield config, env
    env.close()


def _policy(config, env, seed=0):
    return build_sb3_agent(config["agent"], env, seed=seed).model.policy


def _obs_batch(env, n=8):
    obs = []
    for seed in range(n):
        o, _ = env.reset(seed=300 + seed)
        for _ in range(seed % 4):  # different driving states, not only episode starts
            o, *_ = env.step(np.array([0.0], dtype=np.float32))
        obs.append(o)
    return torch.as_tensor(np.stack(obs), dtype=torch.float32)


def _latent(policy, obs):
    features = BasePolicy.extract_features(policy, obs, policy.pi_features_extractor)
    return policy.mlp_extractor.forward_actor(features)


def _mu_log_std(policy, obs):
    latent = _latent(policy, obs)
    return policy.action_net(latent), policy.latent_log_std(latent)


def _make_std_state_dependent(policy, scale=3.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        policy.log_std_net.weight.copy_(torch.randn(policy.log_std_net.weight.shape, generator=g) * scale)


# --- profile and registration ------------------------------------------------------------------------------------
def test_ppo_v4_profile_is_ppo_v3_with_only_the_policy_changed():
    v3, v4 = load_config(algo="ppo_v3"), load_config(algo="ppo_v4")
    assert "ppo_v4" in continuous_profiles()
    assert v4["profile"] == "ppo_v4" and v4["agent"]["policy_class"] == "StateDependentStdSquashedGaussianPPOPolicy"
    assert v4["agent"]["policy"]["log_std_bounds"] == [-5.0, 2.0]
    v4_as_v3 = copy.deepcopy(v4)
    v4_as_v3["profile"], v4_as_v3["agent"]["policy_class"] = "ppo_v3", "SquashedGaussianPPOPolicy"
    del v4_as_v3["agent"]["policy"]["log_std_bounds"]
    assert v4_as_v3 == v3


@pytest.mark.parametrize("algo", ["sac", "td3"])
def test_v4_policy_is_ppo_only(algo):
    config = H.continuous_test_config(algo)
    config["agent"]["policy_class"] = "StateDependentStdSquashedGaussianPPOPolicy"
    with pytest.raises(ValueError):
        policy_class(config["agent"])


def test_invalid_bounds_are_rejected(v4):
    config, env = v4
    config["agent"]["policy"]["log_std_bounds"] = [2.0, -5.0]
    with pytest.raises(ValueError):
        build_sb3_agent(config["agent"], env, seed=0)


# --- structure, initialization -----------------------------------------------------------------------------------
def test_structure_no_state_independent_log_std(v4):
    config, env = v4
    policy = _policy(config, env)
    assert isinstance(policy, SquashedGaussianPPOPolicy) and type(policy.action_dist) is TanhLatentGaussianDistribution
    assert policy.squash_output and policy.log_std_bounds == (-5.0, 2.0)
    assert not hasattr(policy, "log_std")
    assert "log_std" not in policy.state_dict() and "log_std_net.weight" in policy.state_dict()
    assert policy.log_std_net.weight.shape == (1, 64) and policy.log_std_net.bias.shape == (1,)
    optimized = {id(p) for g in policy.optimizer.param_groups for p in g["params"]}
    assert optimized == {id(p) for p in policy.parameters()}
    assert id(policy.log_std_net.weight) in optimized and id(policy.log_std_net.bias) in optimized


def test_initial_log_std_is_minus_one_for_every_state(v4):
    config, env = v4
    policy = _policy(config, env)
    assert torch.all(policy.log_std_net.weight == 0) and policy.log_std_net.bias.item() == -1.0
    with torch.no_grad():
        dist = policy.get_distribution(_obs_batch(env))
    np.testing.assert_allclose(dist.distribution.stddev.numpy(), math.exp(-1.0), rtol=1e-6)
    assert dist.distribution.stddev.shape == (8, 1)


def test_same_seed_starts_from_the_v3_policy_and_rng_stream(v4):
    """v4 = v3 at initialization (same weights, same std) and the random stream after construction is unchanged."""
    config, env = v4
    v3_config = H.tiny_training_config("ppo_v3")
    p3 = _policy(v3_config, env)
    after3 = torch.rand(4)
    p4 = _policy(config, env)
    after4 = torch.rand(4)
    torch.testing.assert_close(after3, after4)
    sd3, sd4 = p3.state_dict(), p4.state_dict()
    assert set(sd4) - set(sd3) == {"log_std_net.weight", "log_std_net.bias"} and set(sd3) - set(sd4) == {"log_std"}
    for key in set(sd3) & set(sd4):
        torch.testing.assert_close(sd3[key], sd4[key], msg=key)
    obs = _obs_batch(env)
    with torch.no_grad():
        d3, d4 = p3.get_distribution(obs).distribution, p4.get_distribution(obs).distribution
    torch.testing.assert_close(d3.mean, d4.mean)
    torch.testing.assert_close(d3.stddev, d4.stddev)


def test_log_std_depends_on_the_state_after_changing_the_head(v4):
    config, env = v4
    policy = _policy(config, env)
    _make_std_state_dependent(policy)
    with torch.no_grad():
        _, log_std = _mu_log_std(policy, _obs_batch(env))
        dist_std = policy.get_distribution(_obs_batch(env)).distribution.stddev
    assert log_std.shape == (8, 1)
    assert log_std.std().item() > 0.05  # different states, different std
    torch.testing.assert_close(dist_std, log_std.exp())


@pytest.mark.parametrize("bias, expected", [(10.0, 2.0), (-10.0, -5.0), (0.5, 0.5)])
def test_log_std_is_clamped_to_the_bounds(v4, bias, expected):
    config, env = v4
    policy = _policy(config, env)
    with torch.no_grad():
        policy.log_std_net.bias.fill_(bias)
        _, log_std = _mu_log_std(policy, _obs_batch(env))
    np.testing.assert_allclose(log_std.numpy(), expected, rtol=1e-6)


def test_custom_bounds(v4):
    config, env = v4
    config["agent"]["policy"]["log_std_bounds"] = [-3.0, -0.5]
    policy = _policy(config, env)
    with torch.no_grad():
        policy.log_std_net.bias.fill_(1.0)
        _, log_std = _mu_log_std(policy, _obs_batch(env))
    np.testing.assert_allclose(log_std.numpy(), -0.5)


# --- bounded actions; deterministic action ---------------------------------------------------------------------------
@pytest.mark.parametrize("mean_bias, std_bias", [(0.0, -1.0), (4.0, 2.0), (-50.0, 2.0), (12.0, -5.0)])
def test_actions_are_bounded_and_deterministic_is_tanh_mu(v4, mean_bias, std_bias):
    config, env = v4
    policy = _policy(config, env)
    _make_std_state_dependent(policy, scale=1.0)
    with torch.no_grad():
        policy.action_net.bias.fill_(mean_bias)
        policy.log_std_net.bias.fill_(std_bias)
    obs = _obs_batch(env)
    with torch.no_grad():
        mu, _ = _mu_log_std(policy, obs)
    det, _ = policy.predict(obs.numpy(), deterministic=True)
    assert det.shape == (8, 1) and det.dtype == np.float32
    np.testing.assert_allclose(det, np.tanh(mu.numpy()), rtol=1e-6, atol=1e-7)
    for _ in range(20):
        sampled, _ = policy.predict(obs.numpy(), deterministic=False)
        assert np.all(np.isfinite(sampled)) and np.all(np.abs(sampled) <= 1.0)
    # extreme latents straight through the squash
    assert np.all(np.abs(policy.unscale_action(np.array([[-1e4], [-30.0], [0.0], [30.0], [1e4]],
                                                        dtype=np.float32))) <= 1.0)


# --- log probability -------------------------------------------------------------------------------------------------
def test_log_prob_matches_normal_minus_tanh_jacobian_with_state_dependent_std(v4):
    config, env = v4
    policy = _policy(config, env)
    _make_std_state_dependent(policy)
    obs = _obs_batch(env)
    z = torch.tensor([[-30.0], [-9.5], [-2.0], [0.0], [0.4], [3.0], [12.0], [40.0]])
    with torch.no_grad():
        mu, log_std = _mu_log_std(policy, obs)
        ours = policy.get_distribution(obs).log_prob(z).numpy()
    z64, mu64, std64 = (x.double() for x in (z, mu, log_std.exp()))
    log_normal = torch.distributions.Normal(mu64, std64).log_prob(z64)
    log_sech2 = math.log(4.0) - 2.0 * torch.logaddexp(z64.abs(), -z64.abs())  # stable log(1 - tanh(z)^2)
    expected = (log_normal - log_sech2).squeeze(-1).numpy()
    assert np.all(np.isfinite(ours))
    np.testing.assert_allclose(ours, expected, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(tanh_log_det_jacobian(z).double().numpy(), log_sech2.numpy(), atol=1e-5)


def test_log_prob_gradients_reach_the_std_head(v4):
    """d log pi / d log_std = ((z - mu) / sigma)^2 - 1: the Jacobian term is parameter-free."""
    config, env = v4
    policy = _policy(config, env)
    obs = _obs_batch(env, 4)
    z = torch.tensor([[0.3], [-1.5], [3.0], [8.0]])
    _, log_prob, _ = policy.evaluate_actions(obs, z)
    log_prob.sum().backward()
    with torch.no_grad():
        mu, log_std = _mu_log_std(policy, obs)
    expected_bias_grad = (((z - mu) / log_std.exp()) ** 2 - 1.0).sum()
    assert policy.log_std_net.bias.grad.item() == pytest.approx(expected_bias_grad.item(), rel=1e-4)
    assert torch.all(torch.isfinite(policy.log_std_net.weight.grad)) and policy.log_std_net.weight.grad.abs().sum() > 0


# --- SB3 entry points agree --------------------------------------------------------------------------------------------
def test_forward_evaluate_get_distribution_predict_agree(v4):
    config, env = v4
    policy = _policy(config, env)
    _make_std_state_dependent(policy)
    obs = _obs_batch(env)
    with torch.no_grad():
        mu, log_std = _mu_log_std(policy, obs)
        dist = policy.get_distribution(obs)
        torch.testing.assert_close(dist.distribution.mean, mu)
        torch.testing.assert_close(dist.distribution.stddev, log_std.exp())

        z_det, values, lp_det = policy(obs, deterministic=True)
        torch.testing.assert_close(z_det, mu)
        torch.testing.assert_close(policy._predict(obs, deterministic=True), mu)
        torch.testing.assert_close(lp_det, dist.log_prob(z_det))

        torch.manual_seed(7)
        z, _, lp = policy(obs)
        torch.manual_seed(7)
        torch.testing.assert_close(policy._predict(obs, deterministic=False), z)
        v_eval, lp_eval, entropy = policy.evaluate_actions(obs, z)
        torch.testing.assert_close(lp_eval, lp)
        torch.testing.assert_close(lp_eval, dist.log_prob(z))
        torch.testing.assert_close(v_eval, values)
        assert torch.all(torch.isfinite(entropy))
    torch.manual_seed(7)
    executed, _ = policy.predict(obs.numpy(), deterministic=False)
    np.testing.assert_allclose(executed, np.tanh(z.numpy()), rtol=1e-6, atol=1e-7)


# --- rollout, PPO ratio, optimization step ----------------------------------------------------------------------------
class _RecordExecuted(gym.Wrapper):
    def __init__(self, env, log):
        super().__init__(env)
        self.log = log

    def step(self, action):
        self.log.append(np.array(action, copy=True))
        return self.env.step(action)


class _Noop(BaseCallback):
    def _on_step(self):
        return True


@pytest.mark.parametrize("mean_bias, std_bias", [(0.0, -1.0), (3.5, 1.5)])
def test_rollout_stores_latents_and_old_log_probs_match(v4, mean_bias, std_bias):
    config, _ = v4
    logs = [[], []]
    venv = DummyVecEnv([lambda i=i: _RecordExecuted(make_env(config["env"]), logs[i]) for i in range(2)])
    model = build_sb3_agent(config["agent"], venv, seed=0).model
    policy = model.policy
    _make_std_state_dependent(policy, scale=1.0)
    with torch.no_grad():
        policy.action_net.bias.fill_(mean_bias)
        policy.log_std_net.bias.fill_(std_bias)
    model._setup_learn(10_000)
    callback = _Noop()
    callback.init_callback(model)
    assert model.collect_rollouts(venv, callback, model.rollout_buffer, model.n_steps)
    executed = np.stack([np.stack(log) for log in logs], axis=1)
    venv.close()
    buffer = model.rollout_buffer
    np.testing.assert_array_equal(executed, np.tanh(buffer.actions))
    assert np.all(np.abs(executed) <= 1.0)
    obs = torch.as_tensor(buffer.observations.reshape(-1, *buffer.obs_shape))
    z = torch.as_tensor(buffer.actions.reshape(-1, 1))
    old = torch.as_tensor(buffer.log_probs.reshape(-1))
    with torch.no_grad():
        _, new, _ = policy.evaluate_actions(obs, z)
    assert torch.all(torch.isfinite(old)) and torch.all(torch.isfinite(new))
    np.testing.assert_allclose(torch.exp(new - old).numpy(), 1.0, atol=1e-4)
    assert policy.nonfinite_log_probs == 0


def test_optimization_step_is_finite_and_moves_the_std_head(v4):
    config, env = v4
    policy = _policy(config, env)
    obs = _obs_batch(env)
    with torch.no_grad():
        z = policy.get_distribution(obs).sample()
        old = policy.get_distribution(obs).log_prob(z)
    advantages = torch.linspace(-1, 1, len(obs))
    values, log_prob, entropy = policy.evaluate_actions(obs, z)
    ratio = torch.exp(log_prob - old)
    loss = -torch.min(ratio * advantages, torch.clamp(ratio, 0.95, 1.05) * advantages).mean() \
        + 0.5 * (values.flatten() ** 2).mean()
    assert torch.isfinite(loss)
    policy.optimizer.zero_grad()
    loss.backward()
    for name, p in policy.named_parameters():
        assert p.grad is None or torch.all(torch.isfinite(p.grad)), name
    before = policy.log_std_net.bias.detach().clone()
    policy.optimizer.step()
    assert not torch.equal(before, policy.log_std_net.bias.detach())


def test_brief_learning_save_reload(v4, tmp_path):
    config, env = v4
    config["agent"]["policy"]["log_std_bounds"] = [-4.0, 1.5]  # non-default: must be restored from the checkpoint
    agent = build_sb3_agent(config["agent"], env, seed=0)
    agent.model.learn(96)
    policy = agent.model.policy
    for p in policy.parameters():
        assert torch.all(torch.isfinite(p))
    assert policy.log_std_net.weight.abs().sum() > 0  # the head was trained
    agent.eval()
    path = agent.save(tmp_path / "agent.zip")
    loaded = load_policy(H.continuous_test_config("ppo")["agent"], path, env=None)
    lp = loaded.model.policy
    assert type(lp) is POLICY and lp.log_std_bounds == (-4.0, 1.5) and lp.squash_output and not hasattr(lp, "log_std")
    assert set(lp.state_dict()) == set(policy.state_dict())
    for key, value in policy.state_dict().items():
        torch.testing.assert_close(lp.state_dict()[key], value, msg=key)
    obs = _obs_batch(env)
    for a, b in zip(squashed_policy_params(policy, obs), squashed_policy_params(lp, obs)):
        np.testing.assert_array_equal(a, b)
    for o in obs.numpy():
        np.testing.assert_array_equal(agent.act(o), loaded.act(o))

    # resume: the optimizer state includes the std head and training continues
    from src.train.train_continuous import make_training_vec_env
    venv = make_training_vec_env(config["env"], config["agent"]["n_envs"], "dummy")
    resumed = load_sb3_agent(config["agent"], path, env=venv)
    before = resumed.model.policy.log_std_net.bias.detach().clone()
    resumed.model.learn(64, reset_num_timesteps=False)
    venv.close()
    assert not torch.equal(before, resumed.model.policy.log_std_net.bias.detach())


# --- diagnostics -----------------------------------------------------------------------------------------------------
def test_distribution_stats():
    mu = np.array([0.0, 1.0, 2.0, 3.0])
    raw = np.array([-1.0, -6.0, 0.0, 3.0])
    log_std = np.clip(raw, -5.0, 2.0)
    actions = np.array([0.0, 0.96, -0.99, 0.5])
    s = distribution_stats(mu, raw, log_std, actions, (-5.0, 2.0))
    assert tuple(s) == DISTRIBUTION_STAT_KEYS
    assert s["mu_median"] == 1.5 and s["mu_mean"] == 1.5
    assert s["log_std_min"] == -5.0 and s["log_std_max"] == 2.0 and s["log_std_clamped_frac"] == 0.5
    assert s["std_median"] == pytest.approx(np.median(np.exp(log_std)))
    assert s["action_sat095_frac"] == 0.5
    assert s["nonfinite_mu"] == s["nonfinite_log_std"] == s["nonfinite_action"] == 0
    s = distribution_stats([np.nan, 1.0], [np.inf, 0.0], [np.inf, 0.0], [0.0, np.nan])
    assert (s["nonfinite_mu"], s["nonfinite_log_std"], s["nonfinite_action"]) == (1, 1, 1)
    assert s["mu_mean"] == 1.0 and s["log_std_clamped_frac"] == 0.0


def test_squashed_policy_params_for_v3_broadcasts_the_parameter():
    config = H.tiny_training_config("ppo_v3")
    env = make_env(config["env"])
    policy = _policy(config, env)
    mu, raw, log_std, std = squashed_policy_params(policy, _obs_batch(env).numpy())
    env.close()
    assert mu.shape == log_std.shape == (8, 1)
    np.testing.assert_allclose(std, math.exp(-1.0), rtol=1e-6)
    np.testing.assert_array_equal(raw, log_std)


def test_probe_observations_are_deterministic_and_varied(v4):
    config, _ = v4
    obs, labels, infos = probe_observations(config["env"], seeds=(0, 1))
    obs2, labels2, _ = probe_observations(config["env"], seeds=(0, 1))
    np.testing.assert_array_equal(obs, obs2)
    assert labels == labels2 and len(labels) == len(set(labels)) == len(obs) == 14
    speeds = {round(i["ego_speed"]) for i in infos}
    assert {0, 9} <= speeds  # stopped and fast states are both covered


def test_diagnostics_callback_choice(v4, tmp_path):
    from src.train.train_continuous import ppo_diagnostics_callback
    config, env = v4
    rng_before = np.random.get_state()[1].copy(), torch.random.get_rng_state().clone()
    cb = ppo_diagnostics_callback(_policy(config, env), config["env"], tmp_path)
    rng_after = np.random.get_state()[1], torch.random.get_rng_state()
    assert type(cb) is StateDependentPPODiagnosticsCallback and len(cb.probe_labels) == len(cb.probe_obs) == 28
    np.testing.assert_array_equal(rng_before[0], rng_after[0])
    assert torch.equal(rng_before[1], rng_after[1])
    v3 = H.tiny_training_config("ppo_v3")
    assert type(ppo_diagnostics_callback(_policy(v3, env), v3["env"], tmp_path)) is SquashedPPODiagnosticsCallback
    v2 = H.tiny_training_config("ppo_v2")
    assert type(ppo_diagnostics_callback(_policy(v2, env), v2["env"], tmp_path)) is PPODiagnosticsCallback


def test_state_dependent_diagnostics_callback_on_a_synthetic_buffer(v4, tmp_path):
    config, env = v4
    model = build_sb3_agent(config["agent"], env, seed=0).model
    _make_std_state_dependent(model.policy)
    model._setup_learn(100)
    buffer = model.rollout_buffer
    buffer.observations[:] = _obs_batch(env, 1).numpy()
    buffer.actions[:] = 20.0  # every executed action is tanh(20) = 1
    with torch.no_grad():
        obs = torch.as_tensor(buffer.observations.reshape(-1, *buffer.obs_shape))
        buffer.log_probs[:] = model.policy.get_distribution(obs).log_prob(
            torch.as_tensor(buffer.actions.reshape(-1, 1))).numpy().reshape(buffer.log_probs.shape)
    probe = _obs_batch(env)
    cb = StateDependentPPODiagnosticsCallback(tmp_path / "diag.csv", probe.numpy(), [f"p{i}" for i in range(8)],
                                              tmp_path / "probe.csv")
    cb.init_callback(model)
    cb.on_training_start(locals(), globals())
    cb.on_rollout_end()
    values = model.logger.name_to_value
    with torch.no_grad():
        _, log_std = _mu_log_std(model.policy, obs[:1])
        _, probe_log_std = _mu_log_std(model.policy, probe)
    assert values["diag/latent_sigma"] == pytest.approx(log_std.exp().item(), rel=1e-5)
    assert values["diag/policy_std"] == pytest.approx(log_std.exp().item(), rel=1e-5)
    assert values["diag/std_median"] == pytest.approx(log_std.exp().item(), rel=1e-5)
    assert values["diag/action_sat095_frac"] == 1.0 and values["diag/nonfinite_log_std"] == 0
    assert values["diag/probe_std_max"] == pytest.approx(probe_log_std.exp().max().item(), rel=1e-5)
    assert values["diag/probe_std_ratio"] > 1.0
    _, log_prob, _ = model.policy.evaluate_actions(obs[:4], torch.full((4, 1), 0.5))
    model.policy.optimizer.zero_grad()
    (-log_prob.mean()).backward()
    model.policy.optimizer.step()
    model.logger.record("train/entropy_loss", -0.3)
    cb.on_training_end()
    with open(tmp_path / "diag.csv") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == STATE_STD_DIAG_FIELDS and len(rows) == 1
    assert STATE_STD_DIAG_FIELDS[:len(SQUASHED_DIAG_FIELDS)] == SQUASHED_DIAG_FIELDS  # v3 columns first, unchanged
    row = rows[0]
    assert row["std"] == "nan"  # SB3 logs no train/std without a log_std parameter
    assert float(row["actor_grad_norm"]) > 0 and int(row["nonfinite_grad_steps"]) == 0
    with open(tmp_path / "probe.csv") as f:
        probe_rows = list(csv.reader(f))
    assert probe_rows[0] == ["rollout", "timesteps", *[f"p{i}" for i in range(8)]] and len(probe_rows) == 2
    np.testing.assert_allclose([float(v) for v in probe_rows[1][2:]], probe_log_std.exp().numpy().ravel(), rtol=1e-4)


# --- architecture audit ----------------------------------------------------------------------------------------------
def test_architecture_audit_counts():
    from src.debug.architecture_audit import audit
    v3, v4, sac = audit("ppo_v3"), audit("ppo_v4"), audit("sac")
    assert v4["classes"]["policy"] == "StateDependentStdSquashedGaussianPPOPolicy"
    assert v4["unique_trainable_total"] - v3["unique_trainable_total"] == 64  # +65 (head) - 1 (log_std)
    assert v4["actor"]["log_std_net (state-dependent head)"] == 65
    assert v3["actor"]["log_std (state-independent)"] == 1
    for r in (v3, v4):
        assert r["shared_actor_critic"] == 0 and r["unassigned"] == 0
        assert r["unique_trainable_total"] == r["optimized_total"] == r["actor"]["total"] + r["critic"]["total"]
        assert len(r["encoders"]) == 2  # separate actor / critic encoders
    assert v4["actor"]["total"] == sac["actor"]["total"]
    assert sac["unique_trainable_total"] == sac["optimized_total"] == sac["actor"]["total"] + sac["critic"]["total"]
    assert sac["target"] == sac["critic"]["total"] and not sac["target_in_optimizer"]
    assert len(sac["encoders"]) == 3
    assert sac["critic"]["q1 head (mlp + output)"] == sac["critic"]["q2 head (mlp + output)"]
