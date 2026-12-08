"""Experiment 1 (stabilized PPO): BoundedMeanPolicy, learning-rate schedule, the ppo_v2 profile and PPO diagnostics."""
import csv
import json

import numpy as np
import pytest
import torch
from stable_baselines3.common.policies import ActorCriticPolicy, BasePolicy

import helpers as H
from src.common.config import continuous_profiles, load_config
from src.models.models import infer_algo, load_policy
from src.models.ppo_policies import BoundedMeanPolicy
from src.models.sb3_agents import LinearSchedule, build_sb3_agent, learning_rate_schedule, policy_class
from src.simulation.env_factory import make_env
from src.train import run_matrix
from src.train.sb3_callbacks import DIAG_FIELDS, PPODiagnosticsCallback, rollout_action_stats
from src.train.train_continuous import build_parser, run_name


@pytest.fixture
def v2():
    config = H.tiny_training_config("ppo_v2")
    env = make_env(config["env"])
    yield config, env
    env.close()


def _obs_batch(env, n=8):
    obs = []
    for seed in range(n):
        o, _ = env.reset(seed=200 + seed)
        obs.append(o)
    return torch.as_tensor(np.stack(obs), dtype=torch.float32)


def _latent(policy, obs):
    return policy.mlp_extractor.forward_actor(BasePolicy.extract_features(policy, obs, policy.pi_features_extractor))


# --- profile -------------------------------------------------------------------------------------------------
def test_ppo_v2_profile_loads():
    cfg = load_config(algo="ppo_v2")
    assert "ppo_v2" in continuous_profiles()
    assert cfg["profile"] == "ppo_v2" and cfg["agent"]["algo"] == "ppo"
    assert cfg["agent"]["policy_class"] == "BoundedMeanPolicy"
    assert cfg["agent"]["policy"]["log_std_init"] == -1.0
    # the 1M-step run (runs/matrix/2026-12-07_12-54-40_Improving_PPO): constant learning rate 1e-4
    assert cfg["agent"]["learning_rate_schedule"] == {"type": "linear", "initial": 1e-4, "final": 1e-4}


def test_ppo_v2_differs_from_ppo_only_in_the_planned_fields():
    base, v2 = load_config(algo="ppo"), load_config(algo="ppo_v2")
    assert v2["env"] == base["env"] and v2["evaluate"] == base["evaluate"]
    assert {k: v for k, v in v2["train"].items() if k != "total_timesteps"} == \
        {k: v for k, v in base["train"].items() if k != "total_timesteps"}
    assert v2["train"]["total_timesteps"] == 1_000_000
    assert v2["agent"]["model"] == base["agent"]["model"]
    assert {k: v for k, v in v2["agent"]["policy"].items() if k != "log_std_init"} == \
        {k: v for k, v in base["agent"]["policy"].items() if k != "log_std_init"}
    changed = {"learning_rate", "n_steps", "batch_size", "n_epochs", "target_kl", "clip_range"}
    hp, hp_base = v2["agent"]["hyperparameters"], base["agent"]["hyperparameters"]
    assert {k: v for k, v in hp.items() if k not in changed} == {k: v for k, v in hp_base.items() if k not in changed}
    assert (hp["n_steps"], hp["batch_size"], hp["n_epochs"], hp["target_kl"], hp["clip_range"]) == \
        (256, 512, 5, 0.0005, 0.05)
    assert "learning_rate" not in hp  # the schedule sets it
    assert {k: v for k, v in v2["agent"].items() if k not in ("policy_class", "learning_rate_schedule", "policy",
                                                                  "hyperparameters")} == \
        {k: v for k, v in base["agent"].items() if k not in ("policy", "hyperparameters")}


def test_profile_name_is_separate_from_the_algorithm():
    assert load_config(algo="ppo")["profile"] == "ppo"
    assert "profile" not in load_config()  # DQN config unchanged
    args = build_parser().parse_args(["--algo", "ppo_v2"])
    assert args.algo == "ppo_v2"
    config = H.continuous_test_config("ppo_v2")
    config["train"]["seed"] = 1
    config["description"] = "Improving PPO"
    assert run_name(config) == "ppo_v2_Improving_PPO_seed-01"


def test_matrix_accepts_the_profile():
    jobs = run_matrix.plan_jobs(["ppo_v2"], [1], sets=["description=exp", "notes=n"])
    assert jobs == [{"algo": "ppo_v2", "seed": 1, "name": "ppo_v2_exp_seed-01", "notes": "n"}]
    assert run_matrix.job_command(jobs[0], "out")[3:5] == ["--algo", "ppo_v2"]
    assert run_matrix.build_parser().parse_args(["--algos", "ppo_v2", "--seeds", "1-3"]).algos == ["ppo_v2"]


def test_infer_algo_reads_the_profile(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"profile": "ppo_v2", "agent": {"algo": "ppo"}}))
    assert infer_algo(tmp_path / "checkpoint-final.zip") == "ppo_v2"
    (tmp_path / "config.json").write_text(json.dumps({"agent": {"algo": "ppo"}}))  # run from before profiles
    assert infer_algo(tmp_path / "checkpoint-final.zip") == "ppo"


# --- policy class --------------------------------------------------------------------------------------------
def test_plain_ppo_builds_mlp_policy():
    config = H.tiny_training_config("ppo")
    env = make_env(config["env"])
    model = build_sb3_agent(config["agent"], env, seed=0).model
    env.close()
    assert type(model.policy) is ActorCriticPolicy
    assert model.learning_rate == config["agent"]["hyperparameters"]["learning_rate"]


@pytest.mark.parametrize("algo", ["sac", "td3"])
def test_bounded_mean_policy_is_ppo_only(algo):
    config = H.continuous_test_config(algo)
    config["agent"]["policy_class"] = "BoundedMeanPolicy"
    with pytest.raises(ValueError):
        policy_class(config["agent"])
    env = make_env(config["env"])
    with pytest.raises(ValueError):
        build_sb3_agent(config["agent"], env)
    env.close()


def test_unknown_policy_class_raises():
    with pytest.raises(ValueError):
        policy_class({"algo": "ppo", "policy_class": "CnnPolicy"})


def test_bounded_mean_policy_rejects_sde(v2):
    config, env = v2
    config["agent"]["hyperparameters"]["use_sde"] = True
    with pytest.raises(ValueError):
        build_sb3_agent(config["agent"], env, seed=0)


def test_mean_stays_bounded_with_huge_weights(v2):
    config, env = v2
    policy = build_sb3_agent(config["agent"], env, seed=0).model.policy
    assert isinstance(policy, BoundedMeanPolicy)
    with torch.no_grad():
        policy.action_net.weight.mul_(1000.0)
        policy.action_net.bias.fill_(50.0)
        obs = _obs_batch(env)
        mean = policy.get_distribution(obs).distribution.mean
        raw = policy.action_net(_latent(policy, obs))
    assert raw.abs().max() > 10  # the unbounded mean would be far outside the action space
    assert mean.min() >= -1.0 and mean.max() <= 1.0
    actions, _ = policy.predict(obs.numpy(), deterministic=True)
    assert np.all(np.abs(actions) <= 1.0)


def test_initial_std(v2):
    config, env = v2
    policy = build_sb3_agent(config["agent"], env, seed=0).model.policy
    assert torch.exp(policy.log_std).item() == pytest.approx(np.exp(-1.0), abs=1e-6)
    dist = policy.get_distribution(_obs_batch(env, 2))
    np.testing.assert_allclose(dist.distribution.stddev.detach().numpy(), np.exp(-1.0), atol=1e-6)


def test_log_prob_gradient_reaches_action_net(v2):
    config, env = v2
    policy = build_sb3_agent(config["agent"], env, seed=0).model.policy
    obs = _obs_batch(env, 4)
    _, log_prob, _ = policy.evaluate_actions(obs, torch.full((4, 1), 0.5))
    log_prob.sum().backward()
    assert policy.action_net.weight.grad is not None
    assert policy.action_net.weight.grad.abs().sum() > 0


# --- learning-rate schedule ----------------------------------------------------------------------------------
def test_linear_schedule():
    schedule = learning_rate_schedule({"type": "linear", "initial": 1e-4, "final": 0.0})
    assert isinstance(schedule, LinearSchedule)
    assert schedule(1.0) == pytest.approx(1e-4) and schedule(0.0) == 0.0 and schedule(0.5) == pytest.approx(5e-5)
    assert schedule(-0.15) == 0.0  # the last rollout overshoots total_timesteps: never a negative learning rate
    with pytest.raises(ValueError):
        learning_rate_schedule({"type": "cosine", "initial": 1e-4, "final": 0.0})


def test_schedule_overrides_the_learning_rate(v2):
    config, env = v2
    config["agent"]["hyperparameters"]["learning_rate"] = 0.5
    model = build_sb3_agent(config["agent"], env, seed=0).model
    schedule = config["agent"]["learning_rate_schedule"]
    assert model.lr_schedule(1.0) == pytest.approx(schedule["initial"])
    assert model.lr_schedule(0.0) == pytest.approx(schedule["final"])


def test_save_load_keeps_policy_schedule_and_actions(v2, tmp_path):
    config, env = v2
    agent = build_sb3_agent(config["agent"], env, seed=0)
    agent.model.learn(64)  # a real update, so the loaded weights aren't just the initialization
    agent.eval()
    path = agent.save(tmp_path / "agent.zip")
    # the plain ppo profile's agent config: the policy class and the schedule must come from the checkpoint
    loaded = load_policy(H.continuous_test_config("ppo")["agent"], path, env=None)
    assert isinstance(loaded.model.policy, BoundedMeanPolicy)
    assert isinstance(loaded.model.learning_rate, LinearSchedule)
    assert loaded.model.lr_schedule(1.0) == pytest.approx(1e-4)
    for obs in _obs_batch(env).numpy():
        np.testing.assert_array_equal(agent.act(obs), loaded.act(obs))


# --- diagnostics ---------------------------------------------------------------------------------------------
def test_rollout_action_stats():
    assert rollout_action_stats(np.ones((16, 4, 1))) == {"saturation_frac": 1.0, "sat_high_frac": 1.0}
    stats = rollout_action_stats(np.array([-3.0, -0.995, 0.0, 0.5, 0.99, 2.0]))  # clipped before counting
    assert stats["saturation_frac"] == pytest.approx(4 / 6) and stats["sat_high_frac"] == pytest.approx(2 / 6)


def test_diagnostics_callback_on_a_synthetic_buffer(v2, tmp_path):
    config, env = v2
    model = build_sb3_agent(config["agent"], env, seed=0).model
    model._setup_learn(100)  # creates the logger
    buffer = model.rollout_buffer
    buffer.observations[:] = _obs_batch(env, 1).numpy()
    buffer.actions[:] = 1.0
    cb = PPODiagnosticsCallback(tmp_path / "diag.csv")
    cb.init_callback(model)
    cb.on_training_start(locals(), globals())
    cb.on_rollout_end()
    values = model.logger.name_to_value
    assert values["diag/saturation_frac"] == 1.0 and values["diag/sat_high_frac"] == 1.0
    assert values["diag/policy_std"] == pytest.approx(np.exp(-1.0), abs=1e-6)
    assert -1.0 <= values["diag/mean_action_mean"] <= 1.0 and values["diag/mean_action_std"] == pytest.approx(0, abs=1e-6)
    model.policy.optimizer.step()  # stands in for one minibatch of the update
    cb.on_training_end()
    with open(tmp_path / "diag.csv") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == DIAG_FIELDS and len(rows) == 1
    minibatches = int(np.ceil(model.n_steps * model.n_envs / model.batch_size))
    assert float(rows[0]["saturation_frac"]) == 1.0
    assert float(rows[0]["epochs_completed"]) == pytest.approx(1 / minibatches)
    assert cb._hook is None  # the optimizer hook is removed
