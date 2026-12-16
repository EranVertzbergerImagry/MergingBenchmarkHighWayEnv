"""PPO machinery shared by the PPO profiles (ppo_v3, ppo_v4): profile naming, policy_class lookup,
learning-rate schedule, checkpoints and the base diagnostics callback."""
import csv
import json

import numpy as np
import pytest
import torch
from stable_baselines3.common.policies import ActorCriticPolicy

import helpers as H
from src.common.config import load_config
from src.models.models import infer_algo, load_policy
from src.models.ppo_policies import SquashedGaussianPPOPolicy
from src.models.sb3_agents import LinearSchedule, build_sb3_agent, learning_rate_schedule, policy_class
from src.simulation.env_factory import make_env
from src.train import run_matrix
from src.train.sb3_callbacks import DIAG_FIELDS, PPODiagnosticsCallback, rollout_action_stats
from src.train.train_continuous import build_parser, run_name


@pytest.fixture
def v3():
    config = H.tiny_training_config("ppo_v3")
    env = make_env(config["env"])
    yield config, env
    env.close()


def _obs_batch(env, n=8):
    obs = []
    for seed in range(n):
        o, _ = env.reset(seed=200 + seed)
        obs.append(o)
    return torch.as_tensor(np.stack(obs), dtype=torch.float32)


# --- profile name vs algorithm ---------------------------------------------------------------------------------
def test_profile_name_is_separate_from_the_algorithm():
    assert load_config(algo="ppo_v3")["profile"] == "ppo_v3"
    assert "profile" not in load_config()  # DQN config unchanged
    args = build_parser().parse_args(["--algo", "ppo_v4"])
    assert args.algo == "ppo_v4"
    config = H.continuous_test_config("ppo_v3")
    config["train"]["seed"] = 1
    config["description"] = "Improving PPO"
    assert run_name(config) == "ppo_v3_Improving_PPO_seed-01"


def test_matrix_accepts_the_profile():
    jobs = run_matrix.plan_jobs(["ppo_v4"], [1], sets=["description=exp", "notes=n"])
    assert jobs == [{"algo": "ppo_v4", "seed": 1, "name": "ppo_v4_exp_seed-01", "notes": "n"}]
    assert run_matrix.job_command(jobs[0], "out")[3:5] == ["--algo", "ppo_v4"]
    assert run_matrix.build_parser().parse_args(["--algos", "ppo_v3", "--seeds", "1-3"]).algos == ["ppo_v3"]


def test_infer_algo_reads_the_profile(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"profile": "ppo_v3", "agent": {"algo": "ppo"}}))
    assert infer_algo(tmp_path / "checkpoint-final.zip") == "ppo_v3"
    (tmp_path / "config.json").write_text(json.dumps({"agent": {"algo": "ppo"}}))  # run from before profiles
    assert infer_algo(tmp_path / "checkpoint-final.zip") == "ppo"


# --- policy class ----------------------------------------------------------------------------------------------
def test_ppo_without_policy_class_builds_the_mlp_policy():
    config = H.tiny_training_config("ppo_v3")
    del config["agent"]["policy_class"]
    env = make_env(config["env"])
    model = build_sb3_agent(config["agent"], env, seed=0).model
    env.close()
    assert type(model.policy) is ActorCriticPolicy


def test_unknown_policy_class_raises():
    with pytest.raises(ValueError):
        policy_class({"algo": "ppo", "policy_class": "CnnPolicy"})
    with pytest.raises(ValueError):
        policy_class({"algo": "ppo", "policy_class": "BoundedMeanPolicy"})  # removed together with ppo_v2


# --- learning-rate schedule ------------------------------------------------------------------------------------
def test_linear_schedule():
    schedule = learning_rate_schedule({"type": "linear", "initial": 1e-4, "final": 0.0})
    assert isinstance(schedule, LinearSchedule)
    assert schedule(1.0) == pytest.approx(1e-4) and schedule(0.0) == 0.0 and schedule(0.5) == pytest.approx(5e-5)
    assert schedule(-0.15) == 0.0  # the last rollout overshoots total_timesteps: never a negative learning rate
    with pytest.raises(ValueError):
        learning_rate_schedule({"type": "cosine", "initial": 1e-4, "final": 0.0})


def test_schedule_overrides_the_learning_rate(v3):
    config, env = v3
    config["agent"]["hyperparameters"]["learning_rate"] = 0.5
    model = build_sb3_agent(config["agent"], env, seed=0).model
    schedule = config["agent"]["learning_rate_schedule"]
    assert model.lr_schedule(1.0) == pytest.approx(schedule["initial"])
    assert model.lr_schedule(0.0) == pytest.approx(schedule["final"])


def test_save_load_keeps_policy_schedule_and_actions(v3, tmp_path):
    config, env = v3
    agent = build_sb3_agent(config["agent"], env, seed=0)
    agent.model.learn(64)  # a real update, so the loaded weights aren't just the initialization
    agent.eval()
    path = agent.save(tmp_path / "agent.zip")
    # an agent config without policy class / schedule: both must come from the checkpoint
    bare = {k: v for k, v in config["agent"].items() if k not in ("policy_class", "learning_rate_schedule")}
    loaded = load_policy(bare, path, env=None)
    assert isinstance(loaded.model.policy, SquashedGaussianPPOPolicy)
    assert isinstance(loaded.model.learning_rate, LinearSchedule)
    assert loaded.model.lr_schedule(1.0) == pytest.approx(1e-4)
    for obs in _obs_batch(env).numpy():
        np.testing.assert_array_equal(agent.act(obs), loaded.act(obs))


# --- base diagnostics ------------------------------------------------------------------------------------------
def test_rollout_action_stats():
    assert rollout_action_stats(np.ones((16, 4, 1))) == {"saturation_frac": 1.0, "sat_high_frac": 1.0}
    stats = rollout_action_stats(np.array([-3.0, -0.995, 0.0, 0.5, 0.99, 2.0]))  # clipped before counting
    assert stats["saturation_frac"] == pytest.approx(4 / 6) and stats["sat_high_frac"] == pytest.approx(2 / 6)


def test_diagnostics_callback_on_a_synthetic_buffer(v3, tmp_path):
    config, env = v3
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
