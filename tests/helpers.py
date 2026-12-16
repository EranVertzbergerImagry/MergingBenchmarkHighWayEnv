"""Constants and helpers shared by the golden recorder and the tests."""
import json

import gymnasium as gym
import numpy as np

from conftest import GOLDEN_DIR

# Golden scenario definitions. Changing any of these requires re-recording the goldens.
ENV_TRACE_SEEDS = range(10)
SPAWNS = {"south": 0, "random": None}
POLICY_TRACE_SEEDS = {"south": range(20), "random": range(10)}
EVAL_EPISODES, EVAL_SEED_BASE = 200, 10_000
RANDOM_EPISODES, RANDOM_SEED_BASE = 100, 20_000
TRAIN_EPISODES, TRAIN_SEED = 40, 0
WRAPPER_SAMPLES = 500

TRACE_FIELDS = ("obs", "actions", "rewards", "terminated", "truncated")


def test_config():
    """The default config from the src JSON files, forced to CPU (the goldens are CPU-deterministic)."""
    from src.common.config import load_config
    config = load_config()
    config["agent"]["device"] = "cpu"
    return config


def env_config_for(config, spawn):
    env_cfg = dict(config["env"])
    env_cfg["spawn_entry"] = SPAWNS[spawn]
    return env_cfg


def scripted_policy(seed):
    """Reproducible action sequence that does not depend on the environment."""
    rng = np.random.default_rng(1000 + seed)
    return lambda obs: int(rng.integers(3))


def q_recording_policy(impl, agent, sink):
    def policy(obs):
        sink.append(np.asarray(impl.q_values(agent, obs), dtype=np.float64))
        return impl.act(agent, obs)
    return policy


def flatten_trace(prefix, trace, out):
    for field in TRACE_FIELDS + ("q",):
        if field in trace:
            out[f"{prefix}/{field}"] = np.asarray(trace[field])
    for field in ("destination", "outcome"):
        out[f"{prefix}/{field}"] = np.array(trace[field])
    out[f"{prefix}/reward_sum"] = np.array(trace["reward"])
    out[f"{prefix}/steps"] = np.array(trace["steps"])


def load_npz(name):
    return np.load(GOLDEN_DIR / name, allow_pickle=False)


def load_json(name):
    with open(GOLDEN_DIR / name) as f:
        return json.load(f)


def save_json(name, data):
    with open(GOLDEN_DIR / name, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)


def assert_trace_equal(golden, prefix, trace, obs_atol=1e-6, q_atol=1e-5):
    assert str(golden[f"{prefix}/destination"]) == trace["destination"], prefix
    assert str(golden[f"{prefix}/outcome"]) == trace["outcome"], prefix
    assert int(golden[f"{prefix}/steps"]) == trace["steps"], prefix
    np.testing.assert_array_equal(golden[f"{prefix}/actions"], trace["actions"], err_msg=prefix)
    np.testing.assert_array_equal(golden[f"{prefix}/terminated"], trace["terminated"], err_msg=prefix)
    np.testing.assert_array_equal(golden[f"{prefix}/truncated"], trace["truncated"], err_msg=prefix)
    np.testing.assert_allclose(golden[f"{prefix}/rewards"], trace["rewards"], atol=1e-9, err_msg=prefix)
    np.testing.assert_allclose(golden[f"{prefix}/obs"], trace["obs"], atol=obs_atol, err_msg=prefix)
    if f"{prefix}/q" in golden:
        np.testing.assert_allclose(golden[f"{prefix}/q"], trace["q"], atol=q_atol, err_msg=prefix)


class DummyVehicle:
    destination_direction = np.zeros(2)


class DummyEnv(gym.Env):
    """Minimal env so EgoCentricWrapper can be driven with hand-made observations."""

    observation_space = gym.spaces.Box(-np.inf, np.inf, (15, 9), np.float32)
    action_space = gym.spaces.Discrete(3)

    def __init__(self):
        self.vehicle = DummyVehicle()


def random_observations(n, seed=0):
    """Plausible normalised observations: ego in row 0, random presence, unit heading/destination vectors."""
    rng = np.random.default_rng(seed)
    obs = rng.uniform(-1, 1, (n, 15, 9)).astype(np.float32)
    obs[:, :, 0] = rng.random((n, 15)) < 0.6
    obs[:, 0, 0] = 1
    for c, s in ((5, 6), (7, 8)):
        a = rng.uniform(-np.pi, np.pi, (n, 15))
        obs[:, :, c], obs[:, :, s] = np.cos(a), np.sin(a)
    obs[obs[:, :, 0] < 0.5] = 0
    dest = rng.uniform(-np.pi, np.pi, n)
    return obs, np.stack([np.cos(dest), np.sin(dest)], axis=1)


# --- continuous-action (Step 1) helpers ----------------------------------------------------------------------
CONTINUOUS_ALGOS = ("sac", "td3", "ppo_v3")
EQUIVALENCE_SEEDS = range(20)
TINY_STEPS = 128


def continuous_test_config(algo="sac"):
    """Config of an algorithm profile, forced to CPU."""
    from src.common.config import load_config
    return load_config(algo=algo, sets=["agent.device=cpu"])


def tiny_training_config(algo):
    """Profile with hyper-parameters shrunk so a few hundred steps exercise every code path in seconds."""
    config = continuous_test_config(algo)
    hp = config["agent"]["hyperparameters"]
    if config["agent"]["algo"] == "ppo":
        hp.update(n_steps=32, batch_size=32, n_epochs=1)
        config["agent"]["n_envs"] = 2
    else:
        hp.update(learning_starts=32, batch_size=32, buffer_size=1000)
    config["train"].update(total_timesteps=TINY_STEPS, vec_env="dummy", eval_interval=TINY_STEPS // 2,
                           eval_episodes=3, checkpoint_interval=TINY_STEPS // 2, plot_interval=5,
                           demo_on_end=False)
    config["evaluate"].update(episodes=4, seed_base=10_000)
    return config


def empty_road(env_cfg, destination=None):
    """Env config with no traffic spawned during the episode (call ``clear_traffic`` after reset too)."""
    env_cfg = dict(env_cfg)
    env_cfg.update(initial_vehicle_count=0, spawn_probability=0.0, destination=destination)
    return env_cfg


def clear_traffic(env):
    """Remove every vehicle except the ego (the env always spawns one challenger vehicle on reset)."""
    road = env.unwrapped.road
    road.vehicles = [v for v in road.vehicles if v is env.unwrapped.vehicle]
