"""Constants and helpers shared by the golden recorder and the tests."""
import json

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
