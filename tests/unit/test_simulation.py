"""RandomSpawnIntersectionEnv rules and env construction."""
import subprocess
import sys

import pytest
from highway_env.envs.intersection_env import IntersectionEnv

import helpers as H
from conftest import REPO_DIR

IGNORED_KEYS = {"id", "import_module",          # bookkeeping keys the legacy factory leaked into the env config
                "wrong_destination_reward",     # removed on purpose (could never trigger)
                "proximity_reward", "reward_time_scaling"}             # optional reward term added later, disabled by default


def entry_of(env):
    return env.unwrapped.vehicle.lane_index[0]  # "o<i>" at reset


def test_south_spawn_and_random_destination(impl, ref_config):
    env = impl.make_env(H.env_config_for(ref_config, "south"))
    destinations = set()
    for seed in range(30):
        env.reset(seed=seed)
        assert entry_of(env) == "o0"
        destinations.add(impl.destination(env))
    assert destinations == {"o1", "o2", "o3"}
    env.close()


def test_random_spawn_covers_entries_and_never_exits_at_entry(impl, ref_config):
    env = impl.make_env(H.env_config_for(ref_config, "random"))
    entries = set()
    for seed in range(40):
        env.reset(seed=seed)
        entry = entry_of(env)
        entries.add(entry)
        assert impl.destination(env) != entry
    assert entries == {"o0", "o1", "o2", "o3"}
    env.close()


def strip(cfg):
    return {k: v for k, v in cfg.items() if k not in IGNORED_KEYS}


def as_json(cfg):
    import json
    return json.loads(json.dumps(cfg))


@pytest.mark.parametrize("render_mode,golden_key", [(None, "agent_path"), ("rgb_array", "render_path")])
def test_env_config_matches_legacy(impl, ref_config, render_mode, golden_key):
    """The single env factory resolves the same env config the reference model was trained in."""
    golden = H.load_json("env_config.json")
    env = impl.make_env(ref_config["env"], render_mode=render_mode)
    assert strip(as_json(env.unwrapped.config)) == strip(golden[golden_key])
    assert list(env.observation_space.shape) == golden["observation_shape"]
    assert env.action_space.n == golden["action_n"]
    env.close()


def test_reward_equals_parent_intersection_reward(impl, ref_config):
    """The env reward is exactly the parent IntersectionEnv reward."""
    for spawn in H.SPAWNS:
        env = impl.make_env(H.env_config_for(ref_config, spawn))
        for seed in range(10):
            env.reset(seed=seed)
            policy, done = H.scripted_policy(seed), False
            while not done:
                action = policy(None)
                _, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                base = env.unwrapped
                assert base._agent_reward(action, base.vehicle) == IntersectionEnv._agent_reward(
                    base, action, base.vehicle)
        env.close()


def test_wrong_destination_override_removed():
    from src.simulation.random_spawn_intersection import RandomSpawnIntersectionEnv
    assert RandomSpawnIntersectionEnv._agent_reward is IntersectionEnv._agent_reward
    assert "wrong_destination_reward" not in RandomSpawnIntersectionEnv.default_config()


def test_gym_id_registered_from_any_cwd(tmp_path):
    """The env id works after `import src`, whatever the working directory."""
    code = "import gymnasium as gym, src; env = gym.make('intersection-random-spawn-v0'); print(type(env.unwrapped).__name__)"
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "RandomSpawnIntersectionEnv"
