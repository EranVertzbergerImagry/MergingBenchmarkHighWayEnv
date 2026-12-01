"""Visualization overlay: attention is drawn to the right vehicles; the speed panel records the episode."""
import numpy as np
import pytest

import helpers as H
from src.simulation.env_factory import make_env
from src.visualize.overlay import SpeedPanel, observed_world_positions, vehicles_attention


@pytest.mark.parametrize("algo", [None, "sac"])
def test_observation_rows_map_back_to_their_vehicles(ref_config, algo):
    """Inverting the ego-centric transform recovers every observed vehicle's world position (to float precision)."""
    env_cfg = ref_config["env"] if algo is None else H.continuous_test_config(algo)["env"]
    env = make_env(env_cfg)
    action = 1 if algo is None else np.array([0.5], dtype=np.float32)
    checked = 0
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        for _ in range(4):
            positions = observed_world_positions(env, obs)
            np.testing.assert_allclose(positions[0], env.unwrapped.vehicle.position, atol=1e-4)
            for i, p in positions.items():
                nearest = min(np.linalg.norm(v.position - p) for v in env.unwrapped.road.vehicles)
                assert nearest < 1e-3, (seed, i, nearest)
                checked += 1
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
    env.close()
    assert checked > 50


def test_vehicles_attention_keys_and_values(ref_config):
    env = make_env(ref_config["env"])
    obs, _ = env.reset(seed=1)
    present = np.flatnonzero(obs[:, 0] >= 0.5)
    weights = np.random.default_rng(0).random((2, obs.shape[0]))
    result = vehicles_attention(env, obs, weights)
    assert len(result) == len(present)
    assert env.unwrapped.vehicle in result
    np.testing.assert_array_equal(result[env.unwrapped.vehicle], weights[:, 0])
    env.close()


def test_speed_panel_records_and_resets_per_episode():
    env = make_env(H.continuous_test_config("sac")["env"])
    panel = SpeedPanel(env)
    env.reset(seed=0)
    panel.sample()
    assert panel.times == []  # no decision yet
    for u in (1.0, -0.5):
        env.step(np.array([u], dtype=np.float32))
        panel.sample()
    assert panel.refs == [pytest.approx(9.0), pytest.approx(2.25)]
    assert panel.speeds[-1] == pytest.approx(env.unwrapped.vehicle.speed)
    assert panel.times == sorted(panel.times)
    env.reset(seed=1)
    env.step(np.array([0.0], dtype=np.float32))
    panel.sample()
    assert len(panel.times) == 1 and panel.refs == [pytest.approx(4.5)]
    env.close()
