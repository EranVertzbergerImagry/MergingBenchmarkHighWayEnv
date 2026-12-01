"""EpisodeStatsWrapper: per-episode statistics computed inside the env."""
import numpy as np
import pytest

import helpers as H
from src.common.outcomes import destination_of, entry_of
from src.simulation.env_factory import make_env
from src.train.episode_stats import REWARD_COMPONENTS, STATS_FIELDS, EpisodeStatsWrapper


def _run(env, actions_fn, seed):
    obs, _ = env.reset(seed=seed)
    route = (entry_of(env), destination_of(env))
    total, steps, done, stats, actions = 0.0, 0, False, None, []
    while not done:
        action = actions_fn(steps)
        actions.append(action)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        steps += 1
        done = terminated or truncated
        assert ("episode_stats" in info) == done
        stats = info.get("episode_stats")
    return stats, total, steps, route, info, actions


@pytest.mark.parametrize("seed", range(5))
def test_continuous_episode_stats(seed):
    env = EpisodeStatsWrapper(make_env(H.continuous_test_config("sac")["env"]))
    rng = np.random.default_rng(seed)
    stats, total, steps, route, info, actions = _run(
        env, lambda t: np.array([rng.uniform(-1.2, 1.2)], dtype=np.float32), seed)
    assert set(stats) == set(STATS_FIELDS)
    assert stats["reward"] == pytest.approx(total)
    assert stats["length"] == steps
    assert (stats["entry"], stats["destination"]) == route
    assert stats["crashed"] == bool(info["crashed"]) or stats["outcome"] == "arrived"
    u = np.clip([a[0] for a in actions], -1, 1)
    assert stats["mean_target_speed"] == pytest.approx(np.mean((u + 1) * 4.5))
    assert stats["saturation"] == pytest.approx(np.mean(np.abs(u) >= 0.99))
    if steps > 1:
        assert stats["mean_abs_du"] == pytest.approx(np.mean(np.abs(np.diff(u))))
    assert stats["r_on_road_reward"] <= steps
    env.close()


def test_reward_components_reconstruct_the_reward():
    """reward per step = (sum of weighted components) * on_road, arrival overrides: summed over the episode."""
    cfg = H.continuous_test_config("sac")
    env = EpisodeStatsWrapper(make_env(cfg["env"]))
    stats, total, *_ = _run(env, lambda t: np.array([1.0], dtype=np.float32), seed=2)
    if stats["outcome"] != "arrived":  # the arrival step replaces the speed reward; check the simple case
        expected = sum(cfg["env"].get(c, 0) * stats[f"r_{c}"] for c in REWARD_COMPONENTS if c != "on_road_reward")
        assert total == pytest.approx(expected)
    env.close()


def test_discrete_actions_give_nan_action_stats(ref_config):
    env = EpisodeStatsWrapper(make_env(ref_config["env"]))
    stats, total, *_ = _run(env, lambda t: 1, seed=0)
    assert stats["reward"] == pytest.approx(total)
    assert all(np.isnan(stats[k]) for k in ("mean_target_speed", "mean_abs_du", "saturation"))
    env.close()


def test_stats_reset_between_episodes():
    env = EpisodeStatsWrapper(make_env(H.continuous_test_config("sac")["env"]))
    first = _run(env, lambda t: np.array([1.0], dtype=np.float32), seed=0)
    second = _run(env, lambda t: np.array([1.0], dtype=np.float32), seed=0)
    assert first[0] == second[0]
    env.close()
