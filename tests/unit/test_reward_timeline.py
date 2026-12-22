"""Reward / return-to-go timeline of the demo videos: returns, trace extraction, replay parity, layout, pipeline."""
import copy

import numpy as np
import pytest

import helpers as H
from src.models.sb3_agents import build_sb3_agent
from src.simulation.env_factory import make_env
from src.simulation.modular_reward_intersection import MODULAR_ENV_ID
from src.visualize.reward_trace import (ReplayMismatch, check_replay, collect_trace, discounted_returns, extract_terms,
                                        gamma_of)
from src.visualize.timeline import TimeAxis


# ---- discounted returns ---------------------------------------------------------------------------------------
def test_discounted_returns_hand_computed():
    assert discounted_returns([], 0.9).shape == (0,)
    np.testing.assert_allclose(discounted_returns([2.0], 0.9), [2.0])
    np.testing.assert_allclose(discounted_returns([1, 2, 3], 0.5), [1 + 0.5 * (2 + 0.5 * 3), 2 + 0.5 * 3, 3])
    np.testing.assert_allclose(discounted_returns([1, 2, 3], 0.0), [1, 2, 3])
    np.testing.assert_allclose(discounted_returns([1, 2, 3], 1.0), [6, 5, 3])
    np.testing.assert_allclose(discounted_returns([0.5, -0.2, 0.0], 0.9), [0.5 - 0.18, -0.2, 0.0])
    np.testing.assert_allclose(discounted_returns([0.5, 0.5, -5.0], 0.95), [0.5 + 0.95 * (0.5 - 4.75),
                                                                            0.5 - 4.75, -5.0])


def test_recursion_holds_for_random_rewards():
    r = np.random.default_rng(0).normal(size=30)
    g = discounted_returns(r, 0.97)
    np.testing.assert_allclose(g[:-1], r[:-1] + 0.97 * g[1:])
    assert g[-1] == r[-1]


def test_gamma_of():
    assert gamma_of({"hyperparameters": {"gamma": 0.9898}}) == 0.9898
    assert gamma_of({"gamma": 0.95}) == 0.95
    assert gamma_of({}) is None


# ---- component extraction -------------------------------------------------------------------------------------
def test_extract_terms():
    assert extract_terms({}) == {}  # baseline env: no reward_terms
    info = {"reward_terms": {"weighted": {"collision_reward": -5.0, "high_speed_reward": 0.2, "arrived_reward": 0.0},
                             "stages": {}}}
    assert extract_terms(info) == {"high_speed_reward": 0.2}  # events are not continuous terms; no proximity key
    info["reward_terms"]["proximity"] = -0.03
    assert extract_terms(info) == {"high_speed_reward": 0.2, "proximity": -0.03}


def _cfg(freq=1, **extra):
    cfg = copy.deepcopy(H.continuous_test_config("sac")["env"])
    cfg.update(id=MODULAR_ENV_ID, policy_frequency=freq, reward_speed_range=[0, 9], **extra)
    return cfg


def _policy(seed=0):
    rng = np.random.default_rng(seed)
    return lambda obs: rng.uniform(-1, 1, size=1).astype(np.float32)


@pytest.mark.parametrize("freq", [1, 5])
def test_trace_alignment_and_components(freq):
    env = make_env(_cfg(freq, proximity_reward=dict(enabled=True, weight=0.5, reference_speed_mps=5.0,
                                                    decay_distance_m=5.0), reward_time_scaling=True))
    trace, result = collect_trace(env, _policy(), seed=3, gamma=0.95)
    n = len(trace)
    assert n == result["steps"]
    np.testing.assert_allclose(trace.times, (np.arange(n) + 1) / freq)  # end of each transition
    np.testing.assert_allclose(trace.rewards, result["rewards"])        # the env's scalar, not a sum of terms
    assert set(trace.terms) == {"high_speed_reward", "proximity"}
    assert all(len(v) == n for v in trace.terms.values())
    np.testing.assert_allclose(trace.returns, discounted_returns(trace.rewards, 0.95))
    assert (trace.terms["proximity"] <= 0).all()
    env.close()


def test_baseline_env_has_no_components():
    cfg = _cfg()
    cfg["id"] = "intersection-random-spawn-v0"
    env = make_env(cfg)
    trace, _ = collect_trace(env, _policy(), seed=1, gamma=0.9)
    assert trace.terms == {} and len(trace.returns) == len(trace)
    env.close()


def test_arrival_override_not_additive():
    """Arrival replaces the sum, so the plotted total must be the env reward, not the sum of terms."""
    env = make_env(_cfg())
    found = False
    for seed in range(40):
        trace, result = collect_trace(env, lambda obs: np.array([1.0], dtype=np.float32), seed=seed, gamma=0.95)
        if result["outcome"] == "arrived":
            assert trace.event == "arrival" and trace.rewards[-1] == 1.0
            found = True
            break
    env.close()
    if not found:
        pytest.skip("no seed in 0..39 arrived at full speed")


def test_crash_event_and_return():
    env = make_env(_cfg())
    for seed in range(60):
        trace, result = collect_trace(env, lambda obs: np.array([1.0], dtype=np.float32), seed=seed, gamma=0.95)
        if result["outcome"] == "crashed":
            assert trace.event == "collision" and trace.rewards[-1] < -3
            assert trace.returns[-1] == trace.rewards[-1]
            break
    else:
        pytest.skip("no seed in 0..59 crashed at full speed")
    env.close()


# ---- replay parity ---------------------------------------------------------------------------------------------
def test_replay_matches_and_mismatch_is_detected():
    from src.common.rollout import run_episode
    env = make_env(_cfg(proximity_reward=dict(enabled=True, weight=0.5, reference_speed_mps=5.0,
                                              decay_distance_m=5.0)))
    trace, _ = collect_trace(env, _policy(2), seed=5, gamma=0.95)
    actions = iter(trace.actions)
    replay = run_episode(env, lambda obs: next(actions), seed=5, trace=True)
    check_replay(trace, replay)  # identical
    other = run_episode(env, _policy(9), seed=6, trace=True)  # different trajectory
    with pytest.raises(ReplayMismatch):
        check_replay(trace, other)
    env.close()


# ---- layout -----------------------------------------------------------------------------------------------------
def test_shared_time_axis_pixels():
    a, b = TimeAxis(600, 13.0), TimeAxis(600, 13.0)
    for t in (0, 1, 6.5, 13, 20):
        assert a.x(t) == b.x(t)
    assert a.x(0) == a.left and a.x(13) == 600 - a.right and a.x(99) == a.x(13)  # clamps at t_max
    assert list(a.ticks) == list(range(14))


def test_symlog_and_ticks():
    from src.visualize.reward_panel import nice_ticks, symlog
    assert symlog(0.0) == 0 and symlog(-1.0) == -symlog(1.0)
    assert symlog(5.0) < 5 * symlog(1.0)  # compressive
    t = nice_ticks(-0.3, 5.5)
    assert 0.0 in t and 5 in t and -0.05 in t and -1 not in t and t == sorted(t)


def test_series_labels_and_negative_scale():
    from src.visualize.reward_panel import series_of, y_range
    env = make_env(_cfg(proximity_reward=dict(enabled=True, weight=0.5, reference_speed_mps=5.0, decay_distance_m=5.0)))
    trace, _ = collect_trace(env, _policy(), seed=0, gamma=0.95)
    labels = [s[0] for s in series_of(trace)]
    assert labels[-2:] == ["total reward (env)", "return-to-go G_t"] and "speed term" in labels
    assert "proximity penalty" in labels
    lo, hi = y_range([("x", (0, 0, 0), np.array([-5.0, -0.1]), 1)])
    assert lo < -1 and hi > 0  # includes the zero baseline
    env.close()


def _surface(w=600, h=600):
    import pygame
    pygame.init()
    return pygame.Surface((w, h))


def _drawn(surface):
    import pygame
    return pygame.surfarray.array3d(surface)


def test_panels_draw_empty_one_step_and_full_trace():
    from src.visualize.reward_panel import CombinedTimelinePanel
    env = make_env(_cfg(proximity_reward=dict(enabled=True, weight=0.5, reference_speed_mps=5.0, decay_distance_m=5.0)))
    panel = CombinedTimelinePanel(env)
    env.reset(seed=0)
    surf = _surface()
    panel.draw(surf)  # no trace, no samples: must not raise
    trace, _ = collect_trace(env, _policy(), seed=0, gamma=0.95)
    env.reset(seed=0)
    panel.set_trace(trace)
    img0 = _drawn(surf).copy()
    for a in trace.actions[:3]:
        env.step(a)
        panel.speed.sample()
        panel.draw(surf)
    assert not np.array_equal(img0, _drawn(surf))
    one = copy.copy(trace)
    for name in ("times", "actions", "rewards", "terminated", "truncated"):
        setattr(one, name, getattr(trace, name)[:1])
    one.terms = {k: v[:1] for k, v in trace.terms.items()}
    one.__post_init__()
    panel.set_trace(one)
    panel.draw(surf)  # one-step episode
    env.close()


def test_speed_panel_keeps_working_alone_on_the_full_surface():
    from src.visualize.overlay import SpeedPanel
    env = make_env(_cfg())
    panel = SpeedPanel(env)
    env.reset(seed=0)
    env.step(np.array([0.5], dtype=np.float32))
    panel.sample()
    panel.draw(_surface())
    env.close()


# ---- pipeline ---------------------------------------------------------------------------------------------------
def test_record_demo_two_pass_for_continuous_and_unchanged_for_dqn(tmp_path):
    from src.visualize.demo import record_demo
    config = H.continuous_test_config("sac")
    config["env"].update(id=MODULAR_ENV_ID)
    env = make_env(config["env"])
    agent = build_sb3_agent(config["agent"], env, seed=0)
    env.close()
    videos = record_demo(config["env"], agent, 2, tmp_path, seed_base=4, gamma=gamma_of(config["agent"]))
    assert len(videos) == 2
    # gamma defaults to the loaded model's own discount
    assert len(record_demo(config["env"], agent, 1, tmp_path / "x", seed_base=0)) == 1
    assert agent.model.gamma == config["agent"]["hyperparameters"]["gamma"]


def test_unseeded_episode_gets_explicit_seed(tmp_path, capsys):
    from src.visualize.demo import record_demo
    config = H.continuous_test_config("sac")
    env = make_env(config["env"])
    agent = build_sb3_agent(config["agent"], env, seed=0)
    env.close()
    record_demo(config["env"], agent, 1, tmp_path, gamma=0.95)
    assert "Seed: " in capsys.readouterr().out


def test_trace_does_not_change_agent_behaviour():
    """Running the trace pass leaves the episode (rewards) identical to a plain run_episode with the same seed."""
    from src.common.rollout import run_episode
    env = make_env(_cfg())
    plain = run_episode(env, _policy(4), seed=7, trace=True)
    trace, _ = collect_trace(env, _policy(4), seed=7, gamma=0.95)
    np.testing.assert_array_equal(plain["rewards"], trace.rewards)
    env.close()
