"""Continuous target-speed action: space, mapping, controller, route following, discrete path untouched."""
import numpy as np
import pytest

import helpers as H
from src.simulation.continuous_action import ContinuousSpeedAction, ContinuousSpeedVehicle
from src.simulation.env_factory import make_env


@pytest.fixture
def cont_env():
    env = make_env(H.continuous_test_config("sac")["env"])
    yield env
    env.close()


def _action_type(env):
    return env.unwrapped.action_type


def test_action_space_is_symmetric_unit_box(cont_env):
    space = cont_env.action_space
    assert space.shape == (1,) and space.dtype == np.float32
    np.testing.assert_array_equal(space.low, [-1.0])
    np.testing.assert_array_equal(space.high, [1.0])


@pytest.mark.parametrize("u, v_ref", [(-1, 0.0), (0, 4.5), (1, 9.0), (0.5, 6.75), (-0.5, 2.25)])
def test_symmetric_linear_mapping(cont_env, u, v_ref):
    cont_env.reset(seed=0)
    assert _action_type(cont_env).to_target_speed(np.array([u], dtype=np.float32)) == pytest.approx(v_ref)


def test_discrete_levels_are_reproduced_exactly(cont_env):
    """u = -1, 0, +1 give exactly the DQN's target_speeds [0, 4.5, 9]."""
    cont_env.reset(seed=0)
    at = _action_type(cont_env)
    assert [at.to_target_speed(u) for u in (-1.0, 0.0, 1.0)] == [0.0, 4.5, 9.0]


def test_out_of_range_actions_are_clipped_and_shapes_accepted(cont_env):
    cont_env.reset(seed=0)
    at = _action_type(cont_env)
    assert at.to_target_speed(np.array([3.0])) == 9.0
    assert at.to_target_speed(-7.0) == 0.0
    assert at.to_target_speed(np.float32(0.0)) == 4.5


@pytest.mark.parametrize("bad", [np.array([np.nan]), np.array([np.inf]), np.array([0.1, 0.2])])
def test_invalid_actions_raise(cont_env, bad):
    cont_env.reset(seed=0)
    with pytest.raises(ValueError):
        _action_type(cont_env).to_target_speed(bad)


def test_invalid_speed_range_raises():
    with pytest.raises(ValueError):
        ContinuousSpeedAction(env=None, target_speed_range=[5, 5])
    with pytest.raises(ValueError):
        ContinuousSpeedAction(env=None, target_speed_range=[-1, 9])


def test_ego_is_mdp_vehicle_subclass(cont_env):
    """Must be an MDPVehicle: RegulatedRoad auto-yields every other ControlledVehicle (hidden autopilot)."""
    from highway_env.vehicle.controller import MDPVehicle
    cont_env.reset(seed=0)
    ego = cont_env.unwrapped.vehicle
    assert type(ego) is ContinuousSpeedVehicle and isinstance(ego, MDPVehicle)


def test_step_sets_target_speed(cont_env):
    cont_env.reset(seed=0)
    cont_env.step(np.array([0.5], dtype=np.float32))
    assert cont_env.unwrapped.vehicle.target_speed == pytest.approx(6.75)
    assert _action_type(cont_env).last_target_speed == pytest.approx(6.75)


@pytest.mark.parametrize("u, v_ref", [(-1, 0.0), (0, 4.5), (0.5, 6.75), (1, 9.0)])
def test_controller_tracks_any_target_speed(u, v_ref):
    """Constant action on an empty road: speed converges to v_ref, never negative, never above the range."""
    env = make_env(H.empty_road(H.continuous_test_config("sac")["env"]))
    env.reset(seed=0)
    H.clear_traffic(env)
    speeds = []
    for _ in range(6):
        _, _, terminated, truncated, _ = env.step(np.array([u], dtype=np.float32))
        speeds.append(env.unwrapped.vehicle.speed)
        if terminated or truncated:
            break
    env.close()
    assert min(speeds) >= 0.0
    assert max(speeds[1:]) <= 10.0  # spawn speed is the lane limit (10 m/s), like the DQN's ego
    assert speeds[-1] == pytest.approx(v_ref, abs=0.05)


def test_full_stop_stalls_without_reversing():
    env = make_env(H.empty_road(H.continuous_test_config("sac")["env"]))
    env.reset(seed=0)
    H.clear_traffic(env)
    start = env.unwrapped.vehicle.position.copy()
    done, positions = False, []
    while not done:
        _, _, terminated, truncated, info = env.step(np.array([-1.0], dtype=np.float32))
        done = terminated or truncated
        positions.append(np.linalg.norm(env.unwrapped.vehicle.position - start))
        assert env.unwrapped.vehicle.speed >= 0.0
    env.close()
    assert truncated and not terminated and not info["crashed"]
    assert np.all(np.diff(positions) >= -1e-9)  # never moves backwards


@pytest.mark.parametrize("destination", ["o1", "o2", "o3"])
def test_route_following_reaches_every_exit(destination):
    """Lateral control is kept: at full target speed the ego drives its turn and arrives (guards against
    highway-env's ContinuousAction, which would steer straight)."""
    from src.common.outcomes import ARRIVED, destination_of, episode_outcome
    env = make_env(H.empty_road(H.continuous_test_config("sac")["env"], destination=destination))
    env.reset(seed=0)
    H.clear_traffic(env)
    assert destination_of(env) == destination
    done = False
    while not done:
        _, _, terminated, truncated, info = env.step(np.array([1.0], dtype=np.float32))
        done = terminated or truncated
        assert env.unwrapped.vehicle.on_road
    env.close()
    assert episode_outcome(info) == ARRIVED


def test_reward_uses_the_unchanged_intersection_reward(cont_env):
    cont_env.reset(seed=3)
    _, reward, _, _, info = cont_env.step(np.array([1.0], dtype=np.float32))
    assert set(info["rewards"]) == {"collision_reward", "high_speed_reward", "arrived_reward", "on_road_reward"}
    assert reward == pytest.approx(cont_env.unwrapped._agent_reward(None, cont_env.unwrapped.vehicle))


def test_random_box_sampling_reproducible(cont_env):
    """Keep one seeded space object: highway-env replaces env.action_space (unseeded) on every reset."""
    def sample(n):
        cont_env.reset(seed=0)
        space = cont_env.action_space
        space.seed(7)
        return [space.sample() for _ in range(n)]
    np.testing.assert_array_equal(sample(20), sample(20))


def test_discrete_path_untouched(ref_config):
    from highway_env.vehicle.controller import MDPVehicle
    env = make_env(ref_config["env"])
    env.reset(seed=0)
    assert type(env.unwrapped.action_type).__name__ == "DiscreteMetaAction"
    assert type(env.unwrapped.vehicle) is MDPVehicle
    env.close()
