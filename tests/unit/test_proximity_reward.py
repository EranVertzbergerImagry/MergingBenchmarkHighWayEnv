"""Proximity penalty: pure formula tests, reward combination rules, and env integration."""
import copy
import math

import numpy as np
import pytest

import helpers as H
from src.common.rewards import (ProximityConfig, ProximitySnapshot, ProximityVehicleSnapshot, RewardConfig,
                                VehicleSnapshot, compute_reward, proximity_penalty)
from src.common.rewards.proximity_reward import closing_speed, surface_clearance
from src.simulation.env_factory import make_env
from src.simulation.modular_reward_intersection import MODULAR_ENV_ID

ON = ProximityConfig(enabled=True, weight=0.1, reference_speed_mps=5.0, decay_distance_m=5.0)
L, W = 4.0, 2.0


def veh(x=0.0, y=0.0, vx=0.0, vy=0.0, heading=0.0, length=L, width=W):
    return ProximityVehicleSnapshot((x, y), (vx, vy), heading, length, width)


def pen(ego, *others, cfg=ON):
    return proximity_penalty(ProximitySnapshot(ego, tuple(others)), cfg)


def expected(closing, clearance, w=0.1, vref=5.0, d0=5.0):
    return -w * (closing / vref) ** 2 * math.exp(-clearance / d0)


# 4 m long cars with centres 9 m apart on the x axis leave 5 m of clearance
AHEAD = dict(x=9.0)


def test_worked_example():
    assert pen(veh(vx=5), veh(**AHEAD)) == pytest.approx(-0.1 * math.exp(-1))
    assert pen(veh(vx=5), veh(**AHEAD)) == pytest.approx(-0.03678794, abs=1e-8)


def test_ahead_slower_and_faster():
    assert pen(veh(vx=8), veh(vx=3, **AHEAD)) == pytest.approx(expected(5, 5))
    assert pen(veh(vx=3), veh(vx=8, **AHEAD)) == 0.0


def test_behind_faster_and_slower():
    assert pen(veh(vx=3), veh(x=-9, vx=8)) == pytest.approx(expected(5, 5))
    assert pen(veh(vx=8), veh(x=-9, vx=3)) == 0.0


def test_head_on():
    assert pen(veh(vx=2), veh(vx=-3, **AHEAD)) == pytest.approx(expected(5, 5))


def test_perpendicular_uses_full_projection():
    # other directly "north"; ego heading east. Ego drives north at 5: closing 5 although ego-x speed is 0
    ego = veh(vy=5.0)
    assert pen(ego, veh(y=9.0)) == pytest.approx(expected(5, 7))   # clearance 9 - 1 - 1 (half-widths facing each other)
    # ego moving east only: tangential to the connecting line -> 0
    assert pen(veh(vx=5.0), veh(y=9.0)) == 0.0


def test_tangential_relative_motion_is_zero():
    assert closing_speed(veh(vy=7.0), veh(x=10.0)) == 0.0


def test_equal_velocities_and_separating():
    assert pen(veh(vx=5), veh(vx=5, **AHEAD)) == 0.0
    assert pen(veh(vx=-5), veh(**AHEAD)) == 0.0


def test_clearance_exponential_and_speed_quadratic():
    p1 = pen(veh(vx=5), veh(x=9.0))
    p2 = pen(veh(vx=5), veh(x=14.0))
    assert p2 / p1 == pytest.approx(math.exp(-1))
    assert pen(veh(vx=10), veh(x=9.0)) / p1 == pytest.approx(4.0)


def test_minimum_not_sum():
    a, b = veh(vx=5), veh(x=9.0)
    c = veh(x=-6.0, vx=10.0)  # behind and fast: closing 5
    pa, pc = pen(a, b), pen(a, c)
    assert pen(a, b, c) == pytest.approx(min(pa, pc)) and pen(a, b, b, c) == pytest.approx(min(pa, pc))


def test_no_vehicles_disabled_zero_weight():
    assert pen(veh(vx=5)) == 0.0
    assert proximity_penalty(None, ON) == 0.0
    off = ProximityConfig(enabled=False)
    assert pen(veh(vx=5), veh(**AHEAD), cfg=off) == 0.0
    assert pen(veh(vx=5), veh(**AHEAD), cfg=ProximityConfig(enabled=True, weight=0.0)) == 0.0


@pytest.mark.parametrize("kw", [dict(weight=-0.1), dict(reference_speed_mps=0), dict(decay_distance_m=0),
                                dict(decay_distance_m=-1), dict(weight=float("nan")), dict(reference_speed_mps=float("inf"))])
def test_invalid_parameters_rejected(kw):
    with pytest.raises(ValueError):
        ProximityConfig(**kw)


def test_rigid_motion_invariance():
    rng = np.random.default_rng(0)
    for _ in range(20):
        ego = veh(*rng.normal(size=2) * 5, *rng.normal(size=2) * 5, heading=rng.uniform(-3, 3))
        oth = veh(*rng.normal(size=2) * 8, *rng.normal(size=2) * 5, heading=rng.uniform(-3, 3))
        th, t = rng.uniform(-3, 3), rng.normal(size=2) * 20
        c, s = math.cos(th), math.sin(th)

        def move(v):
            p = (c * v.position[0] - s * v.position[1] + t[0], s * v.position[0] + c * v.position[1] + t[1])
            vel = (c * v.velocity[0] - s * v.velocity[1], s * v.velocity[0] + c * v.velocity[1])
            return ProximityVehicleSnapshot(p, vel, v.heading + th, v.length, v.width)

        assert pen(move(ego), move(oth)) == pytest.approx(pen(ego, oth), abs=1e-12)


def test_rotated_footprint_clearance():
    # square-ish check: 45 deg rotated 2x2 box next to an axis-aligned one
    a = veh(length=2, width=2)
    b = veh(x=1 + math.sqrt(2) + 1.0, length=2, width=2, heading=math.pi / 4)
    assert surface_clearance(a, b) == pytest.approx(1.0)
    assert surface_clearance(a, veh(x=1.0)) == 0.0  # overlap
    assert surface_clearance(veh(), veh(x=9.0)) == pytest.approx(5.0)
    assert surface_clearance(veh(), veh(y=9.0)) == pytest.approx(9.0 - 1.0 - 1.0)  # ego half-width 1 + other half-width 1


def test_perpendicular_clearance_in_penalty():
    ego = veh(vy=5.0)
    assert pen(ego, veh(y=9.0)) == pytest.approx(expected(5, 7))


def test_overlap_and_degenerate_are_finite():
    # overlapping footprints: clearance 0, closing applies; coincident centres: closing 0
    assert pen(veh(vx=5), veh(x=1.0)) == pytest.approx(expected(5, 0))
    assert pen(veh(vx=5), veh()) == 0.0
    bad = [veh(x=float("nan")), veh(vx=float("inf")), veh(heading=float("nan")), veh(length=0.0)]
    for b in bad:
        assert pen(veh(vx=5), b) == 0.0
    assert pen(veh(x=float("nan"), vx=5), veh(**AHEAD)) == 0.0
    # a bad vehicle does not mask a good one
    assert pen(veh(vx=5), bad[0], veh(**AHEAD)) == pytest.approx(expected(5, 5))
    assert math.isfinite(pen(veh(vx=1e9), veh(x=1e-3)))


# ---- combination with the legacy reward ------------------------------------------------------------------------

def snap(speed=8.0, crashed=False, arrived=False, on_road=True):
    return VehicleSnapshot(speed, crashed, arrived, on_road)


PROX = ProximitySnapshot(veh(vx=5), (veh(**AHEAD),))
P = -0.1 * math.exp(-1)
CFG_ON = RewardConfig(proximity=ON)


def test_default_config_is_disabled_and_identical():
    assert RewardConfig().proximity.enabled is False
    for s in (snap(), snap(crashed=True), snap(arrived=True), snap(on_road=False)):
        base = compute_reward(s, RewardConfig())
        r = compute_reward(s, RewardConfig(), PROX)
        assert r.total == base.total and r.proximity == 0.0 and r.proximity_ungated == 0.0
        assert r.stages == base.stages and r.raw == base.raw and r.weighted == base.weighted


def test_added_on_nonterminal_transition():
    r = compute_reward(snap(8.0), CFG_ON, PROX)
    assert r.total == pytest.approx(0.5 + P) and r.proximity == pytest.approx(P)
    assert r.stages["after_on_road"] == 0.5  # legacy stages keep their meaning


@pytest.mark.parametrize("kw", [dict(crashed=True), dict(arrived=True), dict(on_road=False)])
def test_not_applied_on_terminal_transitions(kw):
    base = compute_reward(snap(**kw), RewardConfig())
    r = compute_reward(snap(**kw), CFG_ON, PROX)
    assert r.total == base.total and r.proximity == 0.0
    assert r.proximity_ungated == pytest.approx(P)  # still visible in diagnostics


def test_added_after_normalization_unscaled():
    cfg = RewardConfig(normalize_reward=True, proximity=ON)
    r = compute_reward(snap(8.0), cfg, PROX)
    assert r.total == pytest.approx((0.5 + 5) / 6 + P)  # not divided by the 6-wide normalisation range


def test_from_env_config_parses_and_missing_key_means_disabled():
    env_cfg = dict(collision_reward=-5, high_speed_reward=1, arrived_reward=1, reward_speed_range=[7, 9],
                   normalize_reward=False)
    assert RewardConfig.from_env_config(env_cfg).proximity == ProximityConfig()
    env_cfg["proximity_reward"] = dict(enabled=True, weight=0.3)
    got = RewardConfig.from_env_config(env_cfg).proximity
    assert got.enabled and got.weight == 0.3 and got.reference_speed_mps == 5.0


# ---- environment integration -----------------------------------------------------------------------------------

def _env(ref_config, **prox):
    cfg = copy.deepcopy(H.env_config_for(ref_config, "south"))
    cfg["id"] = MODULAR_ENV_ID
    cfg["proximity_reward"] = dict(cfg["proximity_reward"], **prox)
    return make_env(cfg)


def _independent_penalty(env):
    """Recompute the penalty from raw highway-env vehicle attributes, independently of the adapter."""
    u = env.unwrapped
    ego = u.vehicle
    best = 0.0
    for o in u.road.vehicles:
        if o is ego:
            continue
        r = np.array(o.position) - np.array(ego.position)
        d = np.linalg.norm(r)
        closing = max(0.0, float(np.dot(np.array(ego.velocity) - np.array(o.velocity), r / d)))
        # clearance via highway-env's own polygon intersection is boolean only; use shapely-free brute force
        clearance = surface_clearance(u._vehicle_snapshot(ego), u._vehicle_snapshot(o))
        best = min(best, expected(closing, clearance))
    return best


def test_disabled_parity_and_default_is_off(ref_config):
    base = H.env_config_for(ref_config, "south")
    assert base["proximity_reward"]["enabled"] is False
    old, new = make_env(dict(base)), _env(ref_config)
    for seed in range(8):
        rng = np.random.default_rng(seed)
        o1, _ = old.reset(seed=seed)
        o2, _ = new.reset(seed=seed)
        done = False
        while not done:
            a = int(rng.integers(3))
            o1, r1, te1, tr1, i1 = old.step(a)
            o2, r2, te2, tr2, i2 = new.step(a)
            np.testing.assert_array_equal(o1, o2)
            assert r1 == r2 and (te1, tr1) == (te2, tr2)
            assert i2["reward_terms"]["proximity"] == 0.0
            done = te1 or tr1


def test_enabled_delta_matches_component_and_independent_calc(ref_config):
    off, on = _env(ref_config), _env(ref_config, enabled=True, weight=0.5)
    seen_nonzero = 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        off.reset(seed=seed)
        on.reset(seed=seed)
        done = False
        while not done:
            a = int(rng.integers(3))
            _, r_off, te, tr, i_off = off.step(a)
            _, r_on, te2, tr2, i_on = on.step(a)
            assert (te, tr) == (te2, tr2)  # penalty does not change dynamics / termination
            prox = i_on["reward_terms"]["proximity"]
            assert r_on == pytest.approx(r_off + prox, abs=1e-12)
            assert i_on["rewards"] == i_off["rewards"]  # legacy info keys unchanged
            terminal_state = i_on["crashed"] or on.unwrapped.has_arrived(on.unwrapped.vehicle) \
                or not on.unwrapped.vehicle.on_road
            if terminal_state:
                assert prox == 0.0
            else:
                # recomputed on the post-step state, which is the state the reward was evaluated on
                assert prox == pytest.approx(_independent_penalty(on) / 0.1 * 0.5, abs=1e-12)
            seen_nonzero += prox < 0
            done = te or tr
    assert seen_nonzero > 0


def test_repeated_result_calls_do_not_accumulate(ref_config):
    env = _env(ref_config, enabled=True, weight=0.5)
    env.reset(seed=1)
    for _ in range(3):
        env.step(2)
    u = env.unwrapped
    results = [u._result(u.vehicle) for _ in range(3)]
    assert len({r.total for r in results}) == 1 and len({r.proximity for r in results}) == 1
    assert u._agent_reward(2, u.vehicle) == results[0].total


def test_deterministic_scenario_exact_delta(ref_config):
    env = _env(ref_config, enabled=True, weight=0.1)
    env.reset(seed=0)
    u = env.unwrapped
    ego = u.vehicle
    # put one vehicle 9 m ahead (4.0 m cars -> 5 m clearance) of the ego, stationary; ego at 5 m/s; drop the rest
    from highway_env.vehicle.behavior import IDMVehicle
    ahead = IDMVehicle(u.road, ego.position + 9.0 * np.array([np.cos(ego.heading), np.sin(ego.heading)]),
                       heading=ego.heading, speed=0.0)
    ahead.LENGTH, ahead.WIDTH = ego.LENGTH, ego.WIDTH
    u.road.vehicles = [ego, ahead]
    ego.speed = 5.0
    r = u._result(ego)
    assert ego.LENGTH == 5.0  # highway-env default footprint; clearance = 9 - 5 = 4
    assert r.proximity == pytest.approx(expected(5.0, 4.0))
    assert r.total == pytest.approx(r.stages["after_on_road"] + expected(5.0, 4.0))


def test_sb3_and_eval_env_construction(ref_config):
    """The nested config key survives make_env / the SB3 vec-env style construction."""
    env = _env(ref_config, enabled=True)
    obs, _ = env.reset(seed=0)
    obs, r, te, tr, info = env.step(1)
    assert np.isfinite(r) and "proximity" in info["reward_terms"]


# ---- frequency normalisation of the per-step terms ---------------------------------------------------------------

BASE_ENV = dict(collision_reward=-5, high_speed_reward=1, arrived_reward=1, reward_speed_range=[7, 9],
                normalize_reward=False, policy_frequency=5, proximity_reward=dict(enabled=True))


def test_time_scaling_scales_only_per_step_terms():
    cfg = RewardConfig.from_env_config(dict(BASE_ENV, reward_time_scaling=True))
    assert cfg.time_scale == pytest.approx(0.2)
    r = compute_reward(snap(9.0), cfg, PROX)
    assert r.total == pytest.approx(0.2 * 1.0 + 0.2 * P)
    assert r.proximity == pytest.approx(0.2 * P)
    assert compute_reward(snap(9.0, arrived=True), cfg).total == 1          # event terms unscaled
    assert compute_reward(snap(0.0, crashed=True), cfg).total == -5


def test_time_scaling_off_by_default_and_identity_at_1hz():
    assert RewardConfig.from_env_config(dict(BASE_ENV)).time_scale == 1.0
    assert RewardConfig.from_env_config(dict(BASE_ENV, reward_time_scaling=True, policy_frequency=1)).time_scale == 1.0


def test_time_scaled_return_is_frequency_independent():
    """Cruising 1 s at the same speed gives the same summed speed + proximity reward at 1 Hz and 5 Hz."""
    def one_second(freq):
        cfg = RewardConfig.from_env_config(dict(BASE_ENV, policy_frequency=freq, reward_time_scaling=True))
        return sum(compute_reward(snap(8.0), cfg, PROX).total for _ in range(freq))
    assert one_second(5) == pytest.approx(one_second(1))
