"""Parity of the modular reward env with the inherited highway-env reward, plus calculator unit tests."""
import copy

import numpy as np
import pytest

import helpers as H
from src.common.rewards import RewardConfig, VehicleSnapshot, compute_reward
from src.simulation.env_factory import make_env
from src.simulation.modular_reward_intersection import MODULAR_ENV_ID

CFG = RewardConfig()


def snap(speed=8.0, crashed=False, arrived=False, on_road=True):
    return VehicleSnapshot(speed, crashed, arrived, on_road)


@pytest.mark.parametrize("speed,expected", [(0, 0.0), (6.9, 0.0), (7.0, 0.0), (8.0, 0.5), (9.0, 1.0), (12.0, 1.0)])
def test_speed_range(speed, expected):
    assert compute_reward(snap(speed), CFG).total == pytest.approx(expected, abs=1e-12)


def test_collision_adds_to_speed_term():
    assert compute_reward(snap(9.0, crashed=True), CFG).total == -4  # -5 + 1, not gated
    assert compute_reward(snap(0.0, crashed=True), CFG).total == -5


def test_arrival_overrides_sum_and_collision():
    assert compute_reward(snap(9.0, arrived=True), CFG).total == 1
    assert compute_reward(snap(0.0, arrived=True), CFG).total == 1
    assert compute_reward(snap(9.0, arrived=True, crashed=True), CFG).total == 1


def test_off_road_zeroes_reward():
    assert compute_reward(snap(9.0, on_road=False), CFG).total == 0
    assert compute_reward(snap(9.0, crashed=True, arrived=True, on_road=False), CFG).total == 0


def test_normalize():
    cfg = RewardConfig(normalize_reward=True)
    assert compute_reward(snap(0.0, crashed=True), cfg).total == 0
    assert compute_reward(snap(0.0, arrived=True), cfg).total == 1
    assert compute_reward(snap(8.0), cfg).total == pytest.approx((0.5 + 5) / 6)


def test_components_exposed():
    r = compute_reward(snap(8.0, crashed=True), CFG)
    assert set(r.raw) == {"collision_reward", "high_speed_reward", "arrived_reward", "on_road_reward"}
    assert r.weighted["collision_reward"] == -5 and r.stages["weighted_sum"] == r.total == -4.5


def _pair(ref_config, spawn):
    base = H.env_config_for(ref_config, spawn)
    new = dict(base, id=MODULAR_ENV_ID)
    return make_env(base), make_env(new)


@pytest.mark.parametrize("spawn", ["south", "random"])
def test_parity_with_baseline(ref_config, spawn):
    old, new = _pair(ref_config, spawn)
    outcomes = set()
    for seed in range(25):
        rng = np.random.default_rng(seed)
        o1, _ = old.reset(seed=seed)
        o2, _ = new.reset(seed=seed)
        np.testing.assert_array_equal(o1, o2)
        done, total1, total2 = False, 0.0, 0.0
        while not done:
            a = int(rng.integers(3))
            o1, r1, te1, tr1, i1 = old.step(a)
            o2, r2, te2, tr2, i2 = new.step(a)
            np.testing.assert_array_equal(o1, o2)
            assert r1 == r2 and (te1, tr1) == (te2, tr2)
            assert old.unwrapped.vehicle.position.tolist() == new.unwrapped.vehicle.position.tolist()
            assert {k: float(v) for k, v in i1["rewards"].items()} == {k: float(v) for k, v in i2["rewards"].items()}
            assert i1["agents_rewards"] == i2["agents_rewards"]
            assert set(i1) <= set(i2) and "reward_terms" in i2
            total1 += r1
            total2 += r2
            done = te1 or tr1
        assert total1 == total2
        outcomes.add("crash" if i1["crashed"] else "arrived" if te1 else "timeout")
    assert len(outcomes) >= 2, outcomes  # the seeds exercise more than one terminal type
    old.close()
    new.close()


def test_normalized_parity(ref_config):
    cfg = copy.deepcopy(ref_config["env"])
    cfg["normalize_reward"] = True
    old, new = make_env(cfg), make_env(dict(cfg, id=MODULAR_ENV_ID))
    old.reset(seed=3)
    new.reset(seed=3)
    for _ in range(10):
        assert old.step(2)[1] == new.step(2)[1]
