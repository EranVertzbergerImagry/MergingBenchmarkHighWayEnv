"""Pure reward calculator reproducing highway-env 1.10.2 ``IntersectionEnv._agent_reward`` exactly.

Inherited formula (per controlled vehicle)::

    raw      = {collision: crashed, high_speed: clip(lmap(speed, speed_range, [0, 1]), 0, 1),
                arrived: has_arrived, on_road: on_road}
    reward   = collision_reward * crashed + high_speed_reward * high_speed + arrived_reward * arrived
               (on_road has no weight, so it contributes 0)
    reward   = arrived_reward                if arrived      # overrides collision and speed terms
    reward  *= on_road                                       # 0 when the vehicle left the road
    reward   = lmap(reward, [collision_reward, arrived_reward], [0, 1])   if normalize_reward

So the terms are *not* simply additive: arrival replaces the sum, and off-road zeroes it.
The calculator takes world-state facts (``VehicleSnapshot``), never the normalized observation.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    collision_reward: float = -5
    high_speed_reward: float = 1
    arrived_reward: float = 1
    reward_speed_range: tuple = (7.0, 9.0)
    normalize_reward: bool = False

    @classmethod
    def from_env_config(cls, config) -> "RewardConfig":
        """Reuse the existing env config keys as the single source of truth."""
        return cls(collision_reward=config["collision_reward"], high_speed_reward=config["high_speed_reward"],
                   arrived_reward=config["arrived_reward"], reward_speed_range=tuple(config["reward_speed_range"]),
                   normalize_reward=config["normalize_reward"])


@dataclass(frozen=True)
class VehicleSnapshot:
    speed: float
    crashed: bool
    arrived: bool
    on_road: bool


@dataclass(frozen=True)
class RewardResult:
    total: float
    raw: dict = field(default_factory=dict)       # same keys/values as highway-env's ``_agent_rewards``
    weighted: dict = field(default_factory=dict)  # weight * raw for the three weighted terms
    stages: dict = field(default_factory=dict)    # weighted_sum -> after_arrival -> after_on_road -> total


def _lmap(v, x, y):
    """highway_env.utils.lmap, kept local so this module has no simulator dependency."""
    return y[0] + (v - x[0]) * (y[1] - y[0]) / (x[1] - x[0])


def raw_components(snapshot: VehicleSnapshot, cfg: RewardConfig) -> dict:
    scaled_speed = _lmap(snapshot.speed, cfg.reward_speed_range, [0, 1])
    return {
        "collision_reward": snapshot.crashed,
        "high_speed_reward": np.clip(scaled_speed, 0, 1),
        "arrived_reward": snapshot.arrived,
        "on_road_reward": snapshot.on_road,
    }


def compute_reward(snapshot: VehicleSnapshot, cfg: RewardConfig) -> RewardResult:
    raw = raw_components(snapshot, cfg)
    weights = {"collision_reward": cfg.collision_reward, "high_speed_reward": cfg.high_speed_reward,
               "arrived_reward": cfg.arrived_reward}
    weighted = {name: weights[name] * raw[name] for name in weights}
    # same summation order as the parent (on_road has weight 0)
    reward = sum(weights.get(name, 0) * value for name, value in raw.items())
    stages = {"weighted_sum": reward}
    reward = cfg.arrived_reward if raw["arrived_reward"] else reward
    stages["after_arrival"] = reward
    reward *= raw["on_road_reward"]
    stages["after_on_road"] = reward
    if cfg.normalize_reward:
        reward = _lmap(reward, [cfg.collision_reward, cfg.arrived_reward], [0, 1])
    return RewardResult(total=reward, raw=raw, weighted=weighted, stages=stages)
