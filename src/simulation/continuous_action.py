"""Continuous target-speed action for the ego vehicle.

The policy outputs one number ``u`` in [-1, 1]. It is mapped linearly (and symmetrically) onto a target speed:

    v_ref = lmap(u, [-1, 1], target_speed_range)        default range [0, 9] m/s: -1 -> 0, 0 -> 4.5, +1 -> 9

The ego is a ``ContinuousSpeedVehicle``, an ``MDPVehicle`` subclass, so it has the same low-level controller as the
DQN: route-following lateral control (``steering_control``) and the longitudinal P-controller
``a = KP_A * (v_ref - v)`` (``speed_control``), re-evaluated on every simulation sub-step. The only difference to
the DQN is how the target speed is chosen: any value in the range instead of stepping through
``target_speeds = [0, 4.5, 9]``. The u values -1, 0, +1 give exactly the DQN's three target speeds.

highway-env's own ``ContinuousAction`` can't be used: with ``lateral: false`` it sends zero steering, so the ego
could not follow a left or right turn.

The ego must stay an ``MDPVehicle``: highway-env's ``RegulatedRoad`` makes every other ``ControlledVehicle`` yield
automatically at conflicts (it overwrites ``target_speed`` with 0, then with the lane speed limit), which would be a
hidden autopilot overriding the policy.

Config (``env.action``)::

    {"type": "ContinuousSpeedAction", "target_speed_range": [0, 9], "clip": true}
"""
import numpy as np
from gymnasium import spaces
from highway_env import utils
from highway_env.envs.common.action import ActionType
from highway_env.vehicle.controller import ControlledVehicle, MDPVehicle

ACTION_TYPE = "ContinuousSpeedAction"


class ContinuousSpeedVehicle(MDPVehicle):
    """``MDPVehicle`` whose target speed is set directly (any value) instead of through FASTER / SLOWER steps.

    Being an ``MDPVehicle`` exempts it from ``RegulatedRoad``'s automatic yielding, exactly like the DQN's ego.
    Between decisions ``road.act()`` calls ``act()`` without an action, which keeps tracking ``target_speed``.
    """

    def set_target_speed(self, target_speed: float) -> None:
        self.target_speed = float(target_speed)
        ControlledVehicle.act(self)  # follow road, steering_control + speed_control towards target_speed


class ContinuousSpeedAction(ActionType):
    """One-dimensional continuous action ``u`` in [-1, 1] mapped to the ego's target speed."""

    def __init__(self, env, target_speed_range=(0.0, 9.0), clip=True, **kwargs):
        super().__init__(env)
        low, high = (float(v) for v in target_speed_range)
        if not 0 <= low < high:
            raise ValueError(f"target_speed_range must satisfy 0 <= low < high, got {target_speed_range}")
        self.target_speed_range = (low, high)
        self.clip = clip
        self.last_u = None
        self.last_target_speed = None

    def space(self) -> spaces.Box:
        return spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

    @property
    def vehicle_class(self):
        return ContinuousSpeedVehicle

    def to_target_speed(self, action) -> float:
        """Map an action (scalar or shape-(1,) array) to a target speed in m/s."""
        u = np.asarray(action, dtype=np.float64).reshape(-1)
        if u.size != 1:
            raise ValueError(f"expected a single action value, got shape {np.shape(action)}")
        u = float(u[0])
        if not np.isfinite(u):
            raise ValueError(f"action must be finite, got {u}")
        if self.clip:
            u = float(np.clip(u, -1.0, 1.0))
        return float(utils.lmap(u, [-1.0, 1.0], self.target_speed_range))

    def act(self, action) -> None:
        """Set the ego's target speed. The controller then tracks it on every simulation sub-step."""
        v_ref = self.to_target_speed(action)
        self.last_u = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
        self.last_target_speed = v_ref
        self.controlled_vehicle.set_target_speed(v_ref)
