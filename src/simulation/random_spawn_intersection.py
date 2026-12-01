"""Intersection environment with a configurable ego entry and a random destination.

Subclasses highway-env's ``IntersectionEnv``:
  - ``spawn_entry``: 0-3 for a fixed entry arm (0 = south), ``None`` for a random arm each episode
  - ``destination``: ``None`` draws a random exit from the three arms other than the ego's entry
  - ``action.type``: highway-env's types, or ``"ContinuousSpeedAction"`` (see ``continuous_action.py``)

Registered as ``intersection-random-spawn-v0``.
"""
import gymnasium as gym
import numpy as np
from highway_env import utils
from highway_env.envs.common.observation import observation_factory
from highway_env.envs.intersection_env import IntersectionEnv

from src.simulation.continuous_action import ACTION_TYPE as CONTINUOUS_SPEED_ACTION
from src.simulation.continuous_action import ContinuousSpeedAction

ENV_ID = "intersection-random-spawn-v0"


class RandomSpawnIntersectionEnv(IntersectionEnv):

    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        config.update({
            "spawn_entry": 0,  # 0-3 for a fixed entry, None for random
        })
        return config

    def define_spaces(self) -> None:
        """Same as the parent, plus the continuous target-speed action (highway-env's factory can't be extended)."""
        if self.config["action"].get("type") != CONTINUOUS_SPEED_ACTION:
            super().define_spaces()
            return
        action_cfg = {k: v for k, v in self.config["action"].items() if k != "type"}
        self.observation_type = observation_factory(self, self.config["observation"])
        self.action_type = ContinuousSpeedAction(self, **action_cfg)
        self.observation_space = self.observation_type.space()
        self.action_space = self.action_type.space()

    def _make_vehicles(self, n_vehicles: int = 10) -> None:
        """Same as the parent, but with a configurable ego entry and a random destination."""
        # Other vehicles: same IDM tuning as the parent (note: mutates the IDM class attributes globally)
        vehicle_type = utils.class_from_path(self.config["other_vehicles_type"])
        vehicle_type.DISTANCE_WANTED = 7
        vehicle_type.COMFORT_ACC_MAX = 6
        vehicle_type.COMFORT_ACC_MIN = -3

        # Random traffic, then let it settle for a few seconds
        simulation_steps = 3
        for t in range(n_vehicles - 1):
            self._spawn_vehicle(np.linspace(0, 80, n_vehicles)[t])
        for _ in range(simulation_steps):
            for _ in range(self.config["simulation_frequency"]):
                self.road.act()
                self.road.step(1 / self.config["simulation_frequency"])

        # Challenger vehicle
        self._spawn_vehicle(60, spawn_probability=1.0, go_straight=True, position_deviation=0.1,
                            speed_deviation=0.0)

        # Controlled vehicles
        self.controlled_vehicles = []
        for _ in range(self.config["controlled_vehicles"]):
            spawn_entry = self.config["spawn_entry"]
            if spawn_entry is None:
                spawn_entry = self.np_random.integers(0, 4)
            ego_lane = self.road.network.get_lane((f"o{spawn_entry}", f"ir{spawn_entry}", 0))

            if self.config["destination"] is not None:
                destination = self.config["destination"]
            else:
                other_exits = [i for i in range(4) if i != spawn_entry]
                destination = f"o{self.np_random.choice(other_exits)}"

            ego_vehicle = self.action_type.vehicle_class(
                self.road,
                ego_lane.position(60.0 + 5.0 * self.np_random.normal(1.0), 0.0),
                speed=ego_lane.speed_limit,
                heading=ego_lane.heading_at(60.0),
            )
            try:
                ego_vehicle.plan_route_to(destination)
                ego_vehicle.speed_index = ego_vehicle.speed_to_index(ego_lane.speed_limit)
                ego_vehicle.target_speed = ego_vehicle.index_to_speed(ego_vehicle.speed_index)
            except AttributeError:
                pass

            self.road.vehicles.append(ego_vehicle)
            self.controlled_vehicles.append(ego_vehicle)
            for v in self.road.vehicles:  # Prevent early collisions
                if v is not ego_vehicle and np.linalg.norm(v.position - ego_vehicle.position) < 20:
                    self.road.vehicles.remove(v)


gym.register(id=ENV_ID, entry_point="src.simulation.random_spawn_intersection:RandomSpawnIntersectionEnv")
