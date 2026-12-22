"""``RandomSpawnIntersectionEnv`` whose reward arithmetic lives in ``src/common/rewards``.

Dynamics, observations, termination and truncation are inherited unchanged; only the per-vehicle reward hooks are
overridden. Behaviour-identical to the baseline class (see tests/unit/test_modular_reward.py).
Select it with ``--set env.id=intersection-random-spawn-modular-reward-v0``.
``info["rewards"]`` keeps its keys; ``info["reward_terms"]`` adds the weighted terms, formula stages and the optional
proximity penalty (``env.proximity_reward``, disabled by default; see src/common/rewards/proximity_reward.py).
"""
import gymnasium as gym

import numpy as np

from src.common.rewards import (ProximitySnapshot, ProximityVehicleSnapshot, RewardConfig, VehicleSnapshot,
                                compute_reward)
from src.simulation.random_spawn_intersection import RandomSpawnIntersectionEnv

MODULAR_ENV_ID = "intersection-random-spawn-modular-reward-v0"


class ModularRewardIntersectionEnv(RandomSpawnIntersectionEnv):

    def _snapshot(self, vehicle) -> VehicleSnapshot:
        return VehicleSnapshot(speed=vehicle.speed, crashed=vehicle.crashed, arrived=self.has_arrived(vehicle),
                               on_road=vehicle.on_road)

    @staticmethod
    def _vehicle_snapshot(v) -> ProximityVehicleSnapshot:
        """Immutable world-frame copy of a vehicle's centre, velocity vector, heading and footprint size."""
        return ProximityVehicleSnapshot(position=tuple(float(x) for x in v.position),
                                        velocity=tuple(float(x) for x in np.asarray(v.velocity)),
                                        heading=float(v.heading), length=float(v.LENGTH), width=float(v.WIDTH))

    def _proximity_snapshot(self, vehicle) -> ProximitySnapshot:
        """``vehicle`` against every other vehicle on the road (not only the observed ones)."""
        others = tuple(self._vehicle_snapshot(v) for v in self.road.vehicles if v is not vehicle)
        return ProximitySnapshot(ego=self._vehicle_snapshot(vehicle), others=others)

    def _result(self, vehicle):
        """Pure function of the current state: calling it repeatedly never accumulates anything."""
        cfg = RewardConfig.from_env_config(self.config)
        proximity = self._proximity_snapshot(vehicle) if cfg.proximity.active else None
        return compute_reward(self._snapshot(vehicle), cfg, proximity)

    def _agent_reward(self, action, vehicle) -> float:
        return self._result(vehicle).total

    def _agent_rewards(self, action, vehicle) -> dict:
        return self._result(vehicle).raw

    def _info(self, obs, action) -> dict:
        info = super()._info(obs, action)
        results = [self._result(v) for v in self.controlled_vehicles]
        info["reward_terms"] = {
            "weighted": {k: sum(r.weighted[k] for r in results) / len(results) for k in results[0].weighted},
            "stages": {k: sum(r.stages[k] for r in results) / len(results) for k in results[0].stages},
            # penalty included in the reward (0 on terminal transitions) and the one the formula gives before gating
            "proximity": sum(r.proximity for r in results) / len(results),
            "proximity_ungated": sum(r.proximity_ungated for r in results) / len(results),
        }
        return info


gym.register(id=MODULAR_ENV_ID,
             entry_point="src.simulation.modular_reward_intersection:ModularRewardIntersectionEnv")
