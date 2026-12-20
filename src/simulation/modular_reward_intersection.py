"""``RandomSpawnIntersectionEnv`` whose reward arithmetic lives in ``src/common/rewards``.

Dynamics, observations, termination and truncation are inherited unchanged; only the per-vehicle reward hooks are
overridden. Behaviour-identical to the baseline class (see tests/unit/test_modular_reward.py).
Select it with ``--set env.id=intersection-random-spawn-modular-reward-v0``.
``info["rewards"]`` keeps its keys; ``info["reward_terms"]`` adds the weighted terms and formula stages.
"""
import gymnasium as gym

from src.common.rewards import RewardConfig, VehicleSnapshot, compute_reward
from src.simulation.random_spawn_intersection import RandomSpawnIntersectionEnv

MODULAR_ENV_ID = "intersection-random-spawn-modular-reward-v0"


class ModularRewardIntersectionEnv(RandomSpawnIntersectionEnv):

    def _snapshot(self, vehicle) -> VehicleSnapshot:
        return VehicleSnapshot(speed=vehicle.speed, crashed=vehicle.crashed, arrived=self.has_arrived(vehicle),
                               on_road=vehicle.on_road)

    def _result(self, vehicle):
        return compute_reward(self._snapshot(vehicle), RewardConfig.from_env_config(self.config))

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
        }
        return info


gym.register(id=MODULAR_ENV_ID,
             entry_point="src.simulation.modular_reward_intersection:ModularRewardIntersectionEnv")
