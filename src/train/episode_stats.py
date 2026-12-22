"""Per-episode statistics collected inside the env, so they also work in SB3 subprocess envs.

``EpisodeStatsWrapper`` adds ``info["episode_stats"]`` on the last step of every episode:

    reward, length, outcome, crashed, arrived, entry, destination,
    r_<component>       sum over the episode of each reward component in info["rewards"] (unweighted, as highway-env
                        reports them: collision_reward, high_speed_reward, arrived_reward, on_road_reward)
    r_proximity         sum of the proximity penalty actually added to the reward (info["reward_terms"]["proximity"]; 0 if
                        the env or the term is off). Already includes any frequency scaling
    mean_speed          mean ego speed at the decision steps [m/s]
    mean_target_speed   mean commanded target speed [m/s] (continuous action only, else NaN)
    mean_abs_du         mean |u_t - u_{t-1}| of the normalized action (continuous only): a chatter indicator
    saturation          fraction of steps with |u| >= 0.99 (continuous only): a bang-bang indicator
"""
import gymnasium as gym
import numpy as np

from src.common.outcomes import ARRIVED, CRASHED, destination_of, entry_of, episode_outcome

REWARD_COMPONENTS = ("collision_reward", "high_speed_reward", "arrived_reward", "on_road_reward")
STATS_FIELDS = ("reward", "length", "outcome", "crashed", "arrived", "entry", "destination",
                *(f"r_{c}" for c in REWARD_COMPONENTS), "r_proximity",
                "mean_speed", "mean_target_speed", "mean_abs_du", "saturation")
SATURATION_THRESHOLD = 0.99


def _scalar_action(action):
    """The continuous action as a float, or None for a discrete action."""
    a = np.asarray(action)
    if np.issubdtype(a.dtype, np.integer) or a.size != 1:
        return None
    return float(a.reshape(-1)[0])


class EpisodeStatsWrapper(gym.Wrapper):

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._entry, self._destination = entry_of(self.env), destination_of(self.env)
        self._reward, self._length = 0.0, 0
        self._components = dict.fromkeys(REWARD_COMPONENTS, 0.0)
        self._proximity = 0.0
        self._speeds, self._targets, self._actions = [], [], []
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._reward += float(reward)
        self._length += 1
        for c in REWARD_COMPONENTS:
            self._components[c] += float(info.get("rewards", {}).get(c, 0.0))
        self._proximity += float(info.get("reward_terms", {}).get("proximity", 0.0))
        self._speeds.append(float(self.env.unwrapped.vehicle.speed))
        u = _scalar_action(action)
        if u is not None:
            self._actions.append(float(np.clip(u, -1.0, 1.0)))
            self._targets.append(float(self.env.unwrapped.action_type.last_target_speed))
        if terminated or truncated:
            info = dict(info, episode_stats=self._stats(info))
        return obs, reward, terminated, truncated, info

    def _stats(self, info):
        outcome = episode_outcome(info)
        u = np.asarray(self._actions)
        return {
            "reward": self._reward, "length": self._length, "outcome": outcome,
            "crashed": outcome == CRASHED or bool(info.get("crashed", False)), "arrived": outcome == ARRIVED,
            "entry": self._entry, "destination": self._destination,
            **{f"r_{c}": v for c, v in self._components.items()},
            "r_proximity": self._proximity,
            "mean_speed": float(np.mean(self._speeds)),
            "mean_target_speed": float(np.mean(self._targets)) if self._targets else float("nan"),
            "mean_abs_du": float(np.mean(np.abs(np.diff(u)))) if u.size > 1 else float("nan"),
            "saturation": float(np.mean(np.abs(u) >= SATURATION_THRESHOLD)) if u.size else float("nan"),
        }
