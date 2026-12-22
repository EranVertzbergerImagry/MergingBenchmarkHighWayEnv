"""Per-episode reward trace for the demo videos: one sample per policy decision, plus realized returns-to-go.

``G_t`` depends on the rewards *after* ``t``, so it is only known once the episode has ended. The demo therefore runs
each episode twice (see ``demo.py``): a trace pass without recording that fills an ``EpisodeVisualizationTrace``, then a
recording pass that replays the recorded actions while the panels draw the finished trace.

Conventions
- Sample ``k`` is the transition ``k`` (``env.step(action_k)``); its time ``t_k`` is the simulation time at the **end** of
  the transition, read from the env (``steps / simulation_frequency``), so ``t_k = (k + 1) / policy_frequency``.
- ``rewards[k]`` is the scalar the env returned (not a sum of diagnostics: arrival override, on-road gating and
  normalisation make the diagnostic terms non-additive). ``terms`` holds the **weighted continuous components** of
  ``info["reward_terms"]["weighted"]`` (``high_speed_reward``) and the proximity penalty actually included in the
  reward (``info["reward_terms"]["proximity"]``). They are missing on envs without ``reward_terms`` (baseline env id).
  Collision and arrival are events, not continuous terms: they are kept as ``event`` of the last step.
- ``returns[k] = rewards[k] + gamma * returns[k + 1]``, ``returns[T] = 0``: the **realized finite-episode discounted
  return-to-go**. No critic bootstrap and no entropy term, so for a time-limit truncation it is only the observed
  horizon and not what a SAC critic estimates.
"""
from dataclasses import dataclass, field

import numpy as np

from src.common.outcomes import ARRIVED, CRASHED
from src.common.rollout import run_episode

CONTINUOUS_TERMS = ("high_speed_reward",)  # weighted components of info["reward_terms"]["weighted"] that are per-step
PROXIMITY = "proximity"


def discounted_returns(rewards, gamma):
    """Backward ``G[k] = r[k] + gamma * G[k + 1]`` with ``G[T] = 0``; same length as ``rewards``."""
    rewards = np.asarray(rewards, dtype=float)
    returns = np.zeros(len(rewards))
    running = 0.0
    for k in range(len(rewards) - 1, -1, -1):
        running = rewards[k] + gamma * running
        returns[k] = running
    return returns


def extract_terms(info):
    """Weighted continuous reward components of one step's ``info`` (``{}`` if the env has no ``reward_terms``)."""
    terms = info.get("reward_terms")
    if not terms:
        return {}
    out = {name: float(terms["weighted"][name]) for name in CONTINUOUS_TERMS if name in terms.get("weighted", {})}
    if PROXIMITY in terms:
        out[PROXIMITY] = float(terms[PROXIMITY])
    return out


@dataclass
class EpisodeVisualizationTrace:
    seed: int
    gamma: float
    policy_frequency: float
    duration: float
    times: np.ndarray              # t_k, end of transition k [s]
    actions: np.ndarray
    rewards: np.ndarray            # reward returned by env.step
    terminated: np.ndarray
    truncated: np.ndarray
    terms: dict = field(default_factory=dict)  # name -> array, weighted continuous components
    outcome: str = ""
    event: str = None              # "collision" | "arrival" | None (timeout / stall), on the last step

    def __post_init__(self):
        self.returns = discounted_returns(self.rewards, self.gamma)

    def __len__(self):
        return len(self.rewards)


def collect_trace(env, policy, seed, gamma):
    """Run one episode with ``policy(obs) -> action`` and return ``(EpisodeVisualizationTrace, run_episode result)``."""
    infos, times = [], []
    base = env.unwrapped

    def on_step(step, obs, action, reward, info):
        infos.append(extract_terms(info))
        times.append(base.steps / base.config["simulation_frequency"])

    result = run_episode(env, policy, seed=seed, trace=True, on_step=on_step)
    names = sorted({n for terms in infos for n in terms})
    terms = {n: np.array([t.get(n, 0.0) for t in infos]) for n in names}
    event = "collision" if result["outcome"] == CRASHED else "arrival" if result["outcome"] == ARRIVED else None
    trace = EpisodeVisualizationTrace(
        seed=seed, gamma=gamma, policy_frequency=base.config["policy_frequency"], duration=base.config["duration"],
        times=np.array(times), actions=result["actions"], rewards=np.asarray(result["rewards"], dtype=float),
        terminated=result["terminated"], truncated=result["truncated"], terms=terms, outcome=result["outcome"],
        event=event)
    return trace, result


class ReplayMismatch(RuntimeError):
    """The replayed episode differs from the traced one: its return curve would belong to another trajectory."""


def check_replay(trace, replay):
    """Raise ``ReplayMismatch`` unless the replay produced the traced rewards, flags and length."""
    n = len(trace)
    if replay["steps"] != n:
        raise ReplayMismatch(f"episode length {replay['steps']} != traced {n}")
    for name, a, b in (("rewards", trace.rewards, replay["rewards"]), ("terminated", trace.terminated, replay["terminated"]),
                       ("truncated", trace.truncated, replay["truncated"])):
        if not np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float)):
            raise ReplayMismatch(f"{name} differ between trace and replay")
    if replay["outcome"] != trace.outcome:
        raise ReplayMismatch(f"outcome {replay['outcome']} != traced {trace.outcome}")


def gamma_of(agent_cfg):
    """Discount factor from a resolved agent config (SB3 profiles: ``hyperparameters.gamma``; DQN: ``gamma``),
    ``None`` if it has none."""
    gamma = agent_cfg.get("hyperparameters", {}).get("gamma", agent_cfg.get("gamma"))
    return None if gamma is None else float(gamma)
