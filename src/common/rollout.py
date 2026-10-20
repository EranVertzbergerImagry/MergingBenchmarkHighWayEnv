"""The single act/step episode loop used by evaluation, demos, the viewer and the debug tracer."""
import numpy as np

from src.common.outcomes import ARRIVED, destination_of, entry_of, episode_outcome

TRACE_FIELDS = ("obs", "actions", "rewards", "terminated", "truncated")


def run_episode(env, policy, seed=None, trace=False, on_step=None):
    """Run one episode with ``policy(obs) -> action``.

    Returns a dict with seed, entry, destination, outcome, crashed, arrived, steps and total reward.
    With ``trace=True`` it also holds per-step arrays: obs (steps + 1 rows, including the reset
    observation), actions, rewards, terminated, truncated.
    ``on_step(step, obs, action, reward, info)`` is called after every step if given.
    """
    obs, info = env.reset(seed=seed)
    result = {"seed": seed, "entry": entry_of(env), "destination": destination_of(env)}
    record = {field: [] for field in TRACE_FIELDS}
    record["obs"].append(obs)
    done, total_reward, steps = False, 0.0, 0
    while not done:
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        steps += 1
        if trace:
            for field, value in zip(TRACE_FIELDS, (obs, action, reward, terminated, truncated)):
                record[field].append(value)
        if on_step is not None:
            on_step(steps, obs, action, reward, info)
    outcome = episode_outcome(info)
    result.update(outcome=outcome, crashed=bool(info.get("crashed", False)), arrived=outcome == ARRIVED,
                  steps=steps, reward=total_reward)
    if trace:
        result.update({field: np.asarray(values) for field, values in record.items()})
    return result
