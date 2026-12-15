"""Per-observation diagnostics of a squashed-Gaussian PPO policy (``ppo_v3`` / ``ppo_v4``), without changing training.

- ``squashed_policy_params(policy, obs)``: latent mean ``mu(s)``, ``log_std(s)`` (raw and clamped) and ``std(s)``
  for a batch of observations; for PPO v3 the state-independent ``log_std`` broadcast to every state
- ``distribution_stats(...)``: mean / median / p10 / p90 of ``mu``, ``log_std``, ``std`` and the executed action,
  the fraction of near-saturated executed actions (``|a| > 0.95``), how often the log-std clamp is active, and
  non-finite counts
- ``probe_observations(env_cfg)``: a small fixed set of observations from different driving states (episode start,
  approaching / inside the intersection at constant speed, fast, standing at the entry), so the state dependence of
  ``std(s)`` is measured on the same states over training, not only through rollout averages
"""
import numpy as np
import torch
from stable_baselines3.common.policies import BasePolicy

from src.common.outcomes import destination_of
from src.models.ppo_policies import SquashedGaussianPPOPolicy, StateDependentStdSquashedGaussianPPOPolicy

NEAR_SATURATION = 0.95
DISTRIBUTION_STAT_KEYS = tuple(
    [f"{name}_{stat}" for name in ("mu", "log_std", "std", "action") for stat in ("mean", "median", "p10", "p90")]
    + ["log_std_min", "log_std_max", "action_sat095_frac", "log_std_clamped_frac",
       "nonfinite_mu", "nonfinite_log_std", "nonfinite_action"])

# (script name, constant action u, steps at which the observation is recorded); u = -1 / 0 / +1 -> 0 / 4.5 / 9 m/s
PROBE_SCRIPTS = (("cruise", 0.0, (0, 3, 6, 9)), ("fast", 1.0, (2, 4)), ("stopped", -1.0, (5,)))
PROBE_SEEDS = (0, 1, 2, 3)


@torch.no_grad()
def squashed_policy_params(policy, observations, chunk=4096):
    """``(mu, raw_log_std, log_std, std)`` arrays of shape (N, action_dim) for ``observations``.

    ``raw_log_std`` is the log-std head output before the clamp (equal to ``log_std`` for PPO v3)."""
    if not isinstance(policy, SquashedGaussianPPOPolicy):
        raise TypeError(f"needs a SquashedGaussianPPOPolicy, got {type(policy).__name__}")
    obs = torch.as_tensor(np.asarray(observations), dtype=torch.float32, device=policy.device)
    mus, raws, logs = [], [], []
    for i in range(0, len(obs), chunk):
        batch = obs[i:i + chunk]
        if isinstance(policy, StateDependentStdSquashedGaussianPPOPolicy):
            mu, raw, log_std = policy.distribution_params(batch)
        else:
            features = BasePolicy.extract_features(policy, batch, policy.pi_features_extractor)
            mu = policy.action_net(policy.mlp_extractor.forward_actor(features))
            raw = log_std = policy.log_std.expand_as(mu)
        mus.append(mu)
        raws.append(raw)
        logs.append(log_std)
    mu, raw, log_std = (torch.cat(x).cpu().numpy().astype(np.float64) for x in (mus, raws, logs))
    return mu, raw, log_std, np.exp(log_std)


def _quantiles(prefix, x):
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return {f"{prefix}_{s}": float("nan") for s in ("mean", "median", "p10", "p90")}
    p10, median, p90 = np.percentile(finite, [10, 50, 90])
    return {f"{prefix}_mean": float(finite.mean()), f"{prefix}_median": float(median),
            f"{prefix}_p10": float(p10), f"{prefix}_p90": float(p90)}


def distribution_stats(mu, raw_log_std, log_std, actions, log_std_bounds=None):
    """Summary statistics (``DISTRIBUTION_STAT_KEYS``) over states; ``actions`` are executed actions in [-1, 1]."""
    mu, raw, log_std, actions = (np.asarray(x, dtype=np.float64).reshape(-1)
                                 for x in (mu, raw_log_std, log_std, actions))
    std = np.exp(log_std)
    finite_log_std = log_std[np.isfinite(log_std)]
    stats = {**_quantiles("mu", mu), **_quantiles("log_std", log_std), **_quantiles("std", std),
             **_quantiles("action", actions),
             "log_std_min": float(finite_log_std.min()) if finite_log_std.size else float("nan"),
             "log_std_max": float(finite_log_std.max()) if finite_log_std.size else float("nan"),
             "action_sat095_frac": float(np.mean(np.abs(actions) > NEAR_SATURATION)),
             "log_std_clamped_frac": 0.0,
             "nonfinite_mu": int(np.sum(~np.isfinite(mu))), "nonfinite_log_std": int(np.sum(~np.isfinite(raw))),
             "nonfinite_action": int(np.sum(~np.isfinite(actions)))}
    if log_std_bounds is not None:
        low, high = log_std_bounds
        stats["log_std_clamped_frac"] = float(np.mean((raw < low) | (raw > high)))
    return stats


def policy_log_std_bounds(policy):
    return getattr(policy, "log_std_bounds", None)


def probe_observations(env_cfg, seeds=PROBE_SEEDS, scripts=PROBE_SCRIPTS):
    """Fixed observations from scripted episodes: ``(obs (N, vehicles, features), labels, info dicts)``.

    For every seed and script the ego drives with a constant action (``cruise``: u = 0, 4.5 m/s; ``fast``: u = +1,
    9 m/s; ``stopped``: u = -1, standing at the entry) and the observation is recorded at the script's steps (if the episode is still
    running). Deterministic for a given env config: the env is seeded, the actions are fixed.
    """
    from src.simulation.env_factory import make_env  # models -> simulation is allowed; imported here to keep it light
    env = make_env(env_cfg)
    obs_list, labels, infos = [], [], []
    try:
        for seed in seeds:
            for name, u, record_at in scripts:
                obs, _ = env.reset(seed=seed)
                destination = destination_of(env)
                for step in range(max(record_at) + 1):
                    if step in record_at:
                        vehicle = env.unwrapped.vehicle
                        obs_list.append(np.array(obs, dtype=np.float32))
                        labels.append(f"seed{seed}_{name}_t{step}")
                        infos.append({"seed": seed, "script": name, "step": step,
                                      "ego_speed": float(vehicle.speed), "destination": destination,
                                      "vehicles_observed": int(np.sum(obs[:, 0] > 0)) - 1})
                    obs, _, terminated, truncated, _ = env.step(np.array([u], dtype=np.float32))
                    if terminated or truncated:
                        break
    finally:
        env.close()
    return np.stack(obs_list), labels, infos
