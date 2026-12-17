"""Stable-Baselines3 callbacks for continuous-action training runs.

- ``EpisodeLogCallback``: one ``episodes.csv`` row per finished training episode (same first columns as the DQN's
  ``TrainingTracker``, so ``visualize.plotting`` works unchanged) + rolling rates in TensorBoard
- ``PeriodicEvalCallback``: every ``interval`` env steps, a deterministic evaluation on fixed seeds
  (``seed_base + i``) with the same code as ``src.evaluate`` -> ``eval_curve.csv``; keeps ``checkpoint-best.zip``
  (highest average return)
- ``CheckpointEveryCallback``: ``checkpoint-<steps>.zip`` every ``interval`` env steps
- ``PPODiagnosticsCallback`` (PPO only): action-saturation / policy-mean statistics of every rollout and the PPO
  update statistics -> ``ppo_diagnostics.csv`` + TensorBoard ``diag/*``
- ``SquashedPPODiagnosticsCallback`` (``SquashedGaussianPPOPolicy``): the same plus latent / executed-action
  statistics, actor gradient norm and numerical-health counters
- ``StateDependentPPODiagnosticsCallback`` (``StateDependentStdSquashedGaussianPPOPolicy``): the same plus
  per-observation ``mu`` / ``log_std`` / ``std`` / executed-action quantiles and ``std(s)`` on fixed probe states
"""
import csv
import math
import time
from collections import deque

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import BasePolicy

from src.evaluate.evaluate import run_evaluation
from src.evaluate.report import summarize
from src.models.policy_diagnostics import (DISTRIBUTION_STAT_KEYS, distribution_stats, policy_log_std_bounds,
                                           squashed_policy_params)
from src.models.ppo_policies import SquashedGaussianPPOPolicy, StateDependentStdSquashedGaussianPPOPolicy
from src.models.sb3_agents import ContinuousAgent
from src.train.episode_stats import STATS_FIELDS
from src.visualize.plotting import generate_training_plot

EPISODE_FIELDS = ("episode", "reward", "length", "crashed", "arrived", "destination", "timesteps", "wall_time_s",
                  *(f for f in STATS_FIELDS if f not in ("reward", "length", "crashed", "arrived", "destination")))
EVAL_FIELDS = ("timesteps", "wall_time_s", "episodes", "arrived_pct", "crashed_pct", "stall_pct", "avg_reward")


def _fmt(value):
    if isinstance(value, float):
        return "nan" if np.isnan(value) else f"{value:.4f}"
    return value


def next_multiple(steps, interval):
    """First multiple of ``interval`` above ``steps``: the step of the next periodic event. A warm-started run begins
    at the checkpoint's step count, not 0, so its first event is the next multiple, not ``interval``."""
    return (steps // interval + 1) * interval


class _Timed(BaseCallback):
    def __init__(self, start_time=None):
        super().__init__()
        self.start_time = start_time

    def _on_training_start(self):
        if self.start_time is None:
            self.start_time = time.time()

    def wall_time(self):
        return time.time() - self.start_time


class EpisodeLogCallback(_Timed):

    def __init__(self, episodes_csv, plot_path=None, description="", plot_interval=50, window=100, start_time=None):
        super().__init__(start_time)
        self.episodes_csv = episodes_csv
        self.plot_path = plot_path
        self.description = description
        self.plot_interval = plot_interval
        self.episodes = 0
        self.recent = deque(maxlen=window)

    def _on_training_start(self):
        super()._on_training_start()
        with open(self.episodes_csv, "w", newline="") as f:
            csv.writer(f).writerow(EPISODE_FIELDS)

    def _on_step(self):
        for info in self.locals["infos"]:
            stats = info.get("episode_stats")
            if stats is None:
                continue
            self.episodes += 1
            row = {**stats, "episode": self.episodes, "timesteps": self.num_timesteps,
                   "wall_time_s": self.wall_time()}
            with open(self.episodes_csv, "a", newline="") as f:
                csv.writer(f).writerow([_fmt(row[k]) for k in EPISODE_FIELDS])
            self.recent.append(stats)
            self._record()
            if self.plot_path and self.episodes % self.plot_interval == 0:
                try:
                    generate_training_plot(self.episodes_csv, self.plot_path, description=self.description,
                                           auto_refresh=True)
                except Exception as e:  # a broken plot must never stop training
                    print(f"  (training plot update failed: {e})")
        return True

    def _record(self):
        recent = list(self.recent)
        self.logger.record("episode/arrived_rate", np.mean([s["arrived"] for s in recent]))
        self.logger.record("episode/crashed_rate", np.mean([s["crashed"] for s in recent]))
        for key in ("reward", "length", "mean_speed", "mean_target_speed", "mean_abs_du", "saturation"):
            self.logger.record(f"episode/{key}", float(np.nanmean([s[key] for s in recent])))


class PeriodicEvalCallback(_Timed):

    def __init__(self, env_cfg, eval_csv, interval, episodes, seed_base, best_path=None, start_time=None,
                 verbose=0):
        super().__init__(start_time)
        self.env_cfg = env_cfg
        self.eval_csv = eval_csv
        self.interval = interval
        self.episodes = episodes
        self.seed_base = seed_base
        self.best_path = best_path
        self.verbose = verbose
        self.best_reward = -np.inf
        self._next = interval

    def _on_training_start(self):
        super()._on_training_start()
        if self.interval:
            self._next = next_multiple(self.num_timesteps, self.interval)
        with open(self.eval_csv, "w", newline="") as f:
            csv.writer(f).writerow(EVAL_FIELDS)
        self.eval_csv.with_name("eval_episodes.csv").unlink(missing_ok=True)

    def _on_step(self):
        if self.interval and self.num_timesteps >= self._next:
            self._next = next_multiple(self.num_timesteps, self.interval)
            self.evaluate()
        return True

    def _write_episode_rows(self, rows):
        """Per-episode evaluation rows (reward std, duration, speed, acceleration) -> ``eval_episodes.csv``."""
        path = self.eval_csv.with_name("eval_episodes.csv")
        fields = ("timesteps", "episode", "seed", "outcome", "reward", "steps", "duration_s", "mean_speed",
                  "mean_abs_acc", "max_decel", "max_acc", "mean_abs_du_target")
        new = not path.exists()
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(fields)
            for r in rows:
                writer.writerow([self.num_timesteps if k == "timesteps" else _fmt(r[k]) for k in fields])

    def evaluate(self):
        agent = ContinuousAgent(self.model).eval()
        # eval() only puts the policy in eval mode; SB3 switches back to training mode itself in train()
        rows = run_evaluation(self.env_cfg, agent, self.episodes, self.seed_base, detail=True)
        self._write_episode_rows(rows)
        summary = summarize(rows)
        row = {"timesteps": self.num_timesteps, "wall_time_s": self.wall_time(), **summary}
        with open(self.eval_csv, "a", newline="") as f:
            csv.writer(f).writerow([_fmt(row[k]) for k in EVAL_FIELDS])
        for key in ("arrived_pct", "crashed_pct", "stall_pct", "avg_reward"):
            self.logger.record(f"eval/{key}", summary[key])
        if self.verbose:
            print(f"  [eval @ {self.num_timesteps} steps] arrived {summary['arrived_pct']:.0f}%  "
                  f"crashed {summary['crashed_pct']:.0f}%  stall {summary['stall_pct']:.0f}%  "
                  f"avg reward {summary['avg_reward']:.2f}")
        if self.best_path and summary["avg_reward"] > self.best_reward:
            self.best_reward = summary["avg_reward"]
            agent.save(self.best_path)
        return summary


class CheckpointEveryCallback(BaseCallback):

    def __init__(self, run_dir, interval):
        super().__init__()
        self.run_dir = run_dir
        self.interval = interval
        self._next = interval

    def _on_training_start(self):
        if self.interval:
            self._next = next_multiple(self.num_timesteps, self.interval)

    def _on_step(self):
        if self.interval and self.num_timesteps >= self._next:
            self._next = next_multiple(self.num_timesteps, self.interval)
            ContinuousAgent(self.model).save(self.run_dir / f"checkpoint-{self.num_timesteps}.zip")
        return True


SATURATION_THRESHOLD = 0.99  # |clip(a)| >= 0.99 counts as saturated (a = +0.99 is v_ref = 8.96 m/s)
ROLLOUT_DIAG_KEYS = ("saturation_frac", "sat_high_frac", "mean_action_mean", "mean_action_std", "pre_tanh_abs_mean",
                     "policy_std")
UPDATE_TRAIN_KEYS = ("approx_kl", "clip_fraction", "explained_variance", "std", "learning_rate", "entropy_loss",
                     "policy_gradient_loss", "value_loss", "loss")
DIAG_FIELDS = ("rollout", "timesteps", *ROLLOUT_DIAG_KEYS, "epochs_completed", *UPDATE_TRAIN_KEYS)


def rollout_action_stats(actions, threshold=SATURATION_THRESHOLD):
    """Saturation of the (clipped) rollout actions: ``saturation_frac``, ``sat_high_frac``."""
    a = np.clip(np.asarray(actions, dtype=np.float64).reshape(-1), -1.0, 1.0)
    return {"saturation_frac": float(np.mean(np.abs(a) >= threshold)), "sat_high_frac": float(np.mean(a >= threshold))}


@torch.no_grad()
def policy_mean_stats(policy, observations, chunk=4096):
    """Statistics of the policy *mean* over ``observations`` (one batched forward pass, no env steps).

    ``pre_tanh_abs_mean`` is the mean |action_net output|; for a plain ``MlpPolicy`` that output is the mean itself.
    For ``SquashedGaussianPPOPolicy`` the mean statistics are those of the deterministic action ``tanh(mu)``.
    """
    pre = policy_latent_means(policy, observations, chunk)
    means = torch.tanh(pre) if isinstance(policy, SquashedGaussianPPOPolicy) else pre
    means = means.cpu().numpy().reshape(-1)
    return {"mean_action_mean": float(means.mean()), "mean_action_std": float(means.std()),
            "pre_tanh_abs_mean": float(pre.abs().mean()), "policy_std": policy_std_mean(policy, observations, chunk)}


@torch.no_grad()
def policy_std_mean(policy, observations, chunk=4096):
    """Mean action std: ``exp(log_std)`` (state-independent), or the mean of ``std(s)`` over ``observations`` for a
    ``StateDependentStdSquashedGaussianPPOPolicy``."""
    if isinstance(policy, StateDependentStdSquashedGaussianPPOPolicy):
        return float(squashed_policy_params(policy, observations, chunk)[3].mean())
    return float(torch.exp(policy.log_std).mean())


@torch.no_grad()
def policy_latent_means(policy, observations, chunk=4096):
    """``action_net`` output (before any tanh) for ``observations``, shape (N, action_dim)."""
    obs = torch.as_tensor(np.asarray(observations), dtype=torch.float32, device=policy.device)
    pre = []
    for i in range(0, len(obs), chunk):
        # the actor's encoder only (ActorCriticPolicy.extract_features would also run the critic's)
        features = BasePolicy.extract_features(policy, obs[i:i + chunk], policy.pi_features_extractor)
        latent_pi = policy.mlp_extractor.forward_actor(features)
        pre.append(policy.action_net(latent_pi))
    return torch.cat(pre)


class PPODiagnosticsCallback(BaseCallback):
    """After every PPO rollout: saturation of the rollout actions and statistics of the policy mean on the rollout
    observations; after every update: the epochs it ran and SB3's ``train/*`` statistics.

    One ``ppo_diagnostics.csv`` row per rollout k holds the rollout statistics of rollout k (the policy that collected
    it) and the statistics of the update made on it. ``epochs_completed`` = optimizer steps / minibatches per epoch,
    so a value below ``n_epochs`` (possibly fractional) means ``target_kl`` stopped the update early.

    TensorBoard: ``diag/<rollout key>`` at the step of its rollout; ``diag/epochs_completed`` of update k at the step of
    rollout k + 1, next to SB3's own ``train/*`` values of that update (SB3 dumps them one rollout later).
    """

    fields = DIAG_FIELDS

    def __init__(self, diag_csv):
        super().__init__()
        self.diag_csv = diag_csv
        self.rollouts = 0
        self._pending = None  # row of the last rollout, waiting for the statistics of its update
        self._opt_steps = 0
        self._hook = None

    def _on_training_start(self):
        with open(self.diag_csv, "w", newline="") as f:
            csv.writer(f).writerow(self.fields)
        self._hook = self.model.policy.optimizer.register_step_post_hook(self._count_step)

    def _count_step(self, *_):
        self._opt_steps += 1

    def _on_step(self):
        return True

    def _minibatches_per_epoch(self):
        return math.ceil(self.model.n_steps * self.model.n_envs / self.model.batch_size)

    def _finish_pending(self):
        """Attach the statistics of the update made on the pending rollout and write its row."""
        if self._pending is None:
            return
        epochs = self._opt_steps / self._minibatches_per_epoch()
        self._opt_steps = 0
        values = self.model.logger.name_to_value
        row = {**self._pending, "epochs_completed": epochs,
               **{k: float(values[f"train/{k}"]) if f"train/{k}" in values else float("nan")
                  for k in UPDATE_TRAIN_KEYS}}
        self.logger.record("diag/epochs_completed", epochs)
        for key, value in self._update_stats(row).items():
            self.logger.record(f"diag/{key}", value)
            row[key] = value
        with open(self.diag_csv, "a", newline="") as f:
            csv.writer(f).writerow([f"{row[k]:.6g}" if isinstance(row[k], float) else row[k] for k in self.fields])
        self._pending = None

    def _on_rollout_end(self):
        self._finish_pending()  # the update on the previous rollout has run by now
        buffer = self.model.rollout_buffer
        obs = buffer.observations.reshape(-1, *buffer.obs_shape)
        stats = self._rollout_stats(buffer, obs)
        for key, value in stats.items():
            self.logger.record(f"diag/{key}", value)
        self.rollouts += 1
        self._pending = {"rollout": self.rollouts, "timesteps": self.num_timesteps, **stats}

    def _rollout_stats(self, buffer, obs):
        return {**rollout_action_stats(buffer.actions), **policy_mean_stats(self.model.policy, obs)}

    def _update_stats(self, row):
        """Extra statistics of the update just finished (subclasses); ``row`` holds the ones gathered so far."""
        return {}

    def _on_training_end(self):
        self._finish_pending()  # the last update; SB3 never dumps its train/* values, so dump them here
        self.logger.dump(self.num_timesteps)
        if self._hook is not None:
            self._hook.remove()
            self._hook = None


SQUASHED_ROLLOUT_KEYS = ("latent_mu_mean", "latent_mu_std", "latent_mu_min", "latent_mu_max", "latent_mu_gt3_frac",
                         "det_action_mean", "det_action_std", "det_action_sat_frac",
                         "sampled_action_mean", "sampled_action_std", "sampled_action_sat_frac",
                         "sampled_action_gt0999_count", "sampled_action_at_bound_count", "latent_sigma",
                         "nonfinite_old_log_prob")
SQUASHED_UPDATE_KEYS = ("entropy_estimate", "actor_grad_norm", "actor_grad_norm_max", "nonfinite_grad_steps",
                        "nonfinite_log_prob", "post_update_ratio_max_dev", "nonfinite_ratio")
SQUASHED_DIAG_FIELDS = (*DIAG_FIELDS, *SQUASHED_ROLLOUT_KEYS, *SQUASHED_UPDATE_KEYS)


def squashed_action_stats(latent_mu, latent_samples, threshold=SATURATION_THRESHOLD):
    """Latent mean ``mu`` (over the rollout states), deterministic action ``tanh(mu)`` and executed (sampled)
    action ``tanh(z)`` of a ``SquashedGaussianPPOPolicy`` rollout. Pre-squash saturation (|mu| > 3, tanh(3) = 0.995)
    and executed-action saturation (|a| > 0.99) are reported separately."""
    mu = np.asarray(latent_mu, dtype=np.float64).reshape(-1)
    det = np.tanh(mu)
    a = np.tanh(np.asarray(latent_samples, dtype=np.float32)).astype(np.float64).reshape(-1)  # as executed
    return {"latent_mu_mean": float(mu.mean()), "latent_mu_std": float(mu.std()), "latent_mu_min": float(mu.min()),
            "latent_mu_max": float(mu.max()), "latent_mu_gt3_frac": float(np.mean(np.abs(mu) > 3.0)),
            "det_action_mean": float(det.mean()), "det_action_std": float(det.std()),
            "det_action_sat_frac": float(np.mean(np.abs(det) > threshold)),
            "sampled_action_mean": float(a.mean()), "sampled_action_std": float(a.std()),
            "sampled_action_sat_frac": float(np.mean(np.abs(a) > threshold)),
            "sampled_action_gt0999_count": int(np.sum(np.abs(a) > 0.999)),
            "sampled_action_at_bound_count": int(np.sum(np.abs(a) >= 1.0))}


class SquashedPPODiagnosticsCallback(PPODiagnosticsCallback):
    """``PPODiagnosticsCallback`` for ``SquashedGaussianPPOPolicy`` (profile ``ppo_v3``).

    The rollout buffer stores latent ``z``; the base keys are computed on the executed actions: ``saturation_frac`` /
    ``sat_high_frac`` on ``tanh(z)``, ``mean_action_*`` on ``tanh(mu)``, ``pre_tanh_abs_mean`` = mean |mu|. Extra keys:

    - rollout (policy that collected it): ``latent_mu_*`` (mean, std across states, min, max, fraction |mu| > 3),
      ``det_action_*`` (``tanh(mu)``: mean, std, fraction |a| > 0.99), ``sampled_action_*`` (executed ``tanh(z)``:
      mean, std, fraction |a| > 0.99, count |a| > 0.999, count of float32 actions exactly +-1), ``latent_sigma``
      (``exp(log_std)``), ``nonfinite_old_log_prob`` (count in the buffer)
    - update on that rollout: ``entropy_estimate`` = -``train/entropy_loss`` (mean one-sample estimate of the
      squashed-action entropy, see ``TanhLatentGaussianDistribution``); ``actor_grad_norm`` (mean) /
      ``actor_grad_norm_max`` over the optimizer steps: L2 norm of the actor's gradients (actor encoder,
      policy MLP, action_net, log_std) as passed to the optimizer, i.e. after SB3's global ``max_grad_norm`` clip;
      ``nonfinite_grad_steps`` (optimizer steps with a non-finite actor or critic gradient), ``nonfinite_log_prob``
      (count over every minibatch of the update), ``post_update_ratio_max_dev`` (max |ratio - 1| of the updated
      policy on the whole rollout) and ``nonfinite_ratio`` (count of non-finite ratios there)

    No inverse-tanh clamping counter: the latent is stored, so no ``atanh`` is ever taken.
    """

    fields = SQUASHED_DIAG_FIELDS

    def __init__(self, diag_csv):
        super().__init__(diag_csv)
        self._grad_norms = []
        self._nonfinite_grad_steps = 0
        self._pre_hook = None
        self._saved_rollout = None

    def _on_training_start(self):
        super()._on_training_start()
        if not isinstance(self.model.policy, SquashedGaussianPPOPolicy):
            raise TypeError("SquashedPPODiagnosticsCallback needs a SquashedGaussianPPOPolicy")
        self._pre_hook = self.model.policy.optimizer.register_step_pre_hook(self._inspect_gradients)
        self.model.policy.nonfinite_log_probs = 0

    def _actor_parameters(self):
        policy = self.model.policy
        yield from policy.pi_features_extractor.parameters()
        yield from policy.mlp_extractor.policy_net.parameters()
        yield from policy.action_net.parameters()
        yield from self._std_parameters()

    def _std_parameters(self):
        yield self.model.policy.log_std

    def _latent_sigma(self, obs):
        return float(torch.exp(self.model.policy.log_std.detach()).mean())

    def _inspect_gradients(self, *_):
        grads = [p.grad.detach() for p in self._actor_parameters() if p.grad is not None]
        self._grad_norms.append(float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g)
                                                                             for g in grads]))) if grads else 0.0)
        if any(not torch.isfinite(p.grad).all() for p in self.model.policy.parameters() if p.grad is not None):
            self._nonfinite_grad_steps += 1

    def _rollout_stats(self, buffer, obs):
        policy = self.model.policy
        latent_mu = policy_latent_means(policy, obs).cpu().numpy()
        executed = policy.unscale_action(buffer.actions)
        stats = {**rollout_action_stats(executed), **policy_mean_stats(policy, obs),
                 **squashed_action_stats(latent_mu, buffer.actions),
                 "latent_sigma": self._latent_sigma(obs),
                 "nonfinite_old_log_prob": int(np.sum(~np.isfinite(buffer.log_probs)))}
        # kept until the update on this rollout is done, to measure the ratio of the updated policy
        self._saved_rollout = (obs.copy(), buffer.actions.reshape(-1, buffer.action_dim).copy(),
                               buffer.log_probs.reshape(-1).copy())
        return stats

    @torch.no_grad()
    def _post_update_ratio(self, chunk=4096):
        obs, actions, old_log_prob = self._saved_rollout
        policy, device = self.model.policy, self.model.policy.device
        new = []
        for i in range(0, len(obs), chunk):  # not evaluate_actions: its entropy estimate would draw random numbers
            dist = policy.get_distribution(torch.as_tensor(obs[i:i + chunk], device=device))
            new.append(dist.log_prob(torch.as_tensor(actions[i:i + chunk], device=device)).cpu().numpy())
        ratio = np.exp(np.concatenate(new).astype(np.float64) - old_log_prob.astype(np.float64))
        finite = np.isfinite(ratio)
        return {"post_update_ratio_max_dev": float(np.max(np.abs(ratio[finite] - 1.0))) if finite.any() else float("nan"),
                "nonfinite_ratio": int(np.sum(~finite))}

    def _update_stats(self, row):
        policy = self.model.policy
        stats = {"entropy_estimate": -row["entropy_loss"],
                 "actor_grad_norm": float(np.mean(self._grad_norms)) if self._grad_norms else float("nan"),
                 "actor_grad_norm_max": float(np.max(self._grad_norms)) if self._grad_norms else float("nan"),
                 "nonfinite_grad_steps": self._nonfinite_grad_steps,
                 "nonfinite_log_prob": policy.nonfinite_log_probs}
        if self._saved_rollout is not None:
            stats.update(self._post_update_ratio())
        else:
            stats.update(post_update_ratio_max_dev=float("nan"), nonfinite_ratio=0)
        self._grad_norms, self._nonfinite_grad_steps, policy.nonfinite_log_probs = [], 0, 0
        self._saved_rollout = None
        return stats

    def _on_training_end(self):
        super()._on_training_end()
        if self._pre_hook is not None:
            self._pre_hook.remove()
            self._pre_hook = None


STATE_STD_ROLLOUT_KEYS = (*DISTRIBUTION_STAT_KEYS, "probe_std_min", "probe_std_max", "probe_std_ratio")
STATE_STD_DIAG_FIELDS = (*SQUASHED_DIAG_FIELDS, *STATE_STD_ROLLOUT_KEYS)


class StateDependentPPODiagnosticsCallback(SquashedPPODiagnosticsCallback):
    """``SquashedPPODiagnosticsCallback`` for ``StateDependentStdSquashedGaussianPPOPolicy`` (profile ``ppo_v4``).

    Same columns as PPO v3 (``latent_sigma`` and ``policy_std`` = mean ``std(s)`` over the rollout states; SB3 logs
    no ``train/std`` for this policy, so that column is nan), plus, for the policy that collected each rollout:

    - ``DISTRIBUTION_STAT_KEYS`` over the rollout states (``policy_diagnostics.distribution_stats``): mean / median /
      p10 / p90 of ``mu(s)``, ``log_std(s)``, ``std(s)`` and of the executed actions ``tanh(z)``, min / max of
      ``log_std``, ``action_sat095_frac`` (|a| > 0.95), ``log_std_clamped_frac`` (raw head output outside the
      bounds) and non-finite counts
    - ``probe_std_min`` / ``probe_std_max`` / ``probe_std_ratio`` (max / min): ``std(s)`` on the fixed probe states
      (``policy_diagnostics.probe_observations``), if given; every probe's std goes to ``probe_csv`` (one row per
      rollout, one column per probe label)

    Overhead: one extra actor forward pass on the rollout observations and one on the probes per rollout.
    """

    fields = STATE_STD_DIAG_FIELDS

    def __init__(self, diag_csv, probe_obs=None, probe_labels=None, probe_csv=None):
        super().__init__(diag_csv)
        self.probe_obs = None if probe_obs is None else np.asarray(probe_obs, dtype=np.float32)
        self.probe_labels = list(probe_labels) if probe_labels is not None else (
            None if probe_obs is None else [f"probe{i}" for i in range(len(probe_obs))])
        self.probe_csv = probe_csv

    def _on_training_start(self):
        super()._on_training_start()
        if not isinstance(self.model.policy, StateDependentStdSquashedGaussianPPOPolicy):
            raise TypeError("StateDependentPPODiagnosticsCallback needs a StateDependentStdSquashedGaussianPPOPolicy")
        if self.probe_csv is not None and self.probe_obs is not None:
            with open(self.probe_csv, "w", newline="") as f:
                csv.writer(f).writerow(["rollout", "timesteps", *self.probe_labels])

    def _std_parameters(self):
        yield from self.model.policy.log_std_net.parameters()

    def _latent_sigma(self, obs):
        return float(squashed_policy_params(self.model.policy, obs)[3].mean())

    def _rollout_stats(self, buffer, obs):
        stats = super()._rollout_stats(buffer, obs)
        policy = self.model.policy
        mu, raw, log_std, _ = squashed_policy_params(policy, obs)
        stats.update(distribution_stats(mu, raw, log_std, policy.unscale_action(buffer.actions),
                                        policy_log_std_bounds(policy)))
        stats.update(self._probe_stats())
        return stats

    def _probe_stats(self):
        if self.probe_obs is None:
            return {"probe_std_min": float("nan"), "probe_std_max": float("nan"), "probe_std_ratio": float("nan")}
        std = squashed_policy_params(self.model.policy, self.probe_obs)[3].reshape(len(self.probe_obs), -1).mean(1)
        if self.probe_csv is not None:
            with open(self.probe_csv, "a", newline="") as f:
                csv.writer(f).writerow([self.rollouts + 1, self.num_timesteps, *(f"{v:.6g}" for v in std)])
        return {"probe_std_min": float(std.min()), "probe_std_max": float(std.max()),
                "probe_std_ratio": float(std.max() / std.min())}
