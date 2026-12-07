"""Stable-Baselines3 callbacks for continuous-action training runs.

- ``EpisodeLogCallback``: one ``episodes.csv`` row per finished training episode (same first columns as the DQN's
  ``TrainingTracker``, so ``visualize.plotting`` works unchanged) + rolling rates in TensorBoard
- ``PeriodicEvalCallback``: every ``interval`` env steps, a deterministic evaluation on fixed seeds
  (``seed_base + i``) with the same code as ``src.evaluate`` -> ``eval_curve.csv``; keeps ``checkpoint-best.zip``
  (highest average return)
- ``CheckpointEveryCallback``: ``checkpoint-<steps>.zip`` every ``interval`` env steps
- ``PPODiagnosticsCallback`` (PPO only): action-saturation / policy-mean statistics of every rollout and the PPO
  update statistics -> ``ppo_diagnostics.csv`` + TensorBoard ``diag/*``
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
from src.models.ppo_policies import BoundedMeanPolicy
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
        with open(self.eval_csv, "w", newline="") as f:
            csv.writer(f).writerow(EVAL_FIELDS)

    def _on_step(self):
        if self.interval and self.num_timesteps >= self._next:
            self._next += self.interval
            self.evaluate()
        return True

    def evaluate(self):
        agent = ContinuousAgent(self.model).eval()
        # eval() only puts the policy in eval mode; SB3 switches back to training mode itself in train()
        summary = summarize(run_evaluation(self.env_cfg, agent, self.episodes, self.seed_base))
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

    def _on_step(self):
        if self.interval and self.num_timesteps >= self._next:
            self._next += self.interval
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
    """
    obs = torch.as_tensor(np.asarray(observations), dtype=torch.float32, device=policy.device)
    pre = []
    for i in range(0, len(obs), chunk):
        # the actor's encoder only (ActorCriticPolicy.extract_features would also run the critic's)
        features = BasePolicy.extract_features(policy, obs[i:i + chunk], policy.pi_features_extractor)
        latent_pi = policy.mlp_extractor.forward_actor(features)
        pre.append(policy.action_net(latent_pi))
    pre = torch.cat(pre)
    means = torch.tanh(pre) if isinstance(policy, BoundedMeanPolicy) else pre
    means = means.cpu().numpy().reshape(-1)
    return {"mean_action_mean": float(means.mean()), "mean_action_std": float(means.std()),
            "pre_tanh_abs_mean": float(pre.abs().mean()), "policy_std": float(torch.exp(policy.log_std).mean())}


class PPODiagnosticsCallback(BaseCallback):
    """After every PPO rollout: saturation of the rollout actions and statistics of the policy mean on the rollout
    observations; after every update: the epochs it ran and SB3's ``train/*`` statistics.

    One ``ppo_diagnostics.csv`` row per rollout k holds the rollout statistics of rollout k (the policy that collected
    it) and the statistics of the update made on it. ``epochs_completed`` = optimizer steps / minibatches per epoch,
    so a value below ``n_epochs`` (possibly fractional) means ``target_kl`` stopped the update early.

    TensorBoard: ``diag/<rollout key>`` at the step of its rollout; ``diag/epochs_completed`` of update k at the step of
    rollout k + 1, next to SB3's own ``train/*`` values of that update (SB3 dumps them one rollout later).
    """

    def __init__(self, diag_csv):
        super().__init__()
        self.diag_csv = diag_csv
        self.rollouts = 0
        self._pending = None  # row of the last rollout, waiting for the statistics of its update
        self._opt_steps = 0
        self._hook = None

    def _on_training_start(self):
        with open(self.diag_csv, "w", newline="") as f:
            csv.writer(f).writerow(DIAG_FIELDS)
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
        with open(self.diag_csv, "a", newline="") as f:
            csv.writer(f).writerow([f"{row[k]:.6g}" if isinstance(row[k], float) else row[k] for k in DIAG_FIELDS])
        self._pending = None

    def _on_rollout_end(self):
        self._finish_pending()  # the update on the previous rollout has run by now
        buffer = self.model.rollout_buffer
        obs = buffer.observations.reshape(-1, *buffer.obs_shape)
        stats = {**rollout_action_stats(buffer.actions), **policy_mean_stats(self.model.policy, obs)}
        for key, value in stats.items():
            self.logger.record(f"diag/{key}", value)
        self.rollouts += 1
        self._pending = {"rollout": self.rollouts, "timesteps": self.num_timesteps, **stats}

    def _on_training_end(self):
        self._finish_pending()  # the last update; SB3 never dumps its train/* values, so dump them here
        self.logger.dump(self.num_timesteps)
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
