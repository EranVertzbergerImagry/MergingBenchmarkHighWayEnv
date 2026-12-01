"""Stable-Baselines3 callbacks for continuous-action training runs.

- ``EpisodeLogCallback``: one ``episodes.csv`` row per finished training episode (same first columns as the DQN's
  ``TrainingTracker``, so ``visualize.plotting`` works unchanged) + rolling rates in TensorBoard
- ``PeriodicEvalCallback``: every ``interval`` env steps, a deterministic evaluation on fixed seeds
  (``seed_base + i``) with the same code as ``src.evaluate`` -> ``eval_curve.csv``; keeps ``checkpoint-best.zip``
  (highest average return)
- ``CheckpointEveryCallback``: ``checkpoint-<steps>.zip`` every ``interval`` env steps
"""
import csv
import time
from collections import deque

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from src.evaluate.evaluate import run_evaluation
from src.evaluate.report import summarize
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
