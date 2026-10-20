"""Adapter over the legacy experiment-7 code.

Legacy functions are called unchanged. Where the legacy code cannot be seeded (its episode loop, its training
entry point), the adapter injects seeding from the outside and nothing else.
"""
import contextlib
import csv
import functools
import os
import random
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

LEGACY_DIR = Path(__file__).resolve().parents[2] / "experiments" / "7_Social_attention_generalization"
sys.path.insert(0, str(LEGACY_DIR))

import train as legacy  # noqa: E402  (legacy experiments/7_.../train.py)
from src.ego_centric_wrapper import EgoCentricWrapper  # noqa: E402,F401
from src.plotting import generate_training_plot  # noqa: E402,F401
from src.random_spawn_intersection import RandomSpawnIntersectionEnv  # noqa: E402,F401
from src.training_tracker import TrainingTracker  # noqa: E402,F401
from rl_agents.agents.common.factory import load_agent  # noqa: E402
from rl_agents.trainer.evaluation import Evaluation  # noqa: E402

NAME = "legacy"
_legacy_make_env = legacy.make_env  # unpatched original
assert Path(sys.modules["src"].__file__).parent.parent == LEGACY_DIR, "imported the wrong 'src' package"


@contextlib.contextmanager
def patched(module, **attrs):
    saved = {k: getattr(module, k) for k in attrs}
    for k, v in attrs.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(module, k, v)


class SeededResets(gym.Wrapper):
    """Turns unseeded resets into resets seeded with base, base+1, ..."""

    def __init__(self, env, seed_base):
        super().__init__(env)
        self._next = seed_base

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed, self._next = self._next, self._next + 1
        return self.env.reset(seed=seed, options=options)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_env(env, seed):
    env.reset(seed=seed)
    env.action_space.seed(seed)


# --- simulation -----------------------------------------------------------------------------------------------
def make_env(env_cfg, render_mode=None):
    if render_mode is None:
        return legacy.make_env(env_cfg)
    return legacy.make_env_for_rendering(env_cfg, render_mode)


def make_env_render_path(env_cfg, render_mode="rgb_array"):
    return legacy.make_env_for_rendering(env_cfg, render_mode)


def wrap_ego_centric(env):
    return EgoCentricWrapper(env)


def outcome(info):
    arrived = info.get("rewards", {}).get("arrived_reward", 0) > 0
    if not arrived:
        arrived = info.get("is_success", False)
    if arrived:
        return "arrived"
    return "crashed" if info.get("crashed", False) else "stall"


def destination(env):
    try:
        route = env.unwrapped.vehicle.route
        return route[-1][1] if route else "?"
    except (AttributeError, IndexError):
        return "?"


def run_episode(env, policy, seed, trace=False):
    """Same loop as legacy ``run_episodes`` plus an explicit reset seed."""
    obs, info = env.reset(seed=seed)
    dest = destination(env)
    rec = {"obs": [obs], "actions": [], "rewards": [], "terminated": [], "truncated": []}
    done, total, steps = False, 0.0, 0
    while not done:
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total += reward
        steps += 1
        for k, v in zip(("obs", "actions", "rewards", "terminated", "truncated"),
                        (obs, action, reward, terminated, truncated)):
            rec[k].append(v)
    result = {"destination": dest, "outcome": outcome(info), "steps": steps, "reward": total}
    if trace:
        result.update({k: np.asarray(v) for k, v in rec.items()})
    return result


# --- models ---------------------------------------------------------------------------------------------------
def build_agent(agent_cfg, env):
    return load_agent(legacy.load_agent_config(agent_cfg), env)


def load_checkpoint(agent, path):
    agent.load(str(path))


def q_values(agent, obs):
    return agent.get_state_action_values(obs)


def act(agent, obs):
    return agent.act(obs)


def attention(agent, obs):
    x = torch.tensor(obs[None], dtype=torch.float).to(agent.device)
    return agent.value_net.get_attention_matrix(x).squeeze(0).detach().cpu().numpy()


# --- evaluate -------------------------------------------------------------------------------------------------
def _parse_legacy_eval_csv(path):
    with open(path, newline="") as f:
        lines = list(csv.reader(f))
    header, i, rows = lines[0], 1, []
    while lines[i]:
        r = dict(zip(header, lines[i]))
        rows.append({"episode": int(r["episode"]), "steps": int(r["steps"]), "reward": float(r["reward"]),
                     "crashed": r["crashed"] == "True", "arrived": r["arrived"] == "True",
                     "destination": r["destination"]})
        i += 1
    summary_row = lines[i + 1]
    pct = lambda s: int(s.rstrip("%"))  # noqa: E731
    summary = {"episodes": int(summary_row[1]), "avg_reward": float(summary_row[2]),
               "crashed_pct": pct(summary_row[3]), "arrived_pct": pct(summary_row[4]), "per_destination": {}}
    for line in lines[i + 4:]:
        if line:
            summary["per_destination"][line[0]] = {"episodes": int(line[1]), "arrived_pct": pct(line[2]),
                                                   "crashed_pct": pct(line[3]), "stall_pct": pct(line[4])}
    return rows, summary


def evaluate(env_cfg, agent, episodes, seed_base, out_dir):
    """Runs legacy ``evaluate_agent`` with seeded resets. Returns (rows, summary)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeded_make_env = lambda cfg: SeededResets(_legacy_make_env(cfg), seed_base)  # noqa: E731
    with patched(legacy, make_env=seeded_make_env):
        legacy.evaluate_agent(agent, env_cfg, str(out_dir), episodes, eval_csv=str(out_dir / "evaluation.csv"))
    return _parse_legacy_eval_csv(out_dir / "evaluation.csv")


class _RandomAgent:
    def __init__(self, action_space):
        self.action_space = action_space

    def eval(self):
        pass

    def act(self, obs):
        return self.action_space.sample()


def evaluate_random(env_cfg, episodes, seed_base, out_dir):
    """Legacy has no random policy; reuse legacy ``evaluate_agent`` with a uniform-random agent."""
    env = SeededResets(legacy.make_env(env_cfg), seed_base)
    env.action_space.seed(seed_base)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with patched(legacy, make_env=lambda cfg: env):
        legacy.evaluate_agent(_RandomAgent(env.action_space), env_cfg, str(out_dir), episodes,
                              eval_csv=str(out_dir / "evaluation.csv"))
    return _parse_legacy_eval_csv(out_dir / "evaluation.csv")


# --- train ----------------------------------------------------------------------------------------------------
def train(config, out_dir, episodes, seed, init_from=None):
    """Runs legacy ``make_run_dir`` + ``train`` with all randomness seeded. Returns the run directory."""
    if init_from is not None:
        raise NotImplementedError("legacy training cannot warm-start (--recover-from is ignored)")
    config = dict(config, train_episodes=episodes)
    seed_everything(seed)

    def seeded_make_env(cfg):
        env = _legacy_make_env(cfg)
        seed_env(env, seed)
        return env

    with patched(legacy, SCRIPT_DIR=str(out_dir), make_env=seeded_make_env,
                 Evaluation=functools.partial(Evaluation, sim_seed=seed)):
        run_dir = legacy.make_run_dir(config)
        legacy.train(config, run_dir)
    return Path(run_dir)


# --- visualize ------------------------------------------------------------------------------------------------
def demo(env_cfg, agent, episodes, out_dir):
    with patched(legacy, SCRIPT_DIR=str(out_dir)):
        legacy.demo(agent, env_cfg, episodes)
    return sorted((Path(out_dir) / "data" / "videos").glob("*.mp4"))


def visualize(env_cfg, agent, episodes):
    legacy.visualize_agent(agent, env_cfg, episodes)


def plot_training(episodes_csv, plot_path, auto_refresh=False):
    generate_training_plot(str(episodes_csv), str(plot_path), description="test", auto_refresh=auto_refresh)


def make_tracker(episodes_csv, plot_path=None, plot_interval=50):
    return TrainingTracker(str(episodes_csv), plot_path=None if plot_path is None else str(plot_path),
                           plot_interval=plot_interval)


def save_checkpoint(agent, path):
    agent.save(str(path))
