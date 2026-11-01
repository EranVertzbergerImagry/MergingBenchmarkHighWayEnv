"""Thin test API over the ``src`` package (the same API the pre-migration code was tested through).

Evaluation results are converted to the shape the golden files store, which is the format of the
pre-migration evaluation CSV (percentages rounded with ``f"{x:.0f}"``).
"""
import copy
from pathlib import Path

import src
from src.common.outcomes import destination_of, episode_outcome
from src.common.rollout import run_episode as _run_episode
from src.common.run_dir import make_run_dir
from src.evaluate.evaluate import run_evaluation
from src.evaluate.report import summarize, write_report
from src.models import models
from src.simulation.ego_centric_wrapper import EgoCentricWrapper
from src.simulation.env_factory import make_env as _make_env
from src.train.train import train as _train
from src.train.training_tracker import TrainingTracker
from src.visualize.demo import record_demo
from src.visualize.plotting import generate_training_plot
from src.visualize.viewer import view

NAME = "new"
assert Path(src.__file__).resolve().parents[1] == Path(__file__).resolve().parents[2], "imported the wrong 'src'"


# --- simulation -----------------------------------------------------------------------------------------------
def make_env(env_cfg, render_mode=None):
    return _make_env(env_cfg, render_mode)


def make_env_render_path(env_cfg, render_mode="rgb_array"):
    return _make_env(env_cfg, render_mode)


def wrap_ego_centric(env):
    return EgoCentricWrapper(env)


def outcome(info):
    return episode_outcome(info)


def destination(env):
    return destination_of(env)


def run_episode(env, policy, seed, trace=False):
    return _run_episode(env, policy, seed=seed, trace=trace)


# --- models ---------------------------------------------------------------------------------------------------
build_agent = models.build_agent
load_checkpoint = models.load_checkpoint
save_checkpoint = models.save_checkpoint
q_values = models.q_values
attention = models.attention


def act(agent, obs):
    return agent.act(obs)


# --- evaluate -------------------------------------------------------------------------------------------------
LEGACY_ROW_KEYS = ("episode", "steps", "reward", "crashed", "arrived", "destination")


def _legacy_view(rows, summary):
    pct = lambda x: int(f"{x:.0f}")  # noqa: E731  (legacy CSV wrote f"{x:.0f}%")
    legacy_summary = {
        "episodes": summary["episodes"], "avg_reward": float(f"{summary['avg_reward']:.2f}"),
        "crashed_pct": pct(summary["crashed_pct"]), "arrived_pct": pct(summary["arrived_pct"]),
        "per_destination": {d: {"episodes": s["episodes"], "arrived_pct": pct(s["arrived_pct"]),
                                "crashed_pct": pct(s["crashed_pct"]), "stall_pct": pct(s["stall_pct"])}
                            for d, s in summary["per_destination"].items()},
    }
    return [{k: r[k] for k in LEGACY_ROW_KEYS} for r in rows], legacy_summary


def _evaluate(env_cfg, agent, episodes, seed_base, out_dir):
    rows = run_evaluation(env_cfg, agent, episodes, seed_base)
    summary = summarize(rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_report(out_dir, rows, summary)
    return _legacy_view(rows, summary)


def evaluate(env_cfg, agent, episodes, seed_base, out_dir):
    return _evaluate(env_cfg, agent, episodes, seed_base, out_dir)


def evaluate_random(env_cfg, episodes, seed_base, out_dir):
    return _evaluate(env_cfg, None, episodes, seed_base, out_dir)


# --- train ----------------------------------------------------------------------------------------------------
def train(config, out_dir, episodes, seed, init_from=None):
    config = copy.deepcopy(config)
    config["train"] = {"episodes": episodes, "seed": seed, "plot_interval": 50}
    run_dir = make_run_dir("training", config.get("description", "run"), root=out_dir)
    return _train(config, run_dir, init_from=init_from)


# --- visualize ------------------------------------------------------------------------------------------------
def demo(env_cfg, agent, episodes, out_dir):
    return record_demo(env_cfg, agent, episodes, Path(out_dir) / "videos")


def visualize(env_cfg, agent, episodes):
    view(env_cfg, agent, episodes)


def plot_training(episodes_csv, plot_path, auto_refresh=False):
    generate_training_plot(episodes_csv, plot_path, description="test", auto_refresh=auto_refresh)


def make_tracker(episodes_csv, plot_path=None, plot_interval=50):
    return TrainingTracker(episodes_csv, plot_path=plot_path, plot_interval=plot_interval)
