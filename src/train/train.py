"""Train the ego-attention DQN.

    python -m src.train.train                                    # defaults: 10000 episodes, seed 0
    python -m src.train.train --episodes 500 --seed 3
    python -m src.train.train --init-from runs/training/<run>/checkpoint-final.tar --set agent.optimizer.lr=5e-5
    python -m src.train.train --config my_overrides.json --set env.duration=20

Each run writes to runs/training/<timestamp>_<description>/: config.json, episodes.csv, training_progress.html,
checkpoints, TensorBoard events; then (unless disabled) an evaluation/ folder and demo videos/.
"""
import argparse
import random

import numpy as np
import torch
from rl_agents.trainer.evaluation import Evaluation

from src.common.config import load_config, save_config
from src.common.run_dir import make_run_dir
from src.models.models import build_agent, load_checkpoint
from src.simulation.env_factory import make_env, seed_env
from src.train.training_tracker import TrainingTracker
from src.visualize.plotting import generate_training_plot


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(config, run_dir, init_from=None, display=False):
    """Train with ``config["train"]`` (episodes, seed, plot_interval) and return ``run_dir``.

    rl-agents' ``Evaluation`` does not pass its seed to ``env.reset()``, so the env is seeded once up front:
    together with ``random``/``numpy``/``torch`` seeding this makes a run reproducible on the same device.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, run_dir / "config.json")
    params = config["train"]
    seed = params["seed"]
    seed_everything(seed)

    env = make_env(config["env"])
    seed_env(env, seed)
    agent = build_agent(config["agent"], env)
    if init_from is not None:
        load_checkpoint(agent, init_from)
        print(f"Warm start from {init_from}")

    episodes_csv = run_dir / "episodes.csv"
    plot_path = run_dir / "training_progress.html"
    tracker = TrainingTracker(episodes_csv, plot_path=plot_path, description=config["description"],
                              plot_interval=params.get("plot_interval", 50))
    print(f"=== Training {params['episodes']} episodes, seed {seed} -> {run_dir}")
    if config.get("notes"):
        print(f"    notes: {config['notes']}")
    evaluation = Evaluation(env, agent, directory=run_dir.parent, run_directory=run_dir.name,
                            num_episodes=params["episodes"], training=True, sim_seed=seed,
                            display_env=display, display_agent=display, display_rewards=False,
                            step_callback_fn=tracker.step_callback)
    evaluation.train()  # also saves checkpoint-final.tar and closes the env
    if episodes_csv.exists():
        generate_training_plot(episodes_csv, plot_path, description=config["description"])
    return run_dir


def build_parser():
    parser = argparse.ArgumentParser(description="Train the experiment-7 ego-attention DQN")
    parser.add_argument("--config", help="JSON file with overrides of the resolved config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY.PATH=VALUE",
                        help="override one config value, e.g. --set agent.gamma=0.99 (repeatable)")
    parser.add_argument("--episodes", type=int, help="number of training episodes")
    parser.add_argument("--seed", type=int, help="random seed")
    parser.add_argument("--init-from", help="warm-start from this checkpoint (.tar)")
    parser.add_argument("--display", action="store_true", help="show the simulation while training (slow)")
    parser.add_argument("--no-evaluate", action="store_true", help="skip the evaluation after training")
    parser.add_argument("--no-demo", action="store_true", help="skip the demo videos after training")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = load_config(args.config, args.set)
    if args.episodes is not None:
        config["train"]["episodes"] = args.episodes
    if args.seed is not None:
        config["train"]["seed"] = args.seed
    run_dir = train(config, make_run_dir("training", config["description"]), args.init_from, args.display)

    checkpoint = run_dir / "checkpoint-final.tar"
    if config["train"]["evaluate_on_end"] and not args.no_evaluate:
        from src.evaluate.evaluate import evaluate_checkpoint
        evaluate_checkpoint(config, checkpoint, run_dir / "evaluation")
    if config["train"]["demo_on_end"] and not args.no_demo:
        from src.visualize.demo import demo_checkpoint
        demo_checkpoint(config, checkpoint, run_dir / "videos")


if __name__ == "__main__":
    main()
