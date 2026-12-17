"""Evaluate a checkpoint (greedy / deterministic) or the uniform-random policy on seeded episodes.

    python -m src.evaluate.evaluate --reference                       # reference DQN checkpoint, 1000 episodes
    python -m src.evaluate.evaluate --checkpoint runs/training/<run>/checkpoint-final.tar --episodes 200
    python -m src.evaluate.evaluate --checkpoint runs/training/<sac run>/checkpoint-final.zip   # algo from config.json
    python -m src.evaluate.evaluate --policy random                   # random discrete policy
    python -m src.evaluate.evaluate --policy random --algo sac        # random continuous policy
    python -m src.evaluate.evaluate --random-spawn --policy-frequency 5

Episode i uses env seed ``seed_base + i``, so the same command always gives the same result.
Output: runs/evaluations/<timestamp>_<name>/ with episodes.csv, summary.json, config.json.
"""
import argparse
from pathlib import Path

import numpy as np

from src.common.config import available_algos, load_config, save_config
from src.common.rollout import run_episode
from src.common.run_dir import make_run_dir
from src.evaluate.report import format_report, summarize, write_report
from src.models.models import REFERENCE_CHECKPOINT, infer_algo, load_policy
from src.simulation.env_factory import make_env

STATUS = {"arrived": "ARRIVED", "crashed": "CRASHED", "stall": "TIMEOUT"}


def _driving_stats(speeds, targets, dt):
    """Per-episode physical metrics from the ego speed (and commanded target speed) at each decision step."""
    v = np.asarray(speeds, dtype=float)
    acc = np.diff(v) / dt if v.size > 1 else np.zeros(1)
    t = np.asarray(targets, dtype=float)
    return {"mean_speed": float(v.mean()), "mean_abs_acc": float(np.abs(acc).mean()),
            "max_decel": float(-acc.min()), "max_acc": float(acc.max()),
            "mean_abs_du_target": float(np.abs(np.diff(t)).mean()) if t.size > 1 else float("nan")}


def run_evaluation(env_cfg, agent, episodes, seed_base=0, verbose=False, detail=False):
    """Roll out ``episodes`` seeded episodes; ``agent=None`` means the uniform-random policy.

    ``detail=True`` adds ``duration_s`` and driving statistics (speed, acceleration, target-speed changes) to each row.
    """
    env = make_env(env_cfg)
    if agent is None:
        # Keep this space object: highway-env replaces env.action_space (unseeded) on every reset
        space = env.action_space
        space.seed(seed_base)
        policy = lambda obs: space.sample()  # noqa: E731
    else:
        agent.eval()
        policy = agent.act
    rows = []
    for i in range(episodes):
        speeds, targets = [], []

        def record(step, obs, action, reward, info):
            speeds.append(float(env.unwrapped.vehicle.speed))
            target = getattr(env.unwrapped.action_type, "last_target_speed", None)
            if target is not None:
                targets.append(float(target))

        result = run_episode(env, policy, seed=seed_base + i, on_step=record if detail else None)
        if detail:
            dt = 1.0 / env.unwrapped.config["policy_frequency"]
            result.update(duration_s=result["steps"] * dt, **_driving_stats(speeds, targets, dt))
        rows.append({"episode": i + 1, **result})
        if verbose:
            print(f"  Episode {i + 1}: {STATUS[result['outcome']]} | {result['entry']}->{result['destination']} "
                  f"| Steps: {result['steps']} | Reward: {result['reward']:.2f}")
    env.close()
    return rows


def evaluate(config, checkpoint, out_dir, verbose=False):
    """Evaluate ``checkpoint`` (``None`` = random policy) with ``config["evaluate"]``; write and return the summary."""
    params = config["evaluate"]
    agent = None
    if checkpoint is not None:
        env = make_env(config["env"])
        agent = load_policy(config["agent"], checkpoint, env)
        env.close()
    print(f"=== Evaluating {checkpoint or 'random policy'} on {params['episodes']} episodes "
          f"(seeds {params['seed_base']}..{params['seed_base'] + params['episodes'] - 1})")
    rows = run_evaluation(config["env"], agent, params["episodes"], params["seed_base"], verbose=verbose)
    summary = summarize(rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_report(out_dir, rows, summary)
    save_config(config, out_dir / "config.json")
    print(format_report(summary))
    print(f"  Saved to {out_dir}")
    return summary


def evaluate_checkpoint(config, checkpoint, out_dir):
    return evaluate(config, checkpoint, out_dir)


def build_parser():
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint or the random policy")
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument("--checkpoint", help=f"checkpoint .tar (reference: {REFERENCE_CHECKPOINT})")
    who.add_argument("--policy", choices=["random"], help="evaluate the uniform-random policy instead")
    who.add_argument("--reference", action="store_true", help="evaluate the reference checkpoint")
    parser.add_argument("--algo", choices=available_algos(),
                        help="algorithm profile (default: dqn, or read from the .zip checkpoint's run config.json)")
    parser.add_argument("--config", help="JSON file with overrides of the resolved config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY.PATH=VALUE",
                        help="override one config value (repeatable)")
    parser.add_argument("--episodes", type=int, help="number of episodes")
    parser.add_argument("--seed-base", type=int, help="seed of the first episode")
    parser.add_argument("--random-spawn", action="store_true", help="random entry arm instead of south")
    parser.add_argument("--policy-frequency", type=int, help="decisions per second (trained at 1)")
    parser.add_argument("--out", help="output directory (default: runs/evaluations/<timestamp>_<name>)")
    parser.add_argument("--verbose", action="store_true", help="print every episode")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    checkpoint = REFERENCE_CHECKPOINT if args.reference else args.checkpoint
    algo = args.algo or (infer_algo(checkpoint) if checkpoint else None)
    config = load_config(args.config, args.set, algo=algo)
    if args.episodes is not None:
        config["evaluate"]["episodes"] = args.episodes
    if args.seed_base is not None:
        config["evaluate"]["seed_base"] = args.seed_base
    if args.random_spawn:
        config["env"]["spawn_entry"] = None
    if args.policy_frequency is not None:
        config["env"]["policy_frequency"] = args.policy_frequency
    if checkpoint is None:
        name = f"random_policy_{algo}" if algo else "random_policy"
    elif (Path(checkpoint).parent / "config.json").exists():  # a training run: <run name>_<checkpoint name>
        name = f"{Path(checkpoint).parent.name}_{Path(checkpoint).stem}"
    else:
        name = Path(checkpoint).stem
    out_dir = args.out or make_run_dir("evaluations", name)
    evaluate(config, checkpoint, out_dir, verbose=args.verbose)


if __name__ == "__main__":
    main()
