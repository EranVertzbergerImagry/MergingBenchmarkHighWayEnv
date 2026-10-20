"""Evaluate a checkpoint (greedy) or the uniform-random policy on seeded episodes.

    python -m src.evaluate.evaluate                                   # reference checkpoint, 1000 episodes
    python -m src.evaluate.evaluate --checkpoint runs/training/<run>/checkpoint-final.tar --episodes 200
    python -m src.evaluate.evaluate --policy random
    python -m src.evaluate.evaluate --random-spawn --policy-frequency 5

Episode i uses env seed ``seed_base + i``, so the same command always gives the same result.
Output: runs/evaluations/<timestamp>_<name>/ with episodes.csv, summary.json, config.json.
"""
import argparse
from pathlib import Path

from src.common.config import load_config, save_config
from src.common.rollout import run_episode
from src.common.run_dir import make_run_dir
from src.evaluate.report import format_report, summarize, write_report
from src.models.models import REFERENCE_CHECKPOINT, build_agent, load_checkpoint
from src.simulation.env_factory import make_env

STATUS = {"arrived": "ARRIVED", "crashed": "CRASHED", "stall": "TIMEOUT"}


def run_evaluation(env_cfg, agent, episodes, seed_base=0, verbose=False):
    """Roll out ``episodes`` seeded episodes; ``agent=None`` means the uniform-random policy."""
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
        result = run_episode(env, policy, seed=seed_base + i)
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
        agent = build_agent(config["agent"], env)
        load_checkpoint(agent, checkpoint)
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
    config = load_config(args.config, args.set)
    if args.episodes is not None:
        config["evaluate"]["episodes"] = args.episodes
    if args.seed_base is not None:
        config["evaluate"]["seed_base"] = args.seed_base
    if args.random_spawn:
        config["env"]["spawn_entry"] = None
    if args.policy_frequency is not None:
        config["env"]["policy_frequency"] = args.policy_frequency
    checkpoint = REFERENCE_CHECKPOINT if args.reference else args.checkpoint
    name = "random_policy" if checkpoint is None else Path(checkpoint).stem
    out_dir = args.out or make_run_dir("evaluations", name)
    evaluate(config, checkpoint, out_dir, verbose=args.verbose)


if __name__ == "__main__":
    main()
