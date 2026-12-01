"""Record demo videos: the scene with the attention overlay, next to an agent panel.

    python -m src.visualize.demo                          # reference checkpoint, 10 episodes
    python -m src.visualize.demo --checkpoint <ckpt.tar> --episodes 3 --random-spawn --seed-base 7
    python -m src.visualize.demo --checkpoint runs/training/<sac run>/checkpoint-final.zip --seed-base 0

Agent panel: Q-value strips for the DQN; reference speed vs actual speed over time for SAC / TD3 / PPO
(see ``overlay.py``).

Videos go to runs/demos/<timestamp>_<name>/ (or --out). Existing files are never deleted.
"""
import argparse
from pathlib import Path

from gymnasium.wrappers import RecordVideo
from highway_env.envs.common.graphics import EnvViewer

from src.common.config import available_algos, load_config
from src.common.rollout import run_episode
from src.common.run_dir import make_run_dir
from src.models.models import REFERENCE_CHECKPOINT, infer_algo, load_policy
from src.simulation.env_factory import make_env
from src.visualize.overlay import agent_display


def record_demo(env_cfg, agent, episodes, out_dir, seed_base=None, name_prefix="demo"):
    """Record ``episodes`` greedy episodes of ``agent`` to MP4 files in ``out_dir``; returns the new files."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    before = set(out_dir.glob("*.mp4"))
    env = RecordVideo(make_env(env_cfg, render_mode="rgb_array"), video_folder=str(out_dir),
                      episode_trigger=lambda e: True, name_prefix=name_prefix)
    env.unwrapped.set_record_video_wrapper(env)
    previous_env, agent.env = getattr(agent, "env", None), env  # the overlay reads the scene through agent.env
    EnvViewer.agent_display = agent_display(agent, env)
    agent.eval()
    try:
        for ep in range(episodes):
            seed = None if seed_base is None else seed_base + ep
            r = run_episode(env, agent.act, seed=seed)
            print(f"  Episode {ep + 1}: {r['outcome'].upper()} | {r['entry']}->{r['destination']} "
                  f"| Steps: {r['steps']} | Reward: {r['reward']:.2f}")
    finally:
        env.close()
        EnvViewer.agent_display = None
        agent.env = previous_env
    return sorted(set(out_dir.glob("*.mp4")) - before)


def demo_checkpoint(config, checkpoint, out_dir, seed_base=None):
    env = make_env(config["env"])
    agent = load_policy(config["agent"], checkpoint, env)
    env.close()
    print(f"=== Recording {config['evaluate']['demo_episodes']} demo episodes -> {out_dir}")
    return record_demo(config["env"], agent, config["evaluate"]["demo_episodes"], out_dir, seed_base)


def build_parser():
    parser = argparse.ArgumentParser(description="Record demo videos with attention overlay")
    parser.add_argument("--checkpoint", default=str(REFERENCE_CHECKPOINT), help="checkpoint .tar (DQN) or .zip")
    parser.add_argument("--algo", choices=available_algos(),
                        help="algorithm profile (default: dqn, or read from the .zip checkpoint's run config.json)")
    parser.add_argument("--episodes", type=int, help="number of episodes")
    parser.add_argument("--seed-base", type=int, help="seed of the first episode (default: unseeded)")
    parser.add_argument("--random-spawn", action="store_true", help="random entry arm instead of south")
    parser.add_argument("--set", action="append", default=[], metavar="KEY.PATH=VALUE")
    parser.add_argument("--out", help="output directory (default: runs/demos/<timestamp>_<name>)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = load_config(sets=args.set, algo=args.algo or infer_algo(args.checkpoint))
    if args.episodes is not None:
        config["evaluate"]["demo_episodes"] = args.episodes
    if args.random_spawn:
        config["env"]["spawn_entry"] = None
    checkpoint = Path(args.checkpoint)
    name = f"{checkpoint.parent.name}_{checkpoint.stem}" if (checkpoint.parent / "config.json").exists() \
        else checkpoint.stem
    out_dir = args.out or make_run_dir("demos", name)
    for video in demo_checkpoint(config, args.checkpoint, out_dir, args.seed_base):
        print(f"  {video}")


if __name__ == "__main__":
    main()
