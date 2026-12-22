"""Record demo videos: the scene with the attention overlay, next to an agent panel.

    python -m src.visualize.demo                          # reference checkpoint, 10 episodes
    python -m src.visualize.demo --checkpoint <ckpt.tar> --episodes 3 --random-spawn --seed-base 7
    python -m src.visualize.demo --checkpoint runs/training/<sac run>/checkpoint-final.zip --seed-base 0

Agent panel: Q-value strips for the DQN. For SAC / TD3 / PPO the right-hand panel stacks, on one time axis,
  top:    reference speed vs actual speed (``overlay.SpeedPanel``)
  bottom: the continuous reward terms (speed term, proximity penalty if the env has it), the total reward the env
          returned, and the realized discounted return-to-go ``G_t`` (``reward_panel.py``). Collision / arrival are
          markers on the last step. Samples are at the end of each policy transition.
``G_t`` needs the future, so every continuous episode is run twice: a trace pass (no video) records the actions and
rewards and computes ``G_t`` backwards with the agent's own ``gamma`` (``agent.hyperparameters.gamma`` of the run
``config.json`` next to the checkpoint, else of the profile; ``--gamma`` overrides); then the same seed is replayed
with the recorded actions while the video is recorded. If the replay differs from the trace (rewards, flags,
length, outcome) that video is discarded with a warning. ``G_t`` is the *observed finite-episode* return: no critic
bootstrap, no entropy term, so for a time-limit truncation it is not a SAC Q-value. Use the modular reward env
(``--set env.id=intersection-random-spawn-modular-reward-v0``) to see the speed / proximity components; with the
default env only the total and ``G_t`` are shown. DQN demos are unchanged (single pass).

Videos go to runs/demos/<timestamp>_<name>/ (or --out). Existing files are never deleted.
"""
import argparse
from pathlib import Path

import numpy as np
from gymnasium.wrappers import RecordVideo
from highway_env.envs.common.graphics import EnvViewer

from src.common.config import available_algos, load_config
from src.common.rollout import run_episode
from src.common.run_dir import make_run_dir
from src.models.models import REFERENCE_CHECKPOINT, infer_algo, load_policy
from src.simulation.env_factory import make_env
from src.visualize.overlay import agent_display
from src.visualize.reward_panel import CombinedTimelinePanel
from src.visualize.reward_trace import ReplayMismatch, check_replay, collect_trace, gamma_of


def _replay_policy(agent, trace):
    """Policy that returns the traced actions in order (and keeps ``agent.previous_state`` for the attention overlay)."""
    actions = iter(trace.actions)

    def policy(obs):
        agent.previous_state = obs
        return next(actions)
    return policy


def record_demo(env_cfg, agent, episodes, out_dir, seed_base=None, name_prefix="demo", gamma=None):
    """Record ``episodes`` greedy episodes of ``agent`` to MP4 files in ``out_dir``; returns the new files.

    Continuous agents (no ``value_net``) get the reward / return-to-go panel with discount ``gamma`` (default: the
    loaded SB3 model's own); they are run twice per episode, see the module docstring. Unseeded episodes get an explicit random seed.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    before = set(out_dir.glob("*.mp4"))
    continuous = not hasattr(agent, "value_net")
    if continuous and gamma is None:  # default: the discount stored in the loaded SB3 model
        gamma = getattr(getattr(agent, "model", None), "gamma", None)
        if gamma is None:
            raise ValueError("record_demo needs gamma for continuous agents (return-to-go panel)")
        gamma = float(gamma)
    env = RecordVideo(make_env(env_cfg, render_mode="rgb_array"), video_folder=str(out_dir),
                      episode_trigger=lambda e: True, name_prefix=name_prefix)
    env.unwrapped.set_record_video_wrapper(env)
    trace_env = make_env(env_cfg) if continuous else None  # unrecorded env of the trace pass
    timeline = CombinedTimelinePanel(env) if continuous else None
    previous_env, agent.env = getattr(agent, "env", None), env  # the overlay reads the scene through agent.env
    EnvViewer.agent_display = agent_display(agent, env, timeline)
    agent.eval()
    try:
        for ep in range(episodes):
            seed = None if seed_base is None else seed_base + ep
            if not continuous:
                r = run_episode(env, agent.act, seed=seed)
            else:
                if seed is None:
                    seed = int(np.random.default_rng().integers(2 ** 31))
                trace, _ = collect_trace(trace_env, agent.act, seed, gamma)
                timeline.set_trace(trace)
                files = set(out_dir.glob("*.mp4"))
                r = run_episode(env, _replay_policy(agent, trace), seed=seed, trace=True)
                try:
                    check_replay(trace, r)
                except ReplayMismatch as e:
                    for f in set(out_dir.glob("*.mp4")) - files:  # only the video just written
                        f.unlink()
                    print(f"  Episode {ep + 1} (seed {seed}): replay diverged from the trace ({e}); video discarded")
                    continue
            print(f"  Episode {ep + 1}: {r['outcome'].upper()} | {r['entry']}->{r['destination']} "
                  f"| Steps: {r['steps']} | Reward: {r['reward']:.2f}" + (f" | Seed: {seed}" if continuous else ""))
    finally:
        env.close()
        if trace_env is not None:
            trace_env.close()
        EnvViewer.agent_display = None
        agent.env = previous_env
    return sorted(set(out_dir.glob("*.mp4")) - before)


def demo_checkpoint(config, checkpoint, out_dir, seed_base=None, gamma=None):
    """``gamma``: discount of the return-to-go panel (default: the resolved ``config["agent"]``)."""
    env = make_env(config["env"])
    agent = load_policy(config["agent"], checkpoint, env)
    env.close()
    print(f"=== Recording {config['evaluate']['demo_episodes']} demo episodes -> {out_dir}")
    return record_demo(config["env"], agent, config["evaluate"]["demo_episodes"], out_dir, seed_base,
                       gamma=gamma_of(config["agent"]) if gamma is None else gamma)


def trained_gamma(checkpoint, override=None):
    """``--gamma`` if given, else the gamma of the training run that wrote ``checkpoint`` (its ``config.json``), else
    ``None`` (``demo_checkpoint`` then uses the resolved config)."""
    if override is not None:
        return override
    run_config = Path(checkpoint).parent / "config.json"
    if Path(checkpoint).suffix == ".zip" and run_config.exists():
        import json
        with open(run_config) as f:
            return gamma_of(json.load(f)["agent"])
    return None


def build_parser():
    parser = argparse.ArgumentParser(description="Record demo videos with attention overlay")
    parser.add_argument("--checkpoint", default=str(REFERENCE_CHECKPOINT), help="checkpoint .tar (DQN) or .zip")
    parser.add_argument("--algo", choices=available_algos(),
                        help="algorithm profile (default: dqn, or read from the .zip checkpoint's run config.json)")
    parser.add_argument("--episodes", type=int, help="number of episodes")
    parser.add_argument("--seed-base", type=int, help="seed of the first episode (default: unseeded)")
    parser.add_argument("--random-spawn", action="store_true", help="random entry arm instead of south")
    parser.add_argument("--gamma", type=float, help="discount of the return-to-go panel (continuous agents; default: "
                        "the trained run's agent.hyperparameters.gamma, else the profile's)")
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
    for video in demo_checkpoint(config, args.checkpoint, out_dir, args.seed_base, trained_gamma(checkpoint, args.gamma)):
        print(f"  {video}")


if __name__ == "__main__":
    main()
