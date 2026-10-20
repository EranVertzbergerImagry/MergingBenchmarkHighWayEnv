"""Live pygame window with the attention + Q-value overlay.

    python -m src.visualize.viewer                         # reference checkpoint
    python -m src.visualize.viewer --checkpoint <ckpt.tar> --episodes 5 --random-spawn

Close the window or press Ctrl+C to stop.
"""
import argparse

from rl_agents.agents.common.graphics import AgentGraphics

from src.common.config import load_config
from src.common.rollout import run_episode
from src.models.models import REFERENCE_CHECKPOINT, build_agent, load_checkpoint
from src.simulation.env_factory import make_env


def view(env_cfg, agent, episodes, seed_base=None):
    env = make_env(env_cfg, render_mode="human")
    previous_env, agent.env = getattr(agent, "env", None), env
    agent.eval()
    attached = False

    def attach_overlay(*_):  # the viewer exists only once the env has rendered, so attach on the first step
        nonlocal attached
        if not attached:
            env.unwrapped.viewer.set_agent_display(
                lambda agent_surface, sim_surface: AgentGraphics.display(agent, agent_surface, sim_surface))
            attached = True

    try:
        for ep in range(episodes):
            seed = None if seed_base is None else seed_base + ep
            r = run_episode(env, agent.act, seed=seed, on_step=attach_overlay)
            print(f"  Episode {ep + 1}: {r['outcome'].upper()} | {r['entry']}->{r['destination']} "
                  f"| Steps: {r['steps']} | Reward: {r['reward']:.2f}")
    finally:
        env.close()
        agent.env = previous_env


def build_parser():
    parser = argparse.ArgumentParser(description="Watch an agent drive, with attention overlay")
    parser.add_argument("--checkpoint", default=str(REFERENCE_CHECKPOINT), help="checkpoint .tar")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed-base", type=int, help="seed of the first episode (default: unseeded)")
    parser.add_argument("--random-spawn", action="store_true", help="random entry arm instead of south")
    parser.add_argument("--set", action="append", default=[], metavar="KEY.PATH=VALUE")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = load_config(sets=args.set)
    if args.random_spawn:
        config["env"]["spawn_entry"] = None
    env = make_env(config["env"])
    agent = build_agent(config["agent"], env)
    load_checkpoint(agent, args.checkpoint)
    env.close()
    view(config["env"], agent, args.episodes, args.seed_base)


if __name__ == "__main__":
    main()
