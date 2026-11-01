"""Per-step trace of one episode: observation, Q-values, attention, action, reward, outcome.

    python -m src.debug.trace --seed 12                      # reference checkpoint, south entry
    python -m src.debug.trace --checkpoint <ckpt.tar> --seed 3 --random-spawn --out trace.npz

Prints a step table (action, Q-values, the 3 most-attended vehicles with their ego-frame position)
and optionally saves all arrays to an .npz file.
"""
import argparse

import numpy as np

from src.common.config import load_config
from src.common.rollout import run_episode
from src.models.models import REFERENCE_CHECKPOINT, attention, build_agent, load_checkpoint, q_values
from src.simulation.env_factory import make_env

ACTIONS = ("SLOWER", "IDLE", "FASTER")


def trace_episode(env, agent, seed):
    """Run one greedy episode and return the rollout trace plus per-step ``q`` and ``attention`` arrays."""
    qs, attentions = [], []

    def policy(obs):
        qs.append(np.asarray(q_values(agent, obs), dtype=np.float64))
        attentions.append(attention(agent, obs))
        return agent.act(obs)

    agent.eval()
    trace = run_episode(env, policy, seed=seed, trace=True)
    trace["q"], trace["attention"] = np.stack(qs), np.stack(attentions)
    return trace


def format_trace(trace, top=3):
    lines = [f"seed {trace['seed']}: {trace['entry']} -> {trace['destination']}: {trace['outcome'].upper()} "
             f"after {trace['steps']} steps, return {trace['reward']:.2f}",
             f"{'step':>4} {'action':<7} {'Q[SLOWER, IDLE, FASTER]':<26} {'reward':>7}  top attention (vehicle(x, y) = weight; ego = row 0)"]
    for t in range(trace["steps"]):
        obs, att = trace["obs"][t], trace["attention"][t].mean(axis=0).ravel()  # average over heads
        present = np.flatnonzero(obs[:, 0] >= 0.5)
        ranked = present[np.argsort(-att[present])][:top]
        focus = ", ".join(f"{'ego' if i == 0 else f'v{i}'}({obs[i, 1]:+.2f},{obs[i, 2]:+.2f})={att[i]:.2f}"
                          for i in ranked)
        q = ", ".join(f"{v:+.2f}" for v in trace["q"][t])
        lines.append(f"{t:>4} {ACTIONS[trace['actions'][t]]:<7} [{q}]{'':<4} {trace['rewards'][t]:>7.2f}  {focus}")
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(description="Step-by-step trace of one episode")
    parser.add_argument("--checkpoint", default=str(REFERENCE_CHECKPOINT), help="checkpoint .tar")
    parser.add_argument("--seed", type=int, required=True, help="episode seed")
    parser.add_argument("--random-spawn", action="store_true", help="random entry arm instead of south")
    parser.add_argument("--set", action="append", default=[], metavar="KEY.PATH=VALUE")
    parser.add_argument("--out", help="save the trace arrays to this .npz file")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = load_config(sets=args.set)
    if args.random_spawn:
        config["env"]["spawn_entry"] = None
    env = make_env(config["env"])
    agent = build_agent(config["agent"], env)
    load_checkpoint(agent, args.checkpoint)
    trace = trace_episode(env, agent, args.seed)
    env.close()
    print(format_trace(trace))
    if args.out:
        np.savez_compressed(args.out, **{k: np.asarray(v) for k, v in trace.items()})
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
