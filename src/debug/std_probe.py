"""State dependence of a squashed-Gaussian PPO checkpoint's action distribution (ppo_v3 / ppo_v4).

    python -m src.debug.std_probe --algo ppo_v4 --checkpoint runs/training/<run>/checkpoint-final.zip
    python -m src.debug.std_probe --algo ppo_v3 --checkpoint <ckpt.zip> --episodes 20 --seed-base 10000

Prints ``mu(s)``, ``std(s)`` and the deterministic action ``tanh(mu)`` on the fixed probe states
(``models.policy_diagnostics.probe_observations``: the same states the ppo_v4 training callback tracks), then
``distribution_stats`` (mean / median / p10 / p90, near-saturation, non-finite counts) over every observation of
``--episodes`` deterministic episodes with ``--seed-base + i``. Read-only: nothing is trained or written.
"""
import argparse

import numpy as np

from src.common.config import load_config
from src.common.rollout import run_episode
from src.models.policy_diagnostics import (distribution_stats, policy_log_std_bounds, probe_observations,
                                           squashed_policy_params)
from src.models.sb3_agents import load_sb3_agent
from src.simulation.env_factory import make_env


def probe_table(policy, env_cfg):
    obs, labels, infos = probe_observations(env_cfg)
    mu, _, log_std, std = squashed_policy_params(policy, obs)
    return [{"label": label, **info, "mu": float(m[0]), "log_std": float(ls[0]), "std": float(s[0]),
             "det_action": float(np.tanh(m[0]))}
            for label, info, m, ls, s in zip(labels, infos, mu, log_std, std)]


def episode_stats(agent, env_cfg, episodes, seed_base):
    env = make_env(env_cfg)
    agent.eval()
    observations, actions = [], []

    def policy(obs):
        observations.append(np.array(obs, dtype=np.float32))
        action = agent.act(obs)
        actions.append(action)
        return action

    try:
        for i in range(episodes):
            run_episode(env, policy, seed=seed_base + i)
    finally:
        env.close()
    policy_net = agent.model.policy
    mu, raw, log_std, _ = squashed_policy_params(policy_net, np.stack(observations))
    # the executed actions here are deterministic (tanh(mu)); the stochastic action would be tanh(z), z ~ N(mu, std)
    return distribution_stats(mu, raw, log_std, np.concatenate(actions), policy_log_std_bounds(policy_net))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", required=True, help="profile of the checkpoint, e.g. ppo_v3 or ppo_v4")
    parser.add_argument("--checkpoint", required=True, help=".zip checkpoint")
    parser.add_argument("--episodes", type=int, default=10, help="deterministic episodes for the aggregate stats")
    parser.add_argument("--seed-base", type=int, default=10_000)
    parser.add_argument("--no-verify", action="store_true", help="skip the sha256 sidecar check")
    args = parser.parse_args(argv)
    config = load_config(algo=args.algo, sets=["agent.device=cpu"])
    agent = load_sb3_agent(config["agent"], args.checkpoint, verify=not args.no_verify)
    policy = agent.model.policy
    print(f"{type(policy).__name__}, log_std bounds: {policy_log_std_bounds(policy)}")
    print(f"{'probe':<22s} {'dest':>4s} {'speed':>6s} {'veh':>4s} {'mu':>8s} {'std':>8s} {'tanh(mu)':>9s}")
    rows = probe_table(policy, config["env"])
    for r in rows:
        print(f"{r['label']:<22s} {r['destination']:>4s} {r['ego_speed']:6.2f} {r['vehicles_observed']:4d} "
              f"{r['mu']:8.3f} {r['std']:8.4f} {r['det_action']:9.3f}")
    stds = np.array([r["std"] for r in rows])
    print(f"probe std: min {stds.min():.4f}  max {stds.max():.4f}  max/min {stds.max() / stds.min():.3f}")
    if args.episodes:
        stats = episode_stats(agent, config["env"], args.episodes, args.seed_base)
        print(f"\nover {args.episodes} deterministic episodes (seeds {args.seed_base}..):")
        for k, v in stats.items():
            print(f"  {k:<22s} {v:.4g}" if isinstance(v, float) else f"  {k:<22s} {v}")
    return rows


if __name__ == "__main__":
    main()
