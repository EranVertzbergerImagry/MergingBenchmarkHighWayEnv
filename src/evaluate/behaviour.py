"""Driving-behaviour metrics of a policy: speed choices, continuity, comfort.

    python -m src.evaluate.behaviour --reference --episodes 300
    python -m src.evaluate.behaviour --checkpoint runs/training/<run>/checkpoint-final.zip --episodes 300

For each seeded episode (seed ``seed_base + i``, the same scenarios for every policy) it records

- per decision: the commanded reference speed ``v_ref`` (DQN: its target speed after the action; continuous agents:
  ``lmap(u)``) and the normalized action ``u`` (continuous only)
- per simulation sub-step (15 Hz): the ego's speed, from which acceleration and jerk are computed. Sub-steps after a
  collision are dropped (highway-env then applies an artificial emergency stop).

and aggregates

    ref_speed_hist          histogram of v_ref over 0..9 m/s (0.5 m/s bins)
    near_dqn_levels_pct     % of decisions with v_ref within 0.25 m/s of 0, 4.5 or 9 (100 % for the DQN)
    mean_abs_dref           mean |v_ref(t) - v_ref(t-1)| between decisions [m/s]
    ref_changes_per_ep      decisions per episode where v_ref changed by more than 0.25 m/s
    saturation_pct          % of decisions with |u| >= 0.99 (continuous only)
    accel_rms, accel_p95, accel_p99, accel_max     |a| statistics [m/s^2]
    jerk_rms, jerk_p95, jerk_p99                   |da/dt| statistics [m/s^3]
    hard_brake_pct          % of sub-steps with a < -3 m/s^2
    accel_sign_changes_per_ep   sign changes of a (ignoring |a| < 0.1)
    mean_speed, time_to_arrive_p50 / p90 (arrived episodes only, s)

Output: behaviour.json (aggregates) and behaviour.npz (all per-step arrays) in ``--out``.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.common.config import available_algos, load_config, save_config
from src.common.outcomes import ARRIVED, episode_outcome
from src.common.run_dir import make_run_dir
from src.models.models import REFERENCE_CHECKPOINT, infer_algo, load_policy
from src.simulation.env_factory import make_env

DQN_LEVELS = np.array([0.0, 4.5, 9.0])
LEVEL_TOLERANCE = 0.25
HARD_BRAKE = -3.0
SIGN_DEADBAND = 0.1
HIST_BINS = np.arange(0.0, 9.5 + 1e-9, 0.5)


def _record_substeps(env, speeds):
    """Append the ego speed after every simulation sub-step (until it crashes) to ``speeds``."""
    base = env.unwrapped
    road_step = base.road.step

    def step(dt):
        road_step(dt)
        if not base.vehicle.crashed:
            speeds.append(float(base.vehicle.speed))
    base.road.step = step


def _ref_speed(env):
    base = env.unwrapped
    ref = getattr(base.action_type, "last_target_speed", None)
    return float(base.vehicle.target_speed if ref is None else ref)


def run_behaviour_episode(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    base = env.unwrapped
    speeds = [float(base.vehicle.speed)]
    _record_substeps(env, speeds)
    refs, us, done, steps = [], [], False, 0
    while not done:
        action = policy(obs)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
        refs.append(_ref_speed(env))
        a = np.asarray(action)
        us.append(float(a.reshape(-1)[0]) if np.issubdtype(a.dtype, np.floating) else np.nan)
    return {"seed": seed, "outcome": episode_outcome(info), "steps": steps,
            "duration_s": steps / base.config["policy_frequency"], "refs": np.array(refs), "us": np.array(us),
            "speeds": np.array(speeds), "dt": 1.0 / base.config["simulation_frequency"]}


def _pct(values, q):
    return float(np.percentile(values, q)) if len(values) else float("nan")


def aggregate(episodes):
    refs = np.concatenate([e["refs"] for e in episodes])
    us = np.concatenate([e["us"] for e in episodes])
    dref = np.concatenate([np.abs(np.diff(e["refs"])) for e in episodes])
    accels, jerks, sign_changes = [], [], []
    for e in episodes:
        a = np.diff(e["speeds"]) / e["dt"]
        accels.append(a)
        jerks.append(np.diff(a) / e["dt"])
        signs = np.sign(a[np.abs(a) >= SIGN_DEADBAND])
        sign_changes.append(int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0)
    a, j = np.abs(np.concatenate(accels)), np.abs(np.concatenate(jerks))
    signed_a = np.concatenate(accels)
    arrive_times = [e["duration_s"] for e in episodes if e["outcome"] == ARRIVED]
    near = np.min(np.abs(refs[:, None] - DQN_LEVELS[None, :]), axis=1) <= LEVEL_TOLERANCE
    continuous = not np.all(np.isnan(us))
    hist, _ = np.histogram(refs, bins=HIST_BINS)
    return {
        "episodes": len(episodes), "decisions": int(len(refs)),
        "ref_speed_hist": {"bin_edges": HIST_BINS.tolist(), "pct": (100 * hist / max(len(refs), 1)).tolist()},
        "mean_ref_speed": float(refs.mean()),
        "near_dqn_levels_pct": float(100 * near.mean()),
        "mean_abs_dref": float(dref.mean()) if len(dref) else float("nan"),
        "ref_changes_per_ep": float(np.mean([np.sum(np.abs(np.diff(e["refs"])) > LEVEL_TOLERANCE)
                                             for e in episodes])),
        "saturation_pct": float(100 * np.mean(np.abs(us) >= 0.99)) if continuous else None,
        "accel_rms": float(np.sqrt(np.mean(a ** 2))), "accel_p95": _pct(a, 95), "accel_p99": _pct(a, 99),
        "accel_max": float(a.max()),
        "jerk_rms": float(np.sqrt(np.mean(j ** 2))), "jerk_p95": _pct(j, 95), "jerk_p99": _pct(j, 99),
        "hard_brake_pct": float(100 * np.mean(signed_a < HARD_BRAKE)),
        "accel_sign_changes_per_ep": float(np.mean(sign_changes)),
        "mean_speed": float(np.mean(np.concatenate([e["speeds"] for e in episodes]))),
        "time_to_arrive_p50": _pct(arrive_times, 50), "time_to_arrive_p90": _pct(arrive_times, 90),
        "outcomes_pct": {o: float(100 * np.mean([e["outcome"] == o for e in episodes]))
                         for o in ("arrived", "crashed", "stall")},
    }


def measure(env_cfg, agent, episodes, seed_base):
    env = make_env(env_cfg)
    agent.eval()
    results = [run_behaviour_episode(env, agent.act, seed_base + i) for i in range(episodes)]
    env.close()
    return results


def save(out_dir, episodes, summary, config):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "behaviour.json", "w") as f:
        json.dump(summary, f, indent=2)
    arrays = {}
    for e in episodes:
        for key in ("refs", "us", "speeds"):
            arrays[f"{e['seed']}/{key}"] = e[key]
        arrays[f"{e['seed']}/outcome"] = np.array(e["outcome"])
    np.savez_compressed(out_dir / "behaviour.npz", **arrays)
    save_config(config, out_dir / "config.json")


def build_parser():
    parser = argparse.ArgumentParser(description="Speed-choice, continuity and comfort metrics of a policy")
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument("--checkpoint", help=".tar (DQN) or .zip (SAC / TD3 / PPO)")
    who.add_argument("--reference", action="store_true", help="the reference DQN")
    parser.add_argument("--algo", choices=available_algos(), help="default: inferred from the checkpoint")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument("--set", action="append", default=[], metavar="KEY.PATH=VALUE")
    parser.add_argument("--out", help="output directory (default: runs/behaviour/<timestamp>_<name>)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    checkpoint = Path(REFERENCE_CHECKPOINT if args.reference else args.checkpoint)
    config = load_config(sets=args.set, algo=args.algo or infer_algo(checkpoint))
    env = make_env(config["env"])
    agent = load_policy(config["agent"], checkpoint, env)
    env.close()
    name = f"{checkpoint.parent.name}_{checkpoint.stem}" if (checkpoint.parent / "config.json").exists() \
        else checkpoint.stem
    out_dir = Path(args.out) if args.out else make_run_dir("behaviour", name)
    episodes = measure(config["env"], agent, args.episodes, args.seed_base)
    summary = aggregate(episodes)
    save(out_dir, episodes, summary, config)
    print(json.dumps({k: v for k, v in summary.items() if k != "ref_speed_hist"}, indent=1))
    print(f"  Saved to {out_dir}")
    return summary


if __name__ == "__main__":
    main()
