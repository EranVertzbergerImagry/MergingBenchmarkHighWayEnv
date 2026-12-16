"""Collect the Step-1 results (DQN vs SAC / TD3 / PPO) into tables and figures for the report.

    python -m src.evaluate.step1_report --matrix runs/matrix/<timestamp>_stageB \\
        --dqn-eval runs/step1_analysis/dqn_eval --dqn-dev-eval runs/step1_analysis/dqn_dev_eval \\
        --dqn-behaviour runs/step1_analysis/dqn_reference --out documentation/performance_documentation/step1

For every finished run of the matrix it reads ``evaluation/summary.json`` and ``eval_curve.csv``, and computes the
behaviour metrics of ``checkpoint-final.zip`` (``behaviour.py``; cached in ``<run>/behaviour/``). Writes
``results.json`` and PNG figures to ``--out``.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.common.config import load_config  # noqa: E402
from src.evaluate import behaviour  # noqa: E402
from src.models.models import load_policy  # noqa: E402
from src.simulation.env_factory import make_env  # noqa: E402

COLORS = {"dqn": "#2a78d6", "sac": "#eb6834", "td3": "#1baf7a", "ppo": "#eda100",  # validated categorical slots 1-4
          "ppo_v3": "#8a5cd6", "ppo_v4": "#c2447f"}
LABELS = {"dqn": "DQN (reference)", "sac": "SAC", "td3": "TD3", "ppo": "PPO", "ppo_v3": "PPO v3", "ppo_v4": "PPO v4"}
INK, MUTED, GRID = "#2b2b2a", "#6b6a64", "#e6e5e0"
BEHAVIOUR_EPISODES = 300
TRACE_SEEDS = (0, 1, 2, 3)

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb", "legend.frameon": False})


def _read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def run_behaviour(run_dir, episodes=BEHAVIOUR_EPISODES):
    """Behaviour metrics of a run's final checkpoint (cached in ``<run>/behaviour``)."""
    out = Path(run_dir) / "behaviour"
    if (out / "behaviour.json").exists():
        return json.loads((out / "behaviour.json").read_text()), np.load(out / "behaviour.npz")
    config = json.loads((Path(run_dir) / "config.json").read_text())
    config = load_config(algo=_profile(config), sets=["agent.device=cpu"])
    env = make_env(config["env"])
    agent = load_policy(config["agent"], Path(run_dir) / "checkpoint-final.zip", env)
    env.close()
    eps = behaviour.measure(config["env"], agent, episodes, 0)
    summary = behaviour.aggregate(eps)
    behaviour.save(out, eps, summary, config)
    return summary, np.load(out / "behaviour.npz")


def _profile(config):
    """Profile name of a run config (``agent.algo`` for runs made before profiles were recorded)."""
    return config.get("profile") or config["agent"]["algo"]


def collect(matrix_dir):
    runs = []
    for run_dir in sorted(Path(matrix_dir).iterdir()):
        if not (run_dir / "evaluation" / "summary.json").exists():
            continue
        config = json.loads((run_dir / "config.json").read_text())
        manifest = json.loads((run_dir / "manifest.json").read_text())
        beh, _ = run_behaviour(run_dir)
        runs.append({"algo": _profile(config), "seed": config["train"]["seed"], "dir": str(run_dir),
                     "final": json.loads((run_dir / "evaluation" / "summary.json").read_text()),
                     "curve": _read_csv(run_dir / "eval_curve.csv"), "behaviour": beh,
                     "wall_time_s": manifest.get("wall_time_s"), "timesteps": manifest.get("timesteps")})
    return runs


def _algos(runs):
    return [a for a in ("sac", "td3", "ppo", "ppo_v3", "ppo_v4") if any(r["algo"] == a for r in runs)]


def fig_learning_curves(runs, dqn_dev, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True)
    for ax, key, title in zip(axes, ("arrived_pct", "crashed_pct", "stall_pct"),
                              ("Arrived [%]", "Crashed [%]", "Stalled (timeout) [%]")):
        for algo in _algos(runs):
            curves = [r["curve"] for r in runs if r["algo"] == algo]
            for c in curves:
                ax.plot([int(p["timesteps"]) / 1000 for p in c], [float(p[key]) for p in c],
                        color=COLORS[algo], alpha=0.35, linewidth=1)
            n = min(len(c) for c in curves)
            steps = [int(p["timesteps"]) / 1000 for p in curves[0][:n]]
            mean = np.mean([[float(p[key]) for p in c[:n]] for c in curves], axis=0)
            ax.plot(steps, mean, color=COLORS[algo], linewidth=2.2, label=LABELS[algo])
            ax.annotate(LABELS[algo], (steps[-1], mean[-1]), xytext=(4, 0), textcoords="offset points",
                        color=INK, fontsize=9, va="center")
        ax.axhline(dqn_dev[key], color=COLORS["dqn"], linestyle="--", linewidth=2, label=LABELS["dqn"])
        ax.set_title(title, color=INK, loc="left")
        ax.set_xlabel("environment steps [thousands]")
        ax.set_ylim(0, 100)
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Deterministic evaluation during training (100 fixed dev seeds; thin = single seed, "
                 "thick = mean over seeds)", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=130)
    plt.close(fig)


def fig_final_outcomes(runs, dqn_final, out):
    policies = ["dqn"] + _algos(runs)
    keys = (("arrived_pct", "Arrived"), ("crashed_pct", "Crashed"), ("stall_pct", "Stalled"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (key, title) in zip(axes, keys):
        for i, p in enumerate(policies):
            values = [dqn_final[key]] if p == "dqn" else [r["final"][key] for r in runs if r["algo"] == p]
            mean = float(np.mean(values))
            ax.bar(i, mean, color=COLORS[p], width=0.62)
            if len(values) > 1:
                ax.scatter([i] * len(values), values, color=INK, s=14, zorder=3)
            ax.annotate(f"{mean:.1f}", (i, mean), xytext=(0, 4), textcoords="offset points", ha="center",
                        color=INK, fontsize=9)
        ax.set_xticks(range(len(policies)), [LABELS[p] for p in policies], fontsize=9)
        ax.set_title(f"{title} [%]", color=INK, loc="left")
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Final evaluation, 1000 episodes (seeds 0-999); bar = mean over training seeds, dots = "
                 "individual seeds", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "final_outcomes.png", dpi=130)
    plt.close(fig)


def fig_ref_speed_hist(dqn_beh, runs, out):
    policies = ["dqn"] + _algos(runs)
    fig, axes = plt.subplots(1, len(policies), figsize=(4 * len(policies), 3.2), sharey=True)
    for ax, p in zip(axes, policies):
        hists = [dqn_beh["ref_speed_hist"]] if p == "dqn" else \
            [r["behaviour"]["ref_speed_hist"] for r in runs if r["algo"] == p]
        edges = np.array(hists[0]["bin_edges"])
        pct = np.mean([h["pct"] for h in hists], axis=0)
        ax.bar(edges[:-1], pct, width=np.diff(edges) - 0.06, align="edge", color=COLORS[p])
        for v in (0, 4.5, 9):
            ax.axvline(v + 0.25, color=MUTED, linestyle=":", linewidth=1)
        ax.set_title(LABELS[p], color=INK, loc="left")
        ax.set_xlabel("reference speed [m/s]")
    axes[0].set_ylabel("% of decisions")
    fig.suptitle("Commanded reference speeds (300 episodes; dotted = the DQN's three levels)", color=INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "ref_speed_hist.png", dpi=130)
    plt.close(fig)


def fig_speed_traces(dqn_npz, runs, out, seeds=TRACE_SEEDS):
    """Reference and actual speed over time on the same scenarios, one row per seed, one column per policy."""
    policies = ["dqn"] + _algos(runs)
    npzs = {"dqn": dqn_npz}
    for algo in _algos(runs):
        first = min((r for r in runs if r["algo"] == algo), key=lambda r: r["seed"])
        npzs[algo] = np.load(Path(first["dir"]) / "behaviour" / "behaviour.npz")
    fig, axes = plt.subplots(len(seeds), len(policies), figsize=(3.6 * len(policies), 2.2 * len(seeds)),
                             sharex=True, sharey=True)
    for i, seed in enumerate(seeds):
        for j, p in enumerate(policies):
            ax = axes[i, j]
            z = npzs[p]
            speeds, refs = z[f"{seed}/speeds"], z[f"{seed}/refs"]
            ax.plot(np.arange(len(speeds)) / 15, speeds, color=COLORS[p], linewidth=2, label="actual")
            ax.step(np.arange(len(refs) + 1), np.r_[refs, refs[-1:]], where="post", color=INK, linewidth=1.2,
                    linestyle="--", label="reference")
            ax.text(0.98, 0.92, str(z[f"{seed}/outcome"]), transform=ax.transAxes, ha="right", va="top",
                    fontsize=8, color=MUTED)
            if i == 0:
                ax.set_title(LABELS[p], color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(f"seed {seed}\nspeed [m/s]")
            if i == len(seeds) - 1:
                ax.set_xlabel("time [s]")
            ax.set_ylim(-0.3, 10.3)
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Same scenarios for every policy: actual speed (solid), reference speed (dashed)\n"
                 "continuous agents: their first training seed", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "speed_traces.png", dpi=120)
    plt.close(fig)


def summarize_algo(runs, algo):
    rs = [r for r in runs if r["algo"] == algo]

    def stat(get):
        v = np.array([get(r) for r in rs], dtype=float)
        return {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v, ddof=1)) if len(v) > 1 else None,
                "values": v.tolist()}
    keys = ("arrived_pct", "crashed_pct", "stall_pct", "avg_reward")
    beh_keys = ("mean_ref_speed", "near_dqn_levels_pct", "mean_abs_dref", "ref_changes_per_ep", "saturation_pct",
                "accel_rms", "accel_p95", "accel_p99", "accel_max", "jerk_rms", "jerk_p95", "jerk_p99",
                "hard_brake_pct", "accel_sign_changes_per_ep", "mean_speed", "time_to_arrive_p50",
                "time_to_arrive_p90")
    result = {"seeds": [r["seed"] for r in rs],
              "final": {k: stat(lambda r, k=k: r["final"][k]) for k in keys},
              "per_destination": {d: {k: stat(lambda r, d=d, k=k: r["final"]["per_destination"][d][k])
                                      for k in ("arrived_pct", "crashed_pct", "stall_pct")}
                                  for d in sorted(rs[0]["final"]["per_destination"])},
              "behaviour": {k: stat(lambda r, k=k: r["behaviour"][k] if r["behaviour"][k] is not None else np.nan)
                            for k in beh_keys},
              "wall_time_h": stat(lambda r: (r["wall_time_s"] or np.nan) / 3600),
              "best_dev_eval": stat(lambda r: max(float(p["avg_reward"]) for p in r["curve"])),
              "final_dev_eval": {k: stat(lambda r, k=k: float(r["curve"][-1][k]))
                                 for k in ("arrived_pct", "crashed_pct", "stall_pct", "avg_reward")}}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Step-1 tables and figures")
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--dqn-eval", required=True, help="evaluation dir of the reference DQN, seeds 0..999")
    parser.add_argument("--dqn-dev-eval", required=True, help="evaluation dir of the reference DQN, dev seeds")
    parser.add_argument("--dqn-behaviour", required=True, help="behaviour dir of the reference DQN")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = collect(args.matrix)
    dqn_final = json.loads((Path(args.dqn_eval) / "summary.json").read_text())
    dqn_dev = json.loads((Path(args.dqn_dev_eval) / "summary.json").read_text())
    dqn_beh = json.loads((Path(args.dqn_behaviour) / "behaviour.json").read_text())
    dqn_npz = np.load(Path(args.dqn_behaviour) / "behaviour.npz")
    fig_learning_curves(runs, dqn_dev, out)
    fig_final_outcomes(runs, dqn_final, out)
    fig_ref_speed_hist(dqn_beh, runs, out)
    fig_speed_traces(dqn_npz, runs, out)
    results = {"dqn": {"final": dqn_final, "dev": dqn_dev, "behaviour": dqn_beh},
               **{algo: summarize_algo(runs, algo) for algo in _algos(runs)},
               "runs": [{k: r[k] for k in ("algo", "seed", "dir", "final", "behaviour", "wall_time_s", "timesteps")}
                        for r in runs]}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print(f"  {len(runs)} runs -> {out}")


if __name__ == "__main__":
    main()
