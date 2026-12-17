"""Stage-1 analysis of the SAC 5 Hz experiment: tables + plots vs the 1 Hz SAC baseline.

    python -m src.evaluate.sac_5hz_report --out runs/analysis/sac_5hz_gamma095_300k
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXP = Path("runs/training/sac_5hz_gamma095_300k")
BASE = Path("runs/matrix/2026-11-30_18-52-51_stageB")
RUNS = {"5 Hz": {s: EXP / f"seed-0{s}" for s in (1, 2, 3)},
        "1 Hz": {s: BASE / f"sac_speed_v1_seed-0{s}" for s in (1, 2)}}
FREQ = {"5 Hz": 5, "1 Hz": 1}
COLOR = {"5 Hz": "#d95f02", "1 Hz": "#1b9e77"}


def load_eval(label):
    out = {}
    for s, d in RUNS[label].items():
        df = pd.read_csv(d / "eval_curve.csv")
        df["sim_time_s"] = df["timesteps"] / FREQ[label]
        out[s] = df
    return out


def tb_scalars(run, tags=("train/actor_loss", "train/critic_loss", "train/ent_coef")):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(next((run / "tb").iterdir())), size_guidance={"scalars": 0})
    acc.Reload()
    return {t: pd.DataFrame([(e.step, e.value) for e in acc.Scalars(t)], columns=["step", "value"])
            for t in tags if t in acc.Tags()["scalars"]}


def band(ax, curves, col, x, label):
    xs = curves[next(iter(curves))][x].values
    ys = np.array([c[col].values for c in curves.values()])
    for y in ys:
        ax.plot(xs, y, color=COLOR[label], alpha=0.3, lw=0.8)
    ax.plot(xs, ys.mean(0), color=COLOR[label], lw=2, label=f"{label} mean (n={len(ys)})")
    if len(ys) > 1:
        ax.fill_between(xs, ys.min(0), ys.max(0), color=COLOR[label], alpha=0.12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/analysis/sac_5hz_gamma095_300k")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    ev = {k: load_eval(k) for k in RUNS}
    cols = [("avg_reward", "eval mean return"), ("crashed_pct", "collision rate [%]"), ("arrived_pct", "arrival rate [%]")]

    for x, xl, name in (("timesteps", "environment steps", "vs_steps"), ("sim_time_s", "simulated driving time [s]", "vs_simtime")):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
        for ax, (c, t) in zip(axes, cols):
            for label in ev:
                band(ax, ev[label], c, x, label)
            ax.set(xlabel=xl, title=t); ax.grid(alpha=.3)
            if x == "sim_time_s":
                ax.set_xscale("log")
        axes[0].legend()
        fig.tight_layout(); fig.savefig(out / f"eval_{name}.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))  # 5 Hz only, steps, seed traces
    for ax, (c, t) in zip(axes, cols):
        band(ax, ev["5 Hz"], c, "timesteps", "5 Hz"); ax.set(xlabel="environment steps", title=t); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "eval_5hz_seeds.png", dpi=130); plt.close(fig)

    # interval comparison (checkpoints 110k..200k vs 210k..300k; 100k belongs to the first window's start)
    rows = []
    for label in ev:
        for s, df in ev[label].items():
            a = df[(df.timesteps > 100000) & (df.timesteps <= 200000)]
            b = df[df.timesteps > 200000]
            rows.append({"freq": label, "seed": s, **{f"{c}_{n}": d[c].mean() for n, d in (("100-200k", a), ("200-300k", b))
                         for c, _ in cols},
                         **{f"{c}_slope_per100k_{n}": np.polyfit(d.timesteps / 1e5, d[c], 1)[0]
                            for n, d in (("100-200k", a), ("200-300k", b)) for c, _ in cols}})
    iv = pd.DataFrame(rows)
    iv.to_csv(out / "interval_comparison.csv", index=False)

    # final-level summary (mean of last 5 evals = 260k..300k), smoothness from eval_episodes (5 Hz only) and training
    summ = []
    for label in ev:
        for s, df in ev[label].items():
            last = df.tail(5)
            ep = pd.read_csv(RUNS[label][s] / "episodes.csv")
            late = ep[ep.timesteps > 200000 * 1]
            summ.append({"freq": label, "seed": s, "reward_last5": last.avg_reward.mean(), "crash_last5": last.crashed_pct.mean(),
                         "arrive_last5": last.arrived_pct.mean(), "stall_last5": last.stall_pct.mean(),
                         "best_arrive": df.arrived_pct.max(), "train_mean_abs_du_200k+": late.mean_abs_du.mean(),
                         "train_saturation_200k+": late.saturation.mean(), "train_mean_speed_200k+": late.mean_speed.mean()})
    pd.DataFrame(summ).to_csv(out / "final_summary.csv", index=False)

    # 5 Hz per-episode eval detail (reward std, duration, speed, accel)
    det = []
    for s, d in RUNS["5 Hz"].items():
        e = pd.read_csv(d / "eval_episodes.csv")
        g = e.groupby("timesteps")
        det.append(pd.DataFrame({"seed": s, "reward_std": g.reward.std(), "duration_s": g.duration_s.mean(),
                                 "mean_speed": g.mean_speed.mean(), "mean_abs_acc": g.mean_abs_acc.mean(),
                                 "max_decel": g.max_decel.mean(), "mean_abs_du_target": g.mean_abs_du_target.mean()}).reset_index())
    det = pd.concat(det)
    det.to_csv(out / "eval_detail_5hz.csv", index=False)
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
    for ax, c in zip(axes, ("reward_std", "mean_speed", "mean_abs_acc", "mean_abs_du_target")):
        for s, d in det.groupby("seed"):
            ax.plot(d.timesteps, d[c], label=f"seed {s}")
        ax.set(title=c, xlabel="environment steps"); ax.grid(alpha=.3)
    axes[0].legend(); fig.tight_layout(); fig.savefig(out / "eval_detail_5hz.png", dpi=130); plt.close(fig)

    # SAC learning diagnostics
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for s, d in RUNS["5 Hz"].items():
        for ax, (t, v) in zip(axes, tb_scalars(d).items()):
            ax.plot(v.step, v.value, label=f"seed {s}", lw=.8); ax.set_title(t); ax.set_xlabel("environment steps"); ax.grid(alpha=.3)
    axes[0].legend(); fig.tight_layout(); fig.savefig(out / "sac_losses_5hz.png", dpi=130); plt.close(fig)

    # training reward (rolling, per step budget)
    fig, ax = plt.subplots(figsize=(7, 4))
    for s, d in RUNS["5 Hz"].items():
        ep = pd.read_csv(d / "episodes.csv"); ax.plot(ep.timesteps, ep.reward.rolling(200).mean(), label=f"seed {s}")
    ax.set(title="training episode return (rolling 200)", xlabel="environment steps"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "train_reward_5hz.png", dpi=130); plt.close(fig)
    print(iv.round(2).to_string()); print(pd.DataFrame(summ).round(2).to_string())
    print(det.groupby("seed").tail(1).round(3).to_string())


if __name__ == "__main__":
    main()
