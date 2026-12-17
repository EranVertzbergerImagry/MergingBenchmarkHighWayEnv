"""Stage 1-3 analysis of the SAC 5 Hz experiment (A = gamma 0.95 to 600k, B = gamma 0.9898 to 600k, 1 Hz baseline)."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

T = Path("runs/training")
OUT = Path("runs/analysis/sac_5hz_stages"); OUT.mkdir(parents=True, exist_ok=True)
BASE = Path("runs/matrix/2026-11-30_18-52-51_stageB")


def curve(parts):
    return pd.concat([pd.read_csv(p / "eval_curve.csv") for p in parts]).reset_index(drop=True)


def episodes(parts):
    return pd.concat([pd.read_csv(p / "eval_episodes.csv") for p in parts]).reset_index(drop=True)


A = {s: [T / f"sac_5hz_gamma095_300k/seed-0{s}", T / f"sac_5hz_gamma095_600k/seed-0{s}"] for s in (1, 2, 3)}
B = {s: [T / f"sac_5hz_gamma09898/seed-0{s}"] for s in (1, 2, 3)}
Z = {s: [BASE / f"sac_speed_v1_seed-0{s}"] for s in (1, 2)}
GROUPS = {"A: 5 Hz, γ=0.95": A, "B: 5 Hz, γ=0.9898": B, "1 Hz, γ=0.95": Z}
COL = dict(zip(GROUPS, ["#d95f02", "#7570b3", "#1b9e77"]))
FREQ = dict(zip(GROUPS, [5, 5, 1]))
C = {g: {s: curve(p) for s, p in d.items()} for g, d in GROUPS.items()}

cols = [("avg_reward", "eval mean return"), ("crashed_pct", "collision rate [%]"), ("arrived_pct", "arrival rate [%]")]
for xname in ("steps", "simtime"):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.3))
    for ax, (c, t) in zip(axes, cols):
        for g, cs in C.items():
            xs = cs[next(iter(cs))].timesteps.values
            ys = np.array([v[c].values for v in cs.values()])
            x = xs if xname == "steps" else xs / FREQ[g]
            for y in ys:
                ax.plot(x, y, color=COL[g], alpha=.25, lw=.7)
            ax.plot(x, ys.mean(0), color=COL[g], lw=2, label=g)
        ax.set(title=t, xlabel="environment steps" if xname == "steps" else "simulated driving time [s] (log)"); ax.grid(alpha=.3)
        if xname == "simtime": ax.set_xscale("log")
        if c == "avg_reward":
            ax.set_yscale("symlog", linthresh=10)
    axes[0].legend(); fig.tight_layout(); fig.savefig(OUT / f"eval_{xname}.png", dpi=130); plt.close(fig)

# windows
wins = [("100-200k", 100000, 200000), ("200-300k", 200000, 300000), ("300-400k", 300000, 400000),
        ("400-500k", 400000, 500000), ("500-600k", 500000, 600000)]
rows = []
for g, cs in C.items():
    for s, df in cs.items():
        r = {"group": g, "seed": s}
        for n, lo, hi in wins:
            d = df[(df.timesteps > lo) & (df.timesteps <= hi)]
            if len(d):
                r.update({f"arr_{n}": d.arrived_pct.mean(), f"crash_{n}": d.crashed_pct.mean(), f"stall_{n}": d.stall_pct.mean()})
        rows.append(r)
W = pd.DataFrame(rows); W.to_csv(OUT / "windows.csv", index=False)
print(W.round(1).to_string())
print(W.groupby("group").mean(numeric_only=True).drop(columns="seed").round(1).T.to_string())

# per-episode stats pooled over windows: mean + bootstrap-free SE across the 3 seeds
def pooled(g, parts, lo, hi):
    out = []
    for s, p in parts.items():
        e = episodes(p) if g != "1 Hz, γ=0.95" else None
        if e is None: continue
        e = e[(e.timesteps > lo) & (e.timesteps <= hi)]
        out.append(e.assign(seed=s))
    return pd.concat(out)
rows = []
for g, parts in list(GROUPS.items())[:2]:
    for n, lo, hi in wins[1:]:
        e = pooled(g, parts, lo, hi)
        e = e.assign(crash=(e.outcome == "crashed"), arr=(e.outcome == "arrived"))
        rows.append({"group": g, "window": n, "crash%": 100 * e.crash.mean(), "arr%": 100 * e.arr.mean(),
                     "reward_std": e.reward.std(), "dur_s": e.duration_s.mean(), "speed": e.mean_speed.mean(),
                     "abs_acc": e.mean_abs_acc.mean(), "max_decel": e.max_decel.mean(), "du_target": e.mean_abs_du_target.mean(),
                     "n_ep": len(e)})
P = pd.DataFrame(rows); P.to_csv(OUT / "pooled_eval_windows.csv", index=False); print(P.round(3).to_string())

# final 1000-episode evaluation
fin = []
for g, parts in GROUPS.items():
    for s, p in parts.items():
        d = p[-1] / "evaluation" / "summary.json"
        if d.exists():
            j = json.load(open(d)); fin.append({"group": g, "seed": s, **{k: j[k] for k in ("arrived_pct", "crashed_pct", "stall_pct", "avg_reward")}})
F = pd.DataFrame(fin); F.to_csv(OUT / "final_1000ep.csv", index=False); print(F.round(1).to_string())
print(F.groupby("group").mean(numeric_only=True).round(1).to_string())

# per-seed slope of crash/arrival over 300-600k and checkpoints
print("slopes 300-600k (pts per 100k):")
for g in list(C)[:2]:
    for s, df in C[g].items():
        d = df[df.timesteps > 300000]
        print(g, s, "arr %.2f crash %.2f" % tuple(np.polyfit(d.timesteps / 1e5, d[c], 1)[0] for c in ("arrived_pct", "crashed_pct")))

# training diagnostics + smoothness
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
for g in list(GROUPS)[:2]:
    for s, p in GROUPS[g].items():
        for part in p:
            a = EventAccumulator(str(next((part / "tb").iterdir())), size_guidance={"scalars": 0}); a.Reload()
            for ax, tag in zip(axes, ("train/actor_loss", "train/critic_loss", "train/ent_coef")):
                ev = a.Scalars(tag); ax.plot([e.step for e in ev], [e.value for e in ev], color=COL[g], lw=.6, alpha=.7)
                ax.set(title=tag, xlabel="steps"); ax.grid(alpha=.3)
axes[1].set_yscale("log")
fig.tight_layout(); fig.savefig(OUT / "sac_diagnostics.png", dpi=130); plt.close(fig)

fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
for g in list(GROUPS)[:2]:
    for s, p in GROUPS[g].items():
        e = episodes(p).groupby("timesteps")
        for ax, c in zip(axes, ("reward", "mean_speed", "mean_abs_acc", "mean_abs_du_target")):
            ax.plot(e[c].mean().index, e[c].mean().values if c != "reward" else e[c].std().values, color=COL[g], lw=.9, alpha=.8)
axes[0].set_title("eval reward std (100 ep)")
for ax, t in zip(axes[1:], ("mean speed", "mean |accel|", "mean |Δ target speed|")): ax.set_title(t)
for ax in axes: ax.grid(alpha=.3); ax.set_xlabel("steps")
fig.tight_layout(); fig.savefig(OUT / "eval_detail.png", dpi=130); plt.close(fig)

# training-time chatter / saturation
for g in list(GROUPS):
    v = []
    for s, p in GROUPS[g].items():
        e = pd.concat([pd.read_csv(x / "episodes.csv") for x in p]); e = e[e.timesteps > e.timesteps.max() - 100000]
        v.append((e.mean_abs_du.mean(), e.saturation.mean(), e.mean_speed.mean()))
    print(g, "last-100k train: mean|du| %.3f sat %.3f speed %.2f" % tuple(np.mean(v, 0)))
