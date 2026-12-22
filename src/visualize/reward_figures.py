"""Figures for documentation/REWARDS.MD: ``python -m src.visualize.reward_figures [--out DIR]``.

Uses the pure reward code in ``src/common/rewards`` (default parameters from ``env.json``), so the figures show what
the environment really computes.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.common.rewards.proximity_reward import ProximityConfig, pair_penalty  # noqa: E402

CFG = ProximityConfig(enabled=True)
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "documentation" / "figures"


def fig_vs_clearance(out):
    d = np.linspace(0, 25, 300)
    fig, ax = plt.subplots(figsize=(6, 4))
    for c in (1, 2.5, 5, 7.5, 10):
        ax.plot(d, [pair_penalty(c, x, CFG) for x in d], label=f"closing {c} m/s")
    ax.axvline(CFG.decay_distance_m, color="gray", ls=":", lw=1)
    ax.text(5.4, -0.32, "dotted line: d = d0 = 5 m,\npenalty = 1/e of its value at d = 0", fontsize=8)
    ax.set(xlabel="surface clearance d [m]", ylabel="penalty P per policy step",
           title="Proximity penalty vs. clearance (weight 0.1, v_ref 5, d0 5)")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "proximity_vs_clearance.png", dpi=150)
    plt.close(fig)


def fig_vs_speed(out):
    v = np.linspace(0, 12, 300)
    fig, ax = plt.subplots(figsize=(6, 4))
    for d in (0, 2, 5, 10, 20):
        ax.plot(v, [pair_penalty(x, d, CFG) for x in v], label=f"clearance {d} m")
    ax.set(xlabel="closing speed [m/s]", ylabel="penalty P per policy step",
           title="Proximity penalty vs. closing speed (quadratic)")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "proximity_vs_closing_speed.png", dpi=150)
    plt.close(fig)


def fig_heatmap(out):
    d, v = np.linspace(0, 25, 200), np.linspace(0, 12, 200)
    z = np.array([[pair_penalty(c, x, CFG) for x in d] for c in v])
    fig, ax = plt.subplots(figsize=(6, 4.2))
    im = ax.pcolormesh(d, v, z, shading="auto", cmap="viridis")
    cs = ax.contour(d, v, z, levels=[-0.5, -0.2, -0.1, -0.05, -0.01], colors="w", linewidths=.8)
    ax.clabel(cs, fmt="%.2f", fontsize=7)
    fig.colorbar(im, label="penalty P")
    ax.set(xlabel="surface clearance d [m]", ylabel="closing speed [m/s]", title="Penalty map")
    fig.tight_layout()
    fig.savefig(out / "proximity_heatmap.png", dpi=150)
    plt.close(fig)


def fig_geometry(out):
    """Closing speed is the relative velocity projected on the centre-to-centre line, not on the ego heading."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ego, oth = np.array([0.0, 0.0]), np.array([8.0, 6.0])
    rel = np.array([5.0, 1.0])  # v_e - v_i
    u = (oth - ego) / np.linalg.norm(oth - ego)
    closing = rel @ u
    for c, w in ((ego, "ego"), (oth, "other i")):
        ax.add_patch(plt.Rectangle(c - [2, 1], 4, 2, fc="#cfe3f7" if w == "ego" else "#f7d6cf", ec="k"))
        ax.text(*(c + [0, -2.1]), w, ha="center", fontsize=9)
    ax.plot(*zip(ego, oth), "k--", lw=1)
    ax.text(0.2, 4.3, "r = p_i - p_e,  u = r / |r|", rotation=37, fontsize=8)
    ax.annotate("", ego + rel * 1.0, ego, arrowprops=dict(arrowstyle="->", color="C3", lw=2))
    ax.text(*(ego + rel + [0.2, -0.6]), "v_e - v_i", color="C3", fontsize=9)
    ax.annotate("", ego + u * closing, ego, arrowprops=dict(arrowstyle="->", color="C2", lw=2))
    ax.text(*(ego + u * closing + [-4.6, 0.6]), f"closing = {closing:.1f} m/s", color="C2", fontsize=9)
    ax.plot(*zip(ego + rel, ego + u * closing), color="gray", ls=":")
    ax.set(xlim=(-3, 11), ylim=(-3.5, 9), aspect="equal", title="Closing speed = (v_e - v_i) projected on u")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "proximity_geometry.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig_vs_clearance, fig_vs_speed, fig_heatmap, fig_geometry):
        f(out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
