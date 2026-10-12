#!/usr/bin/env python3
"""
Debug visualization of the intersection road network.

Generates an interactive Plotly HTML file (works over SSH — no display needed).
Loads env config from default_config.json (same config used by train.py).

Shows:
  - Lane edges (left/right boundaries) as solid lines
  - Lane center lines as dashed colored lines
  - Direction arrows along each lane
  - Lane graph node labels (o0-o3, ir0-ir3, il0-il3)
  - Route labels on each lane segment (from→to)

Usage (run from experiments/10_configurable_intersection/):
    python src/show_intersection.py                    # → intersection_debug.html
    python src/show_intersection.py -o my_debug.html
    python src/show_intersection.py --config other_config.json
"""

import argparse
import json
import os
import sys
import tempfile

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import gymnasium as gym

# Ensure src package is importable when run from the experiment directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(SCRIPT_DIR)
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

import src  # noqa: E402, F401 — triggers gym.register for custom envs

from rl_agents.agents.common.factory import load_environment  # noqa: E402


# ── Colour scheme ────────────────────────────────────────────────────────
EDGE_COLOR = "#555555"
CENTER_COLORS = {
    "incoming":    "#2196F3",  # blue
    "exit":        "#4CAF50",  # green
    "right turn":  "#FF9800",  # orange
    "left turn":   "#E91E63",  # pink
    "straight":    "#9C27B0",  # purple
    "other":       "#888888",
}
NODE_COLOR = "#D32F2F"


def sample_lane(lane, n_points=80):
    """Sample n_points along a lane, returning center, left edge, right edge."""
    s_vals = np.linspace(0, lane.length, n_points)
    w = lane.width_at(0) / 2
    centers = np.array([lane.position(s, 0) for s in s_vals])
    lefts = np.array([lane.position(s, w) for s in s_vals])
    rights = np.array([lane.position(s, -w) for s in s_vals])
    return centers, lefts, rights


def classify_lane(from_node, to_node):
    """Return (color, label) based on lane type."""
    if from_node.startswith("o") and to_node.startswith("ir"):
        return CENTER_COLORS["incoming"], "incoming"
    elif from_node.startswith("il") and to_node.startswith("o"):
        return CENTER_COLORS["exit"], "exit"
    elif from_node.startswith("ir") and to_node.startswith("il"):
        corner_from = int(from_node[-1])
        corner_to = int(to_node[-1])
        diff = (corner_to - corner_from) % 4
        if diff == 3:
            return CENTER_COLORS["right turn"], "right turn"
        elif diff == 1:
            return CENTER_COLORS["left turn"], "left turn"
        elif diff == 2:
            return CENTER_COLORS["straight"], "straight"
    return CENTER_COLORS["other"], "other"


def make_arrow_annotation(pt_from, pt_to, color, size=8):
    """Create a plotly annotation arrow from pt_from toward pt_to."""
    return dict(
        x=pt_to[0], y=pt_to[1],
        ax=pt_from[0], ay=pt_from[1],
        xref="x", yref="y", axref="x", ayref="y",
        showarrow=True,
        arrowhead=2, arrowsize=1.2, arrowwidth=size / 4,
        arrowcolor=color,
    )


def build_figure(network, title_suffix=""):
    """Build a Plotly figure with two panels: full view + junction zoom."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Full View", "Junction Detail (zoom/pan to explore)"],
        horizontal_spacing=0.06,
    )

    graph = network.graph
    node_positions = {}  # name -> list of (x,y)
    legend_shown = set()  # track which legend groups already have showlegend=True
    annotations = []

    for from_node, to_dict in sorted(graph.items()):
        for to_node, lanes in sorted(to_dict.items()):
            for lane_id, lane in enumerate(lanes):
                centers, lefts, rights = sample_lane(lane)
                color, label = classify_lane(from_node, to_node)
                hover = f"{from_node}→{to_node} ({label})<br>len={lane.length:.1f}m"
                show_legend = label not in legend_shown
                legend_shown.add(label)

                # ── Draw on both panels ──
                for col in [1, 2]:
                    # Lane edges (left + right)
                    for edge, side in [(lefts, "left"), (rights, "right")]:
                        fig.add_trace(go.Scatter(
                            x=edge[:, 0], y=edge[:, 1],
                            mode="lines",
                            line=dict(color=EDGE_COLOR, width=1.5),
                            hoverinfo="skip",
                            showlegend=False,
                            legendgroup="edges",
                        ), row=1, col=col)

                    # Center line (dashed)
                    fig.add_trace(go.Scatter(
                        x=centers[:, 0], y=centers[:, 1],
                        mode="lines",
                        line=dict(color=color, width=2.5, dash="dash"),
                        name=label,
                        legendgroup=label,
                        showlegend=(show_legend and col == 1),
                        hovertext=hover,
                        hoverinfo="text",
                    ), row=1, col=col)

                    # Direction arrow at midpoint
                    mid = len(centers) // 2
                    ann = make_arrow_annotation(
                        centers[mid - 2], centers[mid + 2], color, size=10
                    )
                    # Offset annotation xref/yref for col 2
                    if col == 2:
                        ann["xref"] = "x2"
                        ann["yref"] = "y2"
                        ann["axref"] = "x2"
                        ann["ayref"] = "y2"
                    annotations.append(ann)

                    # Lane label at 1/3 point (only on zoomed panel)
                    if col == 2:
                        lp = centers[len(centers) // 3]
                        fig.add_trace(go.Scatter(
                            x=[lp[0]], y=[lp[1]],
                            mode="text",
                            text=[f"{from_node}→{to_node}"],
                            textfont=dict(size=9, color=color),
                            textposition="top center",
                            hoverinfo="skip",
                            showlegend=False,
                        ), row=1, col=col)

                # Collect node positions
                node_positions.setdefault(from_node, []).append(centers[0])
                node_positions.setdefault(to_node, []).append(centers[-1])

    # ── Draw nodes on both panels ──
    for name, positions in sorted(node_positions.items()):
        pos = np.mean(positions, axis=0)
        for col in [1, 2]:
            fig.add_trace(go.Scatter(
                x=[pos[0]], y=[pos[1]],
                mode="markers+text",
                marker=dict(size=10, color=NODE_COLOR, symbol="circle"),
                text=[name],
                textfont=dict(size=10, color=NODE_COLOR),
                textposition="top right",
                hovertext=f"node: {name}<br>({pos[0]:.1f}, {pos[1]:.1f})",
                hoverinfo="text",
                showlegend=False,
            ), row=1, col=col)

    # ── Layout ──
    fig.update_layout(
        title=dict(
            text=(f"Intersection Road Network Debug{title_suffix}<br>"
                  "<sub>solid=lane edges | dashed=center lines | "
                  "arrows=travel direction | red dots=graph nodes</sub>"),
            x=0.5,
        ),
        annotations=annotations,
        height=700,
        width=1500,
        template="plotly_white",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="center", x=0.5, font=dict(size=12),
        ),
    )

    # Full view — equal aspect, auto range
    fig.update_xaxes(title_text="x [m]", scaleanchor="y", scaleratio=1, row=1, col=1)
    fig.update_yaxes(title_text="y [m]", row=1, col=1)

    # Zoomed view — equal aspect, restricted to junction
    fig.update_xaxes(title_text="x [m]", range=[-25, 25],
                     scaleanchor="y2", scaleratio=1, row=1, col=2)
    fig.update_yaxes(title_text="y [m]", range=[-25, 25], row=1, col=2)

    return fig


def print_graph_summary(network):
    """Print a textual summary of the road graph."""
    print("Road network graph:")
    for from_node in sorted(network.graph):
        for to_node in sorted(network.graph[from_node]):
            n_lanes = len(network.graph[from_node][to_node])
            lane = network.graph[from_node][to_node][0]
            ltype = type(lane).__name__
            print(f"  {from_node} → {to_node}  ({n_lanes} lane(s), {ltype}, "
                  f"len={lane.length:.1f}m)")

    print("\nPossible routes (entry → exit):")
    for corner in range(4):
        entry = f"o{corner}"
        ir = f"ir{corner}"
        for to_node in sorted(network.graph.get(ir, {})):
            il_node = to_node
            exits = list(network.graph.get(il_node, {}).keys())
            _, label = classify_lane(ir, il_node)
            for ex in exits:
                print(f"  {entry} → {ir} → {il_node} → {ex}  ({label})")


def make_env_from_config(env_config):
    """Create environment from env config dict (same method as train.py)."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, dir=EXP_DIR
    ) as f:
        json.dump(env_config, f)
        tmp_path = f.name
    try:
        env = load_environment(tmp_path)
    finally:
        os.unlink(tmp_path)
    return env


def main():
    parser = argparse.ArgumentParser(description="Visualize intersection road network")
    parser.add_argument("-o", "--output", type=str, default="intersection_debug.html",
                        help="Output HTML file (default: intersection_debug.html)")
    parser.add_argument("--config", type=str, default=None,
                        help="Config JSON file (default: default_config.json in experiment dir)")
    args = parser.parse_args()

    # Load config (same as train.py)
    config_path = args.config or os.path.join(EXP_DIR, "default_config.json")
    with open(config_path) as f:
        config = json.load(f)
    env_config = config["env"]
    env_id = env_config.get("id", "unknown")

    print(f"Loading env from config: {config_path}")
    print(f"  env id: {env_id}")
    print(f"  intersection_angles: {env_config.get('intersection_angles', 'default [0,90,180,270]')}")
    print()

    # Create env using the same method as train.py
    env = make_env_from_config(env_config)
    env.reset()
    network = env.unwrapped.road.network

    print_graph_summary(network)

    desc = config.get("description", env_id)
    fig = build_figure(network, title_suffix=f"  —  {desc} ({env_id})")
    fig.write_html(args.output)
    print(f"\nSaved to {args.output}")

    env.close()


if __name__ == "__main__":
    main()
