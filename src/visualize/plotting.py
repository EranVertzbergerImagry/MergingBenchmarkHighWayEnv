"""Training-progress plot (Plotly HTML) from ``episodes.csv``."""
import csv
import os

import numpy as np

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


def rolling_mean(data, window):
    """Trailing mean over ``window`` points; returns (x positions 1-based, means)."""
    data = np.asarray(data, dtype=float)
    if len(data) < window:
        return np.arange(1, len(data) + 1), data
    cs = np.insert(np.cumsum(data), 0, 0.0)
    return np.arange(window, len(data) + 1), (cs[window:] - cs[:-window]) / window


def generate_training_plot(episodes_csv, plot_path, description="", window=50, auto_refresh=False):
    """Plot episode reward and length (raw + rolling mean).

    ``auto_refresh`` adds a meta tag that reloads the page every 30 s (used while training runs).
    """
    if not HAS_PLOTLY:
        print("  (plotly not installed: skipping training plot)")
        return
    episodes, rewards, lengths = [], [], []
    try:
        with open(episodes_csv) as f:
            for row in csv.DictReader(f):
                episodes.append(int(row["episode"]))
                rewards.append(float(row["reward"]))
                lengths.append(int(row["length"]))
    except (OSError, KeyError):
        print("  (could not read episodes.csv: skipping training plot)")
        return
    if len(episodes) < 2:
        return

    fig = make_subplots(rows=2, cols=1, shared_xaxes=False, subplot_titles=("Episode Reward", "Episode Length"),
                        vertical_spacing=0.12)
    for row, (name, values, color, fmt) in enumerate(
            [("Reward", rewards, "royalblue", ".2f"), ("Length", lengths, "darkorange", ".1f")], start=1):
        fig.add_trace(go.Scatter(x=episodes, y=values, mode="lines", name=name, opacity=0.3,
                                 line=dict(color=color),
                                 hovertemplate=f"Ep %{{x}}<br>{name}: %{{y}}<extra></extra>"), row=row, col=1)
        rx, rm = rolling_mean(values, window)
        fig.add_trace(go.Scatter(x=rx, y=rm, mode="lines", name=f"{name} (mean {window})",
                                 line=dict(color=color, width=2),
                                 hovertemplate=f"Ep %{{x}}<br>Mean: %{{y:{fmt}}}<extra></extra>"), row=row, col=1)
        fig.update_xaxes(title_text="Episode", row=row, col=1)
        fig.update_yaxes(title_text=name, row=row, col=1)
    fig.update_layout(title=f"rl-agents EgoAttention DQN: {description}", height=700, width=1000,
                      hovermode="x unified")

    os.makedirs(os.path.dirname(os.path.abspath(plot_path)), exist_ok=True)
    html = fig.to_html()
    if auto_refresh:
        html = html.replace("<head>", '<head><meta http-equiv="refresh" content="30">', 1)
    with open(plot_path, "w") as f:
        f.write(html)
    print(f"  Training plot saved to {plot_path}")
