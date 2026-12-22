"""Reward / return-to-go timeline, drawn under the speed plot of the demo's agent panel.

``RewardPanel`` shows, for a finished ``EpisodeVisualizationTrace`` (``reward_trace.py``):
  - each continuous weighted reward component (speed term, proximity penalty if the env has it),
  - the total immediate reward the env returned (grey),
  - ``G_t``, the realized discounted return-to-go (thick purple),
  - collision / arrival as markers on the last step.
Samples sit at the **end** of their transition. Curves are drawn for the whole episode, faded where they are still in
the future of the playback cursor and solid up to it. The y axis is symmetric-log (linear within +-``LINTHRESH``), so a
-5 collision does not flatten the ~0.1 per-step terms; the tick labels are the real values.
``CombinedTimelinePanel`` stacks ``SpeedPanel`` (top) and ``RewardPanel`` (bottom) with one ``TimeAxis``.
"""
import math

import numpy as np

from src.visualize.overlay import SpeedPanel
from src.visualize.reward_trace import PROXIMITY
from src.visualize.timeline import TimeAxis

LINTHRESH = 0.1
TICK_CANDIDATES = (0.05, 0.1, 0.5, 1, 2, 5, 10, 20)
COLORS = {"high_speed_reward": (40, 160, 70), PROXIMITY: (210, 50, 50)}
LABELS = {"high_speed_reward": "speed term", PROXIMITY: "proximity penalty"}
TOTAL, RETURN = (90, 90, 90), (140, 50, 180)
EXTRA_COLORS = [(230, 150, 20), (20, 150, 190), (150, 100, 50)]


def symlog(y, linthresh=LINTHRESH):
    y = np.asarray(y, dtype=float)
    return np.sign(y) * np.log1p(np.abs(y) / linthresh)


def nice_ticks(lo, hi):
    """Real-valued tick positions (incl. 0) inside [lo, hi] for the symlog axis."""
    ticks = [0.0]
    for c in TICK_CANDIDATES:
        ticks += [v for v in (c, -c) if lo <= v <= hi]
    return sorted(ticks)


def series_of(trace):
    """``[(label, color, values, width)]`` of what the panel plots, in drawing order (return last = on top)."""
    series = []
    extra = iter(EXTRA_COLORS)
    for name, values in trace.terms.items():
        series.append((LABELS.get(name, name), COLORS.get(name) or next(extra, (0, 0, 0)), values, 2))
    series.append(("total reward (env)", TOTAL, trace.rewards, 2))
    series.append(("return-to-go G_t", RETURN, trace.returns, 4))
    return series


def y_range(series):
    values = np.concatenate([symlog(v) for _, _, v, _ in series] + [[0.0]]) if series else np.array([0.0])
    lo, hi = float(values.min()), float(values.max())
    pad = 0.08 * max(hi - lo, 0.2)
    return lo - pad, hi + pad


class RewardPanel:
    BG, AXIS, GRID, CURSOR = (255, 255, 255), (40, 40, 40), (225, 225, 225), (120, 120, 120)
    MARGIN = (52, 44)  # top, bottom (px); left / right come from TimeAxis

    def __init__(self, env):
        self.env = env
        self.trace = None  # set before each recorded episode

    @staticmethod
    def _faded(color):
        return tuple(int(255 - 0.35 * (255 - c)) for c in color)

    def draw(self, surface, t_now=None):
        import pygame
        base = self.env.unwrapped
        width, height = surface.get_size()
        top, bottom = self.MARGIN
        axis = TimeAxis(width, float(base.config["duration"]))
        plot_h = height - top - bottom
        font, small = pygame.font.Font(None, 24), pygame.font.Font(None, 19)
        surface.fill(self.BG)
        trace = self.trace
        series = series_of(trace) if trace is not None and len(trace) else []
        y_lo, y_hi = y_range(series)

        def py(v):
            return top + plot_h * (1 - (float(symlog(v)) - y_lo) / (y_hi - y_lo))

        for t in axis.ticks:
            pygame.draw.line(surface, self.GRID, (axis.x(t), top), (axis.x(t), top + plot_h))
            label = small.render(f"{t}", True, self.AXIS)
            surface.blit(label, label.get_rect(center=(axis.x(t), top + plot_h + 12)))
        lo_real = float(np.sign(y_lo) * LINTHRESH * math.expm1(abs(y_lo)))
        hi_real = float(np.sign(y_hi) * LINTHRESH * math.expm1(abs(y_hi)))
        for v in nice_ticks(lo_real, hi_real):
            pygame.draw.line(surface, self.AXIS if v == 0 else self.GRID, (axis.left, py(v)), (axis.left + axis.plot_w, py(v)))
            label = small.render(f"{v:g}", True, self.AXIS)
            surface.blit(label, label.get_rect(midright=(axis.left - 6, py(v))))
        pygame.draw.rect(surface, self.AXIS, (axis.left, top, axis.plot_w, plot_h), 1)
        surface.blit(small.render("time [s]", True, self.AXIS), (axis.left + axis.plot_w // 2 - 25, height - 22))
        ylabel = pygame.transform.rotate(small.render("reward (symlog)", True, self.AXIS), 90)
        surface.blit(ylabel, ylabel.get_rect(center=(14, top + plot_h // 2)))

        if series:
            ts = trace.times
            for label, color, values, w in series:
                points = [(axis.x(t), py(v)) for t, v in zip(ts, values)]
                if len(points) > 1:
                    pygame.draw.lines(surface, self._faded(color), False, points, w)  # whole episode, faded
                if t_now is not None:
                    done = [p for p, t in zip(points, ts) if t <= t_now + 1e-9]
                    if len(done) > 1:
                        pygame.draw.lines(surface, color, False, done, w)  # up to the cursor
                    if done:
                        pygame.draw.circle(surface, color, done[-1], 3)
            if trace.event:
                x, y = axis.x(ts[-1]), py(trace.rewards[-1])
                color = (200, 30, 30) if trace.event == "collision" else (20, 150, 60)
                if trace.event == "collision":
                    pygame.draw.line(surface, color, (x - 6, y - 6), (x + 6, y + 6), 3)
                    pygame.draw.line(surface, color, (x - 6, y + 6), (x + 6, y - 6), 3)
                else:
                    pygame.draw.polygon(surface, color, [(x, y - 8), (x + 7, y), (x, y + 8), (x - 7, y)])
                surface.blit(small.render(trace.event, True, color), (min(x - 40, axis.left + axis.plot_w - 62), y - 22))
        if t_now is not None:
            pygame.draw.line(surface, self.CURSOR, (axis.x(t_now), top), (axis.x(t_now), top + plot_h), 1)

        # legend (two rows) and the current values
        x0, y0 = axis.left, 4
        for i, (label, color, _, _) in enumerate(series):
            x, y = x0 + (i % 3) * 150, y0 + (i // 3) * 16
            pygame.draw.line(surface, color, (x, y + 7), (x + 20, y + 7), 4)
            surface.blit(small.render(label, True, self.AXIS), (x + 25, y))
        if trace is not None and t_now is not None and len(trace):
            k = max(int(np.searchsorted(trace.times, t_now + 1e-9)) - 1, 0)
            note = f"G_t {trace.returns[k]:+.2f}  r {trace.rewards[k]:+.3f}  (gamma {trace.gamma:g}, seed {trace.seed})"
            surface.blit(small.render(note, True, self.AXIS), (axis.left, 36))


class CombinedTimelinePanel:
    """Speed plot on top, reward plot below, one shared time axis and one playback cursor (the simulation time)."""

    SPEED_MARGIN = (70, 24)

    def __init__(self, env):
        self.speed = SpeedPanel(env)
        self.reward = RewardPanel(env)

    def set_trace(self, trace):
        self.reward.trace = trace

    def draw(self, surface):
        import pygame
        width, height = surface.get_size()
        half = height // 2
        surface.fill((255, 255, 255))
        self.speed.draw(surface.subsurface((0, 0, width, half)), margin=self.SPEED_MARGIN, xlabel=False)
        t_now = self.speed.times[-1] if self.speed.times else 0.0
        self.reward.draw(surface.subsurface((0, half, width, height - half)), t_now=t_now)
        pygame.draw.line(surface, (60, 60, 60), (0, half), (width, half), 1)
