"""Scene overlays for demos and the live viewer.

- **Attention** (DQN and continuous agents): one line per attention head from the ego to each attended vehicle, width
  and opacity proportional to the weight (ego self-attention is a circle). The attended vehicle of an observation row
  is found by inverting the ``EgoCentricWrapper`` transform (rotate back by the ego heading, add the ego position).
  rl-agents' ``DQNGraphics`` read the rotated, ego-relative x / y as world positions and so matched the wrong
  vehicle most of the time; that drawing is no longer used.
- **Agent panel**
  - DQN: rl-agents' Q-value strips (one per action).
  - Continuous agents: ``SpeedPanel``, a time plot of the commanded reference speed and the ego's actual speed over
    the episode, with the DQN's three discrete target speeds as faint guides. In a recorded demo it is the top half
    of ``CombinedTimelinePanel`` (``reward_panel.py``): the speed plot above a reward / return-to-go plot with the
    same time axis. The live viewer keeps the speed panel alone (future rewards are unknown while driving).

``agent_display(agent, env)`` returns the callback for ``EnvViewer`` (``(agent_surface, sim_surface) -> None``).
"""
import numpy as np
import seaborn as sns
import torch

from src.simulation.ego_centric_wrapper import EgoCentricWrapper as W
from src.visualize.timeline import TimeAxis

MIN_ATTENTION = 0.01


# --- attention ------------------------------------------------------------------------------------------------
def attention_weights(agent, obs):
    """Attention of the ego over the observation rows, shape (heads, vehicles)."""
    if hasattr(agent, "value_net"):  # rl-agents DQN
        x = torch.tensor(np.asarray(obs)[None], dtype=torch.float).to(agent.device)
        with torch.no_grad():
            att = agent.value_net.get_attention_matrix(x)
        return att.squeeze(0).squeeze(1).cpu().numpy()
    return agent.attention(obs).squeeze(1)  # ContinuousAgent: (heads, 1, vehicles)


def observed_world_positions(env, obs):
    """World position of every present observation row (row 0 = ego), inverting the ego-centric transform."""
    base = env.unwrapped
    ego, obs_type = base.vehicle, base.observation_type
    scale = np.array([(obs_type.features_range[f][1] - obs_type.features_range[f][0]) / 2 for f in ("x", "y")])
    c, s = np.cos(ego.heading), np.sin(ego.heading)
    positions = {}
    for i in range(obs.shape[0]):
        if obs[i, W.PRESENCE] < 0.5:
            continue
        rel = np.array([obs[i, W.X], obs[i, W.Y]]) * scale
        positions[i] = ego.position + np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]])
    return positions


def vehicles_attention(env, obs, weights):
    """``{vehicle: weights per head}`` for the vehicles in ``obs``."""
    base = env.unwrapped
    result = {}
    for i, position in observed_world_positions(env, obs).items():
        vehicle = base.vehicle if i == 0 else min(base.road.vehicles,
                                                  key=lambda v: np.linalg.norm(v.position - position))
        result[vehicle] = weights[:, i]
    return result


def draw_attention(sim_surface, env, v_attention):
    import pygame
    ego = env.unwrapped.vehicle
    colors = sns.color_palette("dark")
    heads = len(next(iter(v_attention.values()))) if v_attention else 0
    for head in range(heads):
        layer = pygame.Surface(sim_surface.get_size(), pygame.SRCALPHA)
        for vehicle, weights in v_attention.items():
            w = float(weights[head])
            if w < MIN_ATTENTION:
                continue
            color = (*(np.array(colors[(2 * head) % (len(colors) - 1)]) * 255),
                     float(np.clip(100 + 200 * w, 100, 200)))
            if vehicle is ego:
                pygame.draw.circle(layer, color, sim_surface.vec2pix(ego.position),
                                   max(sim_surface.pix(w * 5 / 2), 1))
            else:
                pygame.draw.line(layer, color, sim_surface.vec2pix(ego.position),
                                 sim_surface.vec2pix(vehicle.position), max(sim_surface.pix(w * 5), 1))
        sim_surface.blit(layer, (0, 0))


# --- continuous agent panel -----------------------------------------------------------------------------------
class SpeedPanel:
    """Time plot of the reference speed (policy output) and the ego's actual speed, one sample per rendered frame."""

    BG, AXIS, GRID, GUIDE = (255, 255, 255), (40, 40, 40), (225, 225, 225), (170, 170, 170)
    REF, ACTUAL, CURSOR = (230, 120, 20), (30, 90, 200), (120, 120, 120)
    MARGIN = (62, 22, 70, 52)  # left, right, top, bottom

    def __init__(self, env):
        self.env = env
        self.times, self.speeds, self.refs = [], [], []

    def sample(self):
        base = self.env.unwrapped
        t = base.steps / base.config["simulation_frequency"]
        if self.times and t < self.times[-1]:  # new episode
            self.times, self.speeds, self.refs = [], [], []
        ref = base.action_type.last_target_speed
        if ref is None or (self.times and t == self.times[-1]):
            return
        self.times.append(t)
        self.speeds.append(float(base.vehicle.speed))
        self.refs.append(float(ref))

    def draw(self, surface, margin=None, xlabel=True):
        """Fill ``surface`` (the whole agent surface, or a sub-surface of it when stacked). ``margin`` overrides
        (top, bottom) only: the left / right margins are the shared ``TimeAxis`` ones."""
        import pygame
        base = self.env.unwrapped
        width, height = surface.get_size()
        left, right, top, bottom = self.MARGIN
        if margin is not None:
            top, bottom = margin
        plot_h = height - top - bottom
        t_max = float(base.config["duration"])
        axis = TimeAxis(width, t_max)
        left, plot_w = axis.left, axis.plot_w
        high = base.action_type.target_speed_range[1]
        v_max = max(high, max(self.speeds, default=0.0)) + 1.0

        def px(t, v):
            return (axis.x(t), top + plot_h * (1 - (v - 0.0) / v_max))

        font, small = pygame.font.Font(None, 24), pygame.font.Font(None, 19)
        surface.fill(self.BG)
        for t in range(int(t_max) + 1):
            pygame.draw.line(surface, self.GRID, px(t, 0), px(t, v_max))
            label = small.render(f"{t}", True, self.AXIS)
            surface.blit(label, label.get_rect(center=(px(t, 0)[0], top + plot_h + 12)))
        for v in range(0, int(v_max) + 1, 2):
            pygame.draw.line(surface, self.GRID, px(0, v), px(t_max, v))
            label = small.render(f"{v}", True, self.AXIS)
            surface.blit(label, label.get_rect(midright=(left - 6, px(0, v)[1])))
        pygame.draw.rect(surface, self.AXIS, (left, top, plot_w, plot_h), 1)
        if xlabel:
            surface.blit(small.render("time [s]", True, self.AXIS), (left + plot_w // 2 - 25, height - 22))
        ylabel = pygame.transform.rotate(small.render("speed [m/s]", True, self.AXIS), 90)
        surface.blit(ylabel, ylabel.get_rect(center=(16, top + plot_h // 2)))

        if len(self.times) > 1:
            ref_points = []
            for i, (t, r) in enumerate(zip(self.times, self.refs)):  # step function: held between decisions
                if i:
                    ref_points.append(px(t, self.refs[i - 1]))
                ref_points.append(px(t, r))
            pygame.draw.lines(surface, self.ACTUAL, False, [px(t, v) for t, v in zip(self.times, self.speeds)], 5)
            pygame.draw.lines(surface, self.REF, False, ref_points, 2)  # on top, so it stays visible
        if self.times:
            t = self.times[-1]
            pygame.draw.line(surface, self.CURSOR, px(t, 0), px(t, v_max), 1)
            u = base.action_type.last_u
            header = f"t {t:4.1f} s   v_ref {self.refs[-1]:4.2f}   v {self.speeds[-1]:4.2f} m/s   u {u:+.2f}"
            surface.blit(font.render(header, True, self.AXIS), (left, 10))
        for i, (name, color) in enumerate((("reference speed (policy)", self.REF), ("actual speed", self.ACTUAL))):
            y = 40
            x = left + i * 250
            pygame.draw.line(surface, color, (x, y + 7), (x + 26, y + 7), 4)
            surface.blit(small.render(name, True, self.AXIS), (x + 32, y))


# --- callback ---------------------------------------------------------------------------------------------------
def agent_display(agent, env, timeline=None):
    """``EnvViewer`` callback: attention on the scene + Q-value strips (DQN) or the speed panel (continuous).

    ``timeline``: a ``CombinedTimelinePanel`` (recorded demos only, continuous agents) that replaces the speed panel
    by speed + reward / return-to-go.
    """
    speed_panel = None if hasattr(agent, "value_net") else (timeline.speed if timeline else SpeedPanel(env))

    def display(agent_surface, sim_surface):
        obs = getattr(agent, "previous_state", None)
        if speed_panel is not None:
            speed_panel.sample()
            if timeline is not None:
                timeline.draw(agent_surface)
            else:
                speed_panel.draw(agent_surface)
        else:
            from rl_agents.agents.deep_q_network.graphics import DQNGraphics
            if obs is not None:
                DQNGraphics.display(agent, agent_surface, sim_surface=None)  # Q-value strips only
        if obs is not None and sim_surface is not None:
            try:
                draw_attention(sim_surface, env, vehicles_attention(env, obs, attention_weights(agent, obs)))
            except (ValueError, AttributeError) as e:
                print(f"  (attention overlay failed: {e})")
    return display
