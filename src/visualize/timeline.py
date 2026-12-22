"""Shared time axis of the stacked demo panels, so speed and reward plots line up pixel for pixel."""
from dataclasses import dataclass

LEFT, RIGHT = 62, 22  # horizontal margins [px], identical for every stacked panel


@dataclass(frozen=True)
class TimeAxis:
    """Maps time to x pixels inside a panel of ``width`` px, with ``t`` in [0, t_max]."""
    width: int
    t_max: float
    left: int = LEFT
    right: int = RIGHT

    @property
    def plot_w(self):
        return self.width - self.left - self.right

    def x(self, t):
        return self.left + self.plot_w * min(max(t, 0.0), self.t_max) / self.t_max

    @property
    def ticks(self):
        return range(int(self.t_max) + 1)
