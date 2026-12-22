"""Optional dangerous-proximity penalty, pure and simulator-independent.

For ego ``e`` and every other vehicle ``i`` (world-frame centres ``p`` [m] and velocity vectors ``v`` [m/s])::

    r_i       = p_i - p_e
    D_i       = |r_i|                                   centre distance, used ONLY for the direction
    u_i       = r_i / D_i                               (only if D_i > EPSILON)
    closing_i = max(0, (v_e - v_i) . u_i)               > 0 <=> the centres approach each other
    d_i       = max(0, surface_clearance(ego, i))       gap between the oriented vehicle rectangles [m]
    P_i       = -weight * (closing_i / reference_speed_mps)**2 * exp(-d_i / decay_distance_m)
    P         = min_i P_i  (most negative single penalty, not a sum), 0 without valid other vehicles

The projection is onto the instantaneous centre-to-centre line, not onto the ego heading. Coincident centres
(D_i <= EPSILON) have no defined direction: closing_i is set to 0 (the collision reward handles overlap). Vehicles with
non-finite position, velocity, heading or size are skipped. Overlapping footprints give d_i = 0.
The penalty is per policy step; no time-step scaling is applied.
"""
import math
from dataclasses import dataclass

EPSILON = 1e-9


@dataclass(frozen=True)
class ProximityConfig:
    enabled: bool = False
    weight: float = 0.1                   # >= 0, reward units per policy step at closing = v_ref and d = 0
    reference_speed_mps: float = 5.0      # > 0, [m/s]
    decay_distance_m: float = 5.0         # > 0, [m] surface clearance at which the penalty falls to 1/e

    def __post_init__(self):
        if not (math.isfinite(self.weight) and self.weight >= 0):
            raise ValueError(f"proximity weight must be finite and >= 0, got {self.weight}")
        if not (math.isfinite(self.reference_speed_mps) and self.reference_speed_mps > 0):
            raise ValueError(f"reference_speed_mps must be > 0, got {self.reference_speed_mps}")
        if not (math.isfinite(self.decay_distance_m) and self.decay_distance_m > 0):
            raise ValueError(f"decay_distance_m must be > 0, got {self.decay_distance_m}")

    @classmethod
    def from_dict(cls, d) -> "ProximityConfig":
        d = d or {}
        return cls(**{k: d[k] for k in ("enabled", "weight", "reference_speed_mps", "decay_distance_m") if k in d})

    @property
    def active(self) -> bool:
        return bool(self.enabled) and self.weight > 0


@dataclass(frozen=True)
class ProximityVehicleSnapshot:
    """Immutable world-frame kinematics and footprint of one vehicle."""
    position: tuple   # (x, y) centre [m]
    velocity: tuple   # (vx, vy) [m/s]
    heading: float    # [rad]
    length: float     # [m]
    width: float      # [m]


@dataclass(frozen=True)
class ProximitySnapshot:
    ego: ProximityVehicleSnapshot
    others: tuple = ()


def _valid(v: ProximityVehicleSnapshot) -> bool:
    vals = (*v.position, *v.velocity, v.heading, v.length, v.width)
    return len(v.position) == 2 and len(v.velocity) == 2 and all(math.isfinite(x) for x in vals) \
        and v.length > 0 and v.width > 0


def footprint(v: ProximityVehicleSnapshot) -> list:
    """Corners of the oriented rectangle, counter-clockwise."""
    c, s = math.cos(v.heading), math.sin(v.heading)
    hl, hw = v.length / 2, v.width / 2
    return [(v.position[0] + c * a - s * b, v.position[1] + s * a + c * b)
            for a, b in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))]


def _point_segment_distance(p, a, b) -> float:
    abx, aby = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / (abx * abx + aby * aby)
    t = min(1.0, max(0.0, t))
    return math.hypot(p[0] - (a[0] + t * abx), p[1] - (a[1] + t * aby))


def _overlap(pa, pb) -> bool:
    """Separating-axis test for two convex polygons (touching counts as overlap)."""
    for poly in (pa, pb):
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            nx, ny = a[1] - b[1], b[0] - a[0]
            pa_proj = [nx * p[0] + ny * p[1] for p in pa]
            pb_proj = [nx * p[0] + ny * p[1] for p in pb]
            if max(pa_proj) < min(pb_proj) or max(pb_proj) < min(pa_proj):
                return False
    return True


def surface_clearance(a: ProximityVehicleSnapshot, b: ProximityVehicleSnapshot) -> float:
    """Shortest distance between the two oriented rectangles [m]; 0 if they touch or overlap."""
    pa, pb = footprint(a), footprint(b)
    if _overlap(pa, pb):
        return 0.0
    best = math.inf
    for src, dst in ((pa, pb), (pb, pa)):
        for p in src:
            for i in range(4):
                best = min(best, _point_segment_distance(p, dst[i], dst[(i + 1) % 4]))
    return best


def closing_speed(ego: ProximityVehicleSnapshot, other: ProximityVehicleSnapshot) -> float:
    """Rate [m/s] at which the centre distance shrinks, >= 0 (0 if separating, static or coincident)."""
    rx, ry = other.position[0] - ego.position[0], other.position[1] - ego.position[1]
    dist = math.hypot(rx, ry)
    if dist <= EPSILON:
        return 0.0
    rel = (ego.velocity[0] - other.velocity[0], ego.velocity[1] - other.velocity[1])
    return max(0.0, (rel[0] * rx + rel[1] * ry) / dist)


def pair_penalty(closing: float, clearance: float, cfg: ProximityConfig) -> float:
    """``-weight * (closing / v_ref)**2 * exp(-clearance / d0)``; clearance is clipped at 0 from below."""
    return -cfg.weight * (closing / cfg.reference_speed_mps) ** 2 * math.exp(-max(0.0, clearance) / cfg.decay_distance_m)


def proximity_penalty(snapshot, cfg: ProximityConfig) -> float:
    """Most negative per-vehicle penalty (<= 0); exactly 0.0 when disabled, no snapshot or no valid vehicles."""
    if snapshot is None or not cfg.active or not _valid(snapshot.ego):
        return 0.0
    worst = 0.0
    for other in snapshot.others:
        if not _valid(other):
            continue
        worst = min(worst, pair_penalty(closing_speed(snapshot.ego, other),
                                        surface_clearance(snapshot.ego, other), cfg))
    return worst + 0.0  # no negative zero
