"""
Configurable Intersection Environment.

Extends FrozenOpponentIntersectionEnv (experiment 9) with a configurable
intersection geometry. Each of the 4 approaches has an independently
configurable angle (in degrees, relative to world x-axis).

The default angles [270, 180, 90, 0] reproduce the original highway-env
intersection (south=270°, west=180°, north=90°, east=0°).

Config key:
    "intersection_angles": [270, 180, 90, 0]

The turn lanes (right, left, straight) are recomputed for the actual
angle between each pair of adjacent approaches, so arbitrary geometries
(e.g., T-intersections, skewed crossroads) are supported.

Registered as "intersection-configurable-v0".
"""
import numpy as np
import gymnasium as gym

from highway_env.road.lane import AbstractLane, StraightLane, CircularLane, LineType
from highway_env.road.road import RoadNetwork
from highway_env.road.regulation import RegulatedRoad

from src.frozen_opponent_env import FrozenOpponentIntersectionEnv


class ConfigurableIntersectionEnv(FrozenOpponentIntersectionEnv):
    """Intersection with configurable approach angles."""

    # Default angles reproduce the original 4-way intersection.
    # Convention: angle is measured counter-clockwise from world +x axis
    # and points *inward* (from the approach toward the intersection center).
    #
    # Original highway-env layout:
    #   corner 0 (south): vehicles approach heading north  → inward angle = 270° (pointing up in sim coords)
    #   corner 1 (west):  vehicles approach heading east   → inward angle = 180°
    #   corner 2 (north): vehicles approach heading south  → inward angle =  90°
    #   corner 3 (east):  vehicles approach heading west   → inward angle =   0°
    #
    # NOTE: highway-env uses a Y-down coordinate system (screen coords),
    # so the original code computes angle = 90 * corner which gives
    # 0°, 90°, 180°, 270° — matching south, west, north, east in Y-down.
    DEFAULT_ANGLES = [0, 90, 180, 270]

    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        config.update({
            "intersection_angles": cls.DEFAULT_ANGLES,
        })
        return config

    def _make_road(self) -> None:
        """Build the intersection road network with configurable approach angles.

        Each approach i has:
          - An incoming straight lane: o{i} → ir{i}
          - A right turn to the next clockwise approach
          - A left turn to the next counter-clockwise approach
          - A straight-through to the opposite approach
          - An exit straight lane: il{i} → o{i}

        Turn lanes use CircularLane with radius and arc angles computed from
        the actual angle between the two connected approaches.
        """
        angles_deg = self.config["intersection_angles"]
        n_approaches = len(angles_deg)
        angles_rad = [np.radians(a) for a in angles_deg]

        lane_width = AbstractLane.DEFAULT_WIDTH  # 4.0
        right_turn_radius = lane_width + 5       # 9.0
        left_turn_radius = right_turn_radius + lane_width  # 13.0
        outer_distance = right_turn_radius + lane_width / 2  # 11.0
        access_length = 100                      # approach road length

        net = RoadNetwork()
        n, c, s = LineType.NONE, LineType.CONTINUOUS, LineType.STRIPED

        # Precompute rotation matrix for each approach
        rotations = []
        for angle in angles_rad:
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rotations.append(np.array([[cos_a, -sin_a], [sin_a, cos_a]]))

        # Determine connectivity:
        # For each approach, find right-turn target, left-turn target, straight target.
        # We sort approaches by angle to determine adjacency.
        # "Right turn" = next approach clockwise (decreasing angle in standard coords,
        # but in Y-down screen coords clockwise = increasing angle).
        #
        # Sort indices by angle to find adjacency order.
        sorted_indices = sorted(range(n_approaches), key=lambda i: angles_rad[i])

        # Build neighbor maps: for corner i, which corner is to its right/left/opposite
        # In highway-env Y-down coords, the original mapping is:
        #   right_turn: corner → (corner - 1) % 4
        #   left_turn:  corner → (corner + 1) % 4
        #   straight:   corner → (corner + 2) % 4
        # This corresponds to sorted order by angle.
        # In sorted order: right = previous, left = next, straight = +2
        rank = [0] * n_approaches  # rank[i] = position of corner i in sorted order
        for pos, idx in enumerate(sorted_indices):
            rank[idx] = pos

        def right_target(corner):
            """Next approach clockwise (previous in angle-sorted order)."""
            r = rank[corner]
            return sorted_indices[(r - 1) % n_approaches]

        def left_target(corner):
            """Next approach counter-clockwise (next in angle-sorted order)."""
            r = rank[corner]
            return sorted_indices[(r + 1) % n_approaches]

        def straight_target(corner):
            """Opposite approach (2 steps in angle-sorted order)."""
            r = rank[corner]
            return sorted_indices[(r + 2) % n_approaches]

        for corner in range(n_approaches):
            angle = angles_rad[corner]
            rot = rotations[corner]
            is_horizontal = corner % 2
            priority = 3 if is_horizontal else 1

            # --- Incoming lane: o{corner} → ir{corner} ---
            start = rot @ np.array([lane_width / 2, access_length + outer_distance])
            end = rot @ np.array([lane_width / 2, outer_distance])
            net.add_lane(
                f"o{corner}", f"ir{corner}",
                StraightLane(start, end, line_types=[s, c],
                             priority=priority, speed_limit=10.0),
            )

            # --- Right turn: ir{corner} → il{right_target} ---
            rt = right_target(corner)
            self._add_right_turn(net, corner, rt, angles_rad, rot,
                                 right_turn_radius, outer_distance, lane_width,
                                 priority, n, c)

            # --- Left turn: ir{corner} → il{left_target} ---
            lt = left_target(corner)
            self._add_left_turn(net, corner, lt, angles_rad, rot,
                                left_turn_radius, outer_distance, lane_width,
                                priority - 1, n)

            # --- Straight through: ir{corner} → il{straight_target} ---
            st = straight_target(corner)
            start = rot @ np.array([lane_width / 2, outer_distance])
            end = rot @ np.array([lane_width / 2, -outer_distance])
            net.add_lane(
                f"ir{corner}", f"il{st}",
                StraightLane(start, end, line_types=[s, n],
                             priority=priority, speed_limit=10.0),
            )

            # --- Exit lane: il{right_target} → o{right_target} ---
            # Each approach's exit is fed by the right-turn of the next approach.
            # We attach the exit lane from il{corner's right_target} here following
            # the original pattern: corner builds the exit for (corner-1)%4.
            exit_corner = right_target(corner)
            exit_rot = rotations[exit_corner]
            exit_start = exit_rot @ np.flip(
                np.array([lane_width / 2, access_length + outer_distance]), axis=0
            )
            exit_end = exit_rot @ np.flip(
                np.array([lane_width / 2, outer_distance]), axis=0
            )
            net.add_lane(
                f"il{exit_corner}", f"o{exit_corner}",
                StraightLane(exit_end, exit_start, line_types=[n, c],
                             priority=priority, speed_limit=10.0),
            )

        road = RegulatedRoad(
            network=net,
            np_random=self.np_random,
            record_history=self.config["show_trajectories"],
        )
        self.road = road

    def _add_right_turn(self, net, from_corner, to_corner, angles_rad, rot,
                        radius, outer_distance, lane_width, priority, n, c):
        """Add a right-turn CircularLane between two approaches.

        The arc connects the inner end of from_corner's incoming lane to the
        exit side of to_corner. The arc angle equals the angle between the
        two approaches.
        """
        from_angle = angles_rad[from_corner]
        to_angle = angles_rad[to_corner]

        # Arc sweep: angle between the two approaches (clockwise)
        # In the original code with 90° spacing, this is always π/2.
        delta = self._clockwise_delta(from_angle, to_angle)

        # Center of the right-turn arc: at the corner of the intersection
        # quadrant between the two approaches
        r_center = rot @ np.array([outer_distance, outer_distance])

        net.add_lane(
            f"ir{from_corner}", f"il{to_corner}",
            CircularLane(
                r_center,
                radius,
                from_angle + np.pi,
                from_angle + np.pi + delta,
                clockwise=True,
                line_types=[n, c],
                priority=priority,
                speed_limit=10.0,
            ),
        )

    def _add_left_turn(self, net, from_corner, to_corner, angles_rad, rot,
                       radius, outer_distance, lane_width, priority, n):
        """Add a left-turn CircularLane between two approaches."""
        from_angle = angles_rad[from_corner]
        to_angle = angles_rad[to_corner]

        # Arc sweep: angle between the two approaches (counter-clockwise)
        delta = self._counter_clockwise_delta(from_angle, to_angle)

        l_center = rot @ np.array([
            -radius + lane_width / 2,
            radius - lane_width / 2,
        ])

        net.add_lane(
            f"ir{from_corner}", f"il{to_corner}",
            CircularLane(
                l_center,
                radius,
                from_angle,
                from_angle - delta,
                clockwise=False,
                line_types=[n, n],
                priority=priority,
                speed_limit=10.0,
            ),
        )

    @staticmethod
    def _clockwise_delta(from_angle, to_angle):
        """Compute the clockwise angular sweep from from_angle to to_angle.

        Returns a positive value in [0, 2π).
        """
        delta = (from_angle - to_angle) % (2 * np.pi)
        if delta < 1e-6:
            delta = 2 * np.pi
        return delta

    @staticmethod
    def _counter_clockwise_delta(from_angle, to_angle):
        """Compute the counter-clockwise angular sweep from from_angle to to_angle.

        Returns a positive value in [0, 2π).
        """
        delta = (to_angle - from_angle) % (2 * np.pi)
        if delta < 1e-6:
            delta = 2 * np.pi
        return delta


gym.register(
    id="intersection-configurable-v0",
    entry_point="src.configurable_intersection:ConfigurableIntersectionEnv",
)
