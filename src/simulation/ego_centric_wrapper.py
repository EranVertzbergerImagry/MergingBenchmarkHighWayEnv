"""Ego-centric observation wrapper.

Rotates all observations into the ego vehicle's heading frame so the policy is heading-invariant, and
injects the ego's destination direction (cos_d, sin_d) into row 0. Other vehicles keep cos_d = sin_d = 0
(``observe_intentions`` is false, so only the ego knows its own destination).

Expected feature order (9 features):
  [presence, x, y, vx, vy, cos_h, sin_h, cos_d, sin_d]
   0         1  2  3   4   5      6      7      8

After the transform the ego row reads x = y = 0, cos_h = 1, sin_h = 0, vx = forward speed.
The transform runs after highway-env's normalisation and does not re-clip, so values may leave [-1, 1].
"""
import gymnasium as gym


class EgoCentricWrapper(gym.ObservationWrapper):

    PRESENCE = 0
    X, Y = 1, 2
    VX, VY = 3, 4
    COS_H, SIN_H = 5, 6
    COS_D, SIN_D = 7, 8

    def observation(self, obs):
        obs = obs.copy()
        dest_dir = self.env.unwrapped.vehicle.destination_direction
        obs[0, self.COS_D] = dest_dir[0]
        obs[0, self.SIN_D] = dest_dir[1]

        c, s = obs[0, self.COS_H], obs[0, self.SIN_H]
        present = obs[:, self.PRESENCE] >= 0.5
        rows = obs[present]
        rows[:, self.X] -= obs[0, self.X]  # translate positions to the ego origin
        rows[:, self.Y] -= obs[0, self.Y]
        # Rotate every 2-D quantity by -ego_heading (velocities are not made relative: ego needs its speed)
        for a, b in ((self.X, self.Y), (self.VX, self.VY), (self.COS_H, self.SIN_H), (self.COS_D, self.SIN_D)):
            u, v = rows[:, a].copy(), rows[:, b].copy()
            rows[:, a] = c * u + s * v
            rows[:, b] = -s * u + c * v
        obs[present] = rows
        return obs
