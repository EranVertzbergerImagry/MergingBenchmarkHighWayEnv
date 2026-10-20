"""EgoCentricWrapper: golden input/output pairs (covers C13 vectorisation) and geometric invariants."""
import numpy as np
import pytest

import helpers as H

X, Y, VX, VY, CH, SH, CD, SD = range(1, 9)


def transform(impl, obs, dest):
    env = H.DummyEnv()
    env.vehicle.destination_direction = np.asarray(dest)
    return impl.wrap_ego_centric(env).observation(obs)


def test_matches_legacy_golden_pairs(impl):
    golden = H.load_npz("wrapper_pairs.npz")
    for obs, dest, want in zip(golden["obs"], golden["dest"], golden["out"]):
        np.testing.assert_allclose(transform(impl, obs, dest), want, atol=1e-6)


def test_input_not_modified(impl):
    obs, dest = H.random_observations(1, seed=1)
    before = obs[0].copy()
    transform(impl, obs[0], dest[0])
    np.testing.assert_array_equal(obs[0], before)


def test_ego_row_is_canonical_and_absent_rows_untouched(impl):
    obs, dest = H.random_observations(50, seed=2)
    for o, d in zip(obs, dest):
        out = transform(impl, o, d)
        np.testing.assert_allclose(out[0, [X, Y, CH, SH]], [0, 0, 1, 0], atol=1e-6)
        absent = o[:, 0] < 0.5
        np.testing.assert_array_equal(out[absent], o[absent])


def rotate_scene(obs, dest, theta, shift):
    """Rotate the whole world by theta and translate it by shift (positions only)."""
    c, s = np.cos(theta), np.sin(theta)
    rot = lambda a, b: (c * a - s * b, s * a + c * b)  # noqa: E731
    out = obs.astype(np.float64).copy()
    present = out[:, 0] >= 0.5
    for a, b in ((X, Y), (VX, VY), (CH, SH), (CD, SD)):
        out[present, a], out[present, b] = rot(out[present, a], out[present, b])
    out[present, X] += shift[0]
    out[present, Y] += shift[1]
    return out.astype(np.float32), np.array(rot(dest[0], dest[1]))


@pytest.mark.parametrize("theta", [0.3, np.pi / 2, -2.0, np.pi])
def test_heading_invariance(impl, theta):
    """The same traffic scene seen from a rotated/translated world gives the same ego-centric observation."""
    obs, dest = H.random_observations(20, seed=3)
    for o, d in zip(obs, dest):
        o2, d2 = rotate_scene(o, d, theta, shift=(0.2, -0.1))
        np.testing.assert_allclose(transform(impl, o2, d2), transform(impl, o, d), atol=1e-5)


def test_relative_distances_preserved(impl):
    obs, dest = H.random_observations(20, seed=4)
    for o, d in zip(obs, dest):
        out = transform(impl, o, d)
        p = o[:, 0] >= 0.5
        before = np.hypot(o[p, X] - o[0, X], o[p, Y] - o[0, Y])
        np.testing.assert_allclose(np.hypot(out[p, X], out[p, Y]), before, atol=1e-5)
