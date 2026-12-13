"""Camera handedness, no hidden channels, movement and tie ordering."""

import numpy as np
import pytest

from projects.motionrig.eval_video_fit import _surface
from projects.motionrig.film_transfer import interpolate
from projects.motionrig.pivot_fit import center_projection, marginal_step
from projects.motionrig.rignet_stereo import conditions, probes
from projects.motionrig.tests.test_capture_fit import branch
from projects.motionrig.view_tracks import decode, render
from projects.motionrig.visible_fit import fit_visible


def test_stereo_tracks_find_translation_and_front_hides_side():
    # Two faces meet at a vertical edge. Both cameras can see that edge.
    z = np.linspace(-1, 1, 10)
    x = np.vstack([np.column_stack([z * 0 + a, z * 0 + b, z]) for a, b in [(0, 0), (1, 0), (0, -1)]])
    f = np.array([[i, i + offset, i + k] for offset in (10, 20) for i in range(9) for k in (1, offset + 1)])
    # Add the complementary halves from the other diagonal.
    f[1::2, 1] = f[1::2, 0] + 1
    markers = np.arange(1, 9)
    translation = np.array([[0., 0., 0.], [.14, -.17, .05]])
    motion = x + translation[:, None]
    panels = render(x, f, motion)
    observed, quality = decode(x, markers, panels)
    assert (quality > .1).all()
    np.testing.assert_allclose(observed, motion[:, markers], atol=.018)
    variants = dict(conditions(x, markers, panels))
    assert not variants["front"][1][:, :, 1].any()
    panels[1] = 255
    changed = dict(conditions(x, markers, panels))
    for before, after in zip(variants["front"], changed["front"], strict=True):
        np.testing.assert_array_equal(before, after)


def test_per_axis_centering_ignores_zero_confidence():
    x = np.random.default_rng(2).normal(size=(4, 11, 3, 15))
    q = np.random.default_rng(3).uniform(0., 1., x.shape[:3])
    q[:, :, 1] = 0.
    q[:, 4, 2] = 0.
    centered = center_projection(x, q).reshape(x.shape)
    np.testing.assert_allclose((centered * np.sqrt(q)[..., None]).sum(axis=1), 0., atol=1e-12)
    assert not centered[q == 0].any()


def test_partial_solve_ignores_imputed_observations():
    x, parents, rig = branch()
    m, query = probes(x)
    assert not np.intersect1d(m, query).size
    truth = _surface(x, parents, rig)
    q = (np.random.default_rng(2).random(truth[:, m].shape) > .18).astype(float)
    q[:, 0, :] = 0
    tracks = truth[:, m]
    bad = np.where(q == 0, 999., tracks)
    first = fit_visible(x, parents, rig, m, tracks, q)
    other = fit_visible(x, parents, rig, m, bad, q)
    np.testing.assert_allclose(_surface(x, parents, first), _surface(x, parents, other), atol=1e-10)
    assert np.linalg.norm(_surface(x, parents, first) - truth) / np.linalg.norm(truth - x) < .06
    np.testing.assert_allclose(np.linalg.det(first.rotations), 1, atol=1.e-12)
    move = marginal_step(x, parents, first, m, tracks, rig.pivots, confidence=q)
    same = marginal_step(x, parents, first, m, bad, rig.pivots, confidence=q)
    np.testing.assert_allclose(move.pivots, same.pivots, atol=1.e-10)
    with pytest.raises(ValueError, match="confidence"):
        fit_visible(x, parents, rig, m, tracks, -q)


@pytest.mark.parametrize("cubic", [False, True])
def test_resampling_preserves_local_keys_and_parent_space_offsets(cubic):
    _, parents, rig = branch()
    shifts = np.random.default_rng(3).normal(size=rig.rotations.shape[:2] + (3,))
    keys = np.array([0, 2, 5, 16, 20, 30])
    result, displaced = interpolate(parents, rig, shifts, keys, cubic=cubic)
    np.testing.assert_allclose(result.roots[keys], rig.roots, atol=1.e-10)
    np.testing.assert_allclose(result.rotations[keys], rig.rotations, atol=1.e-10)
    np.testing.assert_allclose(np.linalg.det(result.rotations), 1., atol=1.e-10)
    np.testing.assert_allclose(displaced[keys], shifts, atol=1.e-10)
    with pytest.raises(ValueError, match="increasing"):
        interpolate(parents, rig, shifts, [0, 8, 8, 12, 18, 30], cubic=cubic)
