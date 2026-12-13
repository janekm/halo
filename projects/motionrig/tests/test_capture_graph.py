"""Active support, shared seam and pose independence checks."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from projects.motionrig.capture_graph import fit_simplex, graph_skin
from projects.motionrig.eval_video_fit import _surface
from projects.motionrig.tests.test_capture_fit import branch
from projects.motionrig.trajectory_skin import simplex, trajectory_skin


def test_constrained_solution_matches_direct_projection():
    # With unit Hessian the regularized least-squares solution is the Euclidean
    # projection of the average of start and target (ridge one).
    target = np.array([[[1.5, .8, -.38], [1., 2., 4.], [-.5, 0., 1.]]])
    basis = np.tile(np.eye(3), (1, 3, 1, 1))
    start = np.array([[.2, .4, .4], [1., 0., 0.], [.7, 0., .3]])
    allow = np.array([[1, 1, 1], [1, 1, 0], [0, 1, 0]], bool)
    fit = fit_simplex(basis, target, start, allow, 1.)
    np.testing.assert_allclose(fit, [[.625, .375, 0], [.5, .5, 0], [0, 1., 0]])
    direct = simplex(torch.tensor(.5 * (start + target[0])), torch.tensor(allow))
    np.testing.assert_allclose(direct, fit)
    with pytest.raises(ValueError):
        fit_simplex(basis, target, start, allow & False, 1.)


def test_shared_zero_gap_and_no_motion_mutation():
    x, p, a = branch()
    same = np.r_[np.arange(len(x)), 0, 20, 37]
    v = x[same]
    f = np.arange(len(v)).reshape(-1, 3)
    a = replace(a, indices=a.indices[same], weights=a.weights[same])
    m = np.arange(0, len(x), 2)
    track = _surface(v, p, a)[:, m]
    for skin in (
        graph_skin(v, f, p, a, m, track), trajectory_skin(v, f, p, a, steps=4, device="cpu", fit_pivots=False)
    ):
        np.testing.assert_array_equal(skin.pivots, a.pivots)
        np.testing.assert_array_equal(skin.roots, a.roots)
        np.testing.assert_array_equal(skin.rotations, a.rotations)
        assert (skin.weights >= 0).all() and skin.weights.shape[1] <= 4
        np.testing.assert_allclose(skin.weights.sum(axis=1), 1., atol=1e-6)
        y = _surface(v, p, skin)
        np.testing.assert_allclose(y[:, -3:], y[:, [0, 20, 37]], atol=1e-6)
    with pytest.raises(ValueError):
        graph_skin(v, f, p, a, np.r_[m, len(x)], np.concatenate([track, track[:, :1]], axis=1))
