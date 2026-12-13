"""Sparse capture tests use known trajectories with a branched kinematic tree."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from projects.motionrig.capture_fit import fit_capture, pivot_step, rotation_basis, surface_markers
from projects.motionrig.eval_video_fit import _surface
from projects.motionrig.skin_guard import constrained_skin, repair_influences
from projects.motionrig.video_fit import Animation


def branch():
    rng = np.random.default_rng(13)
    parents = np.array([-1, 0, 0, 1, 2])
    pivots = np.array([[0, 0, 0.5], [-0.3, 0, 0.42], [0.3, 0, 0.42], [-0.4, 0, 0.2], [0.4, 0, 0.2]])
    nearest = np.repeat(np.arange(5), 18)
    vertices = pivots[nearest] + rng.normal(0, 0.075, (len(nearest), 3))
    indices = np.column_stack([nearest, np.maximum(parents[nearest], 0)])
    weights = np.tile([0.91, 0.09], (len(vertices), 1))
    weights[:18] = [1, 0]
    rotations = Rotation.from_rotvec(rng.normal(0, 0.33, (30, 3))).as_matrix().reshape(6, 5, 3, 3)
    roots = pivots[0] + rng.normal(0, 0.05, (6, 3))
    pose = Animation(pivots, indices, weights, rotations, roots)
    return vertices, parents, pose


def test_rotation_basis_matches_lbs_and_rigid_motion():
    vertices, parents, pose = branch()
    reference = _surface(vertices, parents, pose)
    basis = rotation_basis(vertices, pose, parents)
    np.testing.assert_allclose(
        np.einsum("fjik,mjk->fmi", pose.rotations, basis) + pose.roots[:, None], reference, atol=1e-12,
    )
    markers = surface_markers(vertices, 40)
    init = replace(pose, rotations=None, roots=None)
    fit = fit_capture(vertices, parents, init, markers, reference[:, markers], bend=0, steps=14)
    np.testing.assert_allclose(np.linalg.det(fit.rotations), 1, atol=1e-10)
    np.testing.assert_allclose(_surface(vertices, parents, fit), reference, atol=1e-6)
    np.testing.assert_array_equal(fit.pivots, pose.pivots)
    np.testing.assert_array_equal(fit.weights, pose.weights)
    with pytest.raises(ValueError, match="distinct"):
        surface_markers(vertices, len(vertices) + 1)
    with pytest.raises(ValueError, match="synchronized"):
        fit_capture(vertices, parents, pose, markers, reference[:, markers[:-1]])


def test_pivot_step_recovers_a_shared_bind_error():
    vertices, parents, pose = branch()
    target = _surface(vertices, parents, pose)
    offset = pose.pivots.copy()
    offset[2] += [0.01, -0.01, 0.014]
    moved = replace(pose, pivots=offset)
    idx = surface_markers(vertices, 36)
    result = pivot_step(vertices, parents, moved, idx, target[:, idx], offset, stiffness=1e-7)
    np.testing.assert_allclose(result.pivots, pose.pivots, atol=1e-6)
    np.testing.assert_array_equal(result.weights, moved.weights)


def test_remote_influence_must_diverge_before_removal():
    vertices, parents, pose = branch()
    vertices[-1] = pose.pivots[4]
    pose.indices[-1] = [4, 3]
    pose.weights[-1] = [0.6, 0.4]
    frozen = replace(pose, rotations=np.tile(np.eye(3), (6, 5, 1, 1)))
    np.testing.assert_allclose(repair_influences(vertices, parents, frozen).weights[-1], [0.6, 0.4])
    np.testing.assert_allclose(repair_influences(vertices, parents, pose).weights[-1], [1, 0])
    np.testing.assert_allclose(repair_influences(vertices, parents, frozen, use_motion=False).weights[-1], [1, 0])


def test_weight_refinement_obeys_the_per_vertex_displacement_bound():
    vertices, parents, pose = branch()
    faces = np.arange(len(vertices)).reshape(-1, 3)
    result = constrained_skin(vertices, faces, parents, pose, device="cpu", steps=6, radius=0.001)
    motion = _surface(vertices, parents, result) - _surface(vertices, parents, pose)
    assert np.linalg.norm(motion, axis=-1).max() <= 0.001 * np.ptp(vertices[:, 2]) + 1e-7
    assert not np.allclose(result.weights, pose.weights)
    np.testing.assert_allclose(result.weights.sum(1), 1)
    np.testing.assert_array_equal(result.indices, pose.indices)
