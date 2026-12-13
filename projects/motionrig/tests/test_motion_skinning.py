"""Check that fixed-rig skin fitting transfers across motions."""

import numpy as np

from projects.motionrig.kinematics import skin_vertices_lbs
from projects.motionrig.motion_skinning import bind_translations, fit_bind_pivots, fit_skin_weights


def test_skin_fits_correspondence_and_transfers_to_held_out_frame():
    vertices = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    indices = np.array([[0, 1], [0, 1]])
    initial = np.full((2, 2), 0.5)
    expected = np.array([[0.75, 0.25], [0.1, 0.9]])
    rotations = np.tile(np.eye(3), (2, 2, 1, 1))
    translations = np.array([[[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]], [[1.0, 2.0, 0.0], [2.0, 0.0, 1.0]]])
    target = skin_vertices_lbs(vertices, indices, expected, rotations[0], translations[0])
    fitted = fit_skin_weights(vertices, indices, initial, rotations[:1], translations[:1], target[None], prior=0)
    np.testing.assert_allclose(fitted, expected, atol=1e-7)
    assert np.all(fitted >= 0)
    np.testing.assert_allclose(fitted.sum(axis=1), 1)
    held_out = skin_vertices_lbs(vertices, indices, expected, rotations[1], translations[1])
    np.testing.assert_allclose(
        skin_vertices_lbs(vertices, indices, fitted, rotations[1], translations[1]),
        held_out,
        atol=1e-7,
    )


def test_unobservable_weights_stay_at_prior():
    vertices = np.array([[1.0, 0.0, 0.0]])
    initial = np.array([[0.15, 0.85]])
    fitted = fit_skin_weights(
        vertices,
        np.array([[0, 1]]),
        initial,
        np.tile(np.eye(3), (1, 2, 1, 1)),
        np.zeros((1, 2, 3)),
        vertices[None],
    )
    np.testing.assert_allclose(fitted, initial)


def test_fixed_rotations_recover_a_shifted_pivot():
    vertices = np.array([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0]])
    parents = np.array([-1, 0])
    pivots = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    shifted = pivots + [[0.0, 0.0, 0.0], [0.3, -0.2, 0.1]]
    rotations = np.array(
        [
            [np.eye(3), [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]],
            [np.eye(3), [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]],
        ]
    )
    root = np.zeros((2, 3))
    indices = np.ones((2, 1), dtype=int)
    weights = np.ones((2, 1))
    target = np.stack(
        [
            skin_vertices_lbs(vertices, indices, weights, r, t)
            for r, t in zip(rotations, bind_translations(pivots, parents, rotations, root), strict=True)
        ]
    )
    fitted = fit_bind_pivots(
        vertices, indices, weights, shifted, parents, rotations, root, target, max_shift=1, prior=0
    )
    np.testing.assert_allclose(fitted, pivots, atol=1e-7)
