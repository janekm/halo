"""Regression for a sharp weight island that pulls a triangle out of a bending limb."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from projects.motionrig.eval_video_fit import _surface
from projects.motionrig.export_glb import _compute_vertex_normals
from projects.motionrig.skin_smoothing import _limit_jumps, smooth_skin
from projects.motionrig.video_fit import Animation


def test_weight_roundoff_does_not_assign_negative_influence_to_empty_slots():
    weights = np.array([[1.00000012, 0, 0, 0, 0], [0, 1.00000012, 0, 0, 0]])
    _limit_jumps(weights, np.array([[0, 1]]), np.array([0.22]), np.zeros(2, bool), 4)
    assert weights.min() >= 0
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(weights[:, 2:], 0)


def _arm():
    # Two bone segments and a cylindrical sleeve, including an exact UV split.
    theta = np.arange(20) * (2 * np.pi / 20)
    t, z = np.meshgrid(theta, np.linspace(-1.2, 1.2, 25))
    vertices = np.stack([0.22 * np.cos(t), 0.22 * np.sin(t), z], axis=2).reshape(-1, 3)
    a = np.arange(24 * 20)
    b = a // 20 * 20 + (a + 1) % 20
    faces = np.vstack([np.c_[a, b, a + 20], np.c_[a + 20, b, b + 20]])
    rogue = 16 * 20 + 5
    faces[rogue, 0] = len(vertices)
    vertices = np.vstack([vertices, vertices[rogue]])
    parents = np.array([-1, 0, 1])
    pivots = np.array([[0, 0, 1], [0, 0, 0], [0, 0, -1]], dtype=float)
    rotations = np.repeat(np.eye(3)[None, None], 3, axis=1).repeat(3, axis=0)
    rotations[:, 1:] = Rotation.from_euler("x", [[0], [38], [68]], degrees=True).as_matrix()[:, None]
    forearm = np.clip(0.5 - vertices[:, 2] * 2, 0, 1)
    forearm[[rogue, -1]] = 1
    w = np.c_[1 - forearm, forearm, np.zeros((len(vertices), 2))]
    ids = np.tile([0, 1, 0, 0], (len(vertices), 1))
    motion = Animation(pivots, ids, w, rotations, np.tile(pivots[0], (len(rotations), 1)))
    return vertices, faces, parents, motion, rogue


def test_bend_stays_continuous_without_moving_the_rig_or_distant_vertices():
    x, f, parents, m, rogue = _arm()
    original = m.weights.copy()
    fixed = smooth_skin(x, f, parents, m, steps=45)
    np.testing.assert_array_equal(original, m.weights)
    for key in ("pivots", "roots", "rotations"):
        np.testing.assert_array_equal(getattr(fixed, key), getattr(m, key))
    np.testing.assert_array_equal(fixed.weights[rogue], fixed.weights[-1])
    np.testing.assert_array_equal(fixed.weights[x[:, 2] < -0.35], original[x[:, 2] < -0.35])
    assert fixed.weights.min() >= 0
    np.testing.assert_allclose(fixed.weights.sum(1), 1)
    assert fixed.weights[rogue, 1] < 0.25

    # A further bend that the solver didn't see.
    rotation = m.rotations.copy()
    rotation[-1, 1:] = Rotation.from_euler("x", 102, degrees=True).as_matrix()

    def worst(skin):
        posed = _surface(x, parents, replace(skin, rotations=rotation))[-1]
        u, v = f[:, [0, 1, 2]].ravel(), f[:, [1, 2, 0]].ravel()
        return (np.linalg.norm(posed[u] - posed[v], axis=1) / np.linalg.norm(x[u] - x[v], axis=1)).max()

    assert worst(fixed) < 0.5 * worst(m)


def test_lock_on_either_seam_copy_pins_the_physical_point():
    x, f, parents, m, rogue = _arm()
    pins = np.zeros(len(x), dtype=bool)
    pins[-1] = True
    fixed = smooth_skin(x, f, parents, m, locked=pins, steps=12)
    np.testing.assert_array_equal(fixed.weights[[rogue, -1]], m.weights[[rogue, -1]])
    with pytest.raises(ValueError, match="contact mask"):
        smooth_skin(x, f, parents, m, locked=pins[:-1])


def _influences(skin):
    field = np.zeros((len(skin.indices), len(skin.pivots)))
    np.add.at(field, (np.arange(len(field))[:, None], skin.indices), skin.weights)
    return field


def _jumps(skin, faces):
    dense = _influences(skin)
    v, w = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    return 0.5 * np.abs(dense[v] - dense[w]).sum(1)


def test_unused_slots_blend_a_rigid_assignment_even_without_observed_flexion():
    x, f, parents, m, rogue = _arm()
    ids = m.indices.copy()
    ids[[rogue, -1]] = 1
    m = replace(m, indices=ids)
    fixed = smooth_skin(x, f, parents, m, steps=20)
    assert (fixed.weights[rogue] * (fixed.indices[rogue] == 0)).sum() > 0.5
    rotations = np.broadcast_to(np.eye(3), m.rotations.shape).copy()
    neutral = smooth_skin(x, f, parents, replace(m, rotations=rotations))
    assert _jumps(m, f).max() > 0.99
    assert _jumps(neutral, f).max() <= 0.25
    np.testing.assert_array_equal(neutral.rotations, rotations)
    np.testing.assert_allclose(_surface(x, parents, neutral), np.broadcast_to(x, (len(rotations), *x.shape)))
    with pytest.raises(ValueError, match="skin weights"):
        smooth_skin(x, f, parents, replace(m, weights=-m.weights))


def test_sibling_jumps_and_unrelated_coincident_views():
    # The two strips are nearly touching but disconnected. Bone 0 belongs to the rear strip.
    strip = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 1, 0]], dtype=float)
    x = np.vstack([strip, strip + [0, 0, 1e-6]])
    f = np.array([[0, 1, 2], [2, 1, 3], [4, 5, 6], [6, 5, 7]])
    parents = np.array([-1, 0, 0])
    _, _, _, m, _ = _arm()
    ids = np.array([[1], [2], [1], [2], [0], [0], [0], [0]])
    m = replace(m, indices=ids, weights=np.ones((len(x), 1)), rotations=np.tile(np.eye(3), (3, 3, 1, 1)))
    solved = smooth_skin(x, f, parents, m, steps=12)
    assert _jumps(solved, f).max() <= 0.25
    np.testing.assert_array_equal(_influences(solved)[:, 0], [0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_allclose(solved.weights.sum(1), 1, atol=1e-7)
    assert solved.weights.min() >= 0 and solved.weights.shape[1] <= 4


def test_already_smooth_skin_and_pinned_seam_contract():
    x, f, parents, m, rogue = _arm()
    uniform = replace(m, weights=np.tile([0.7, 0.3, 0.0, 0.0], (len(x), 1)))
    untouched = smooth_skin(x, f, parents, uniform, steps=2)
    np.testing.assert_array_equal(untouched.weights, uniform.weights)
    np.testing.assert_array_equal(untouched.indices, uniform.indices)
    pins = np.zeros(len(x), dtype=bool)
    pins[-1] = True
    uniform.weights[-1, :2] = [0.62, 0.38]
    fixed = smooth_skin(x, f, parents, uniform, steps=4, locked=pins)
    np.testing.assert_array_equal(fixed.weights[rogue], uniform.weights[-1])
    pins[rogue] = True
    with pytest.raises(ValueError, match="Conflicting"):
        smooth_skin(x, f, parents, uniform, locked=pins)
    with pytest.warns(RuntimeWarning, match="jumps remain"):
        blocked = smooth_skin(x, f, parents, m, locked=np.ones(len(x), bool))
    np.testing.assert_array_equal(blocked.weights, m.weights)


def test_export_shades_both_copies_of_a_texture_seam_together():
    x, f, _, _, rogue = _arm()
    split = _compute_vertex_normals(x, f)
    shared = _compute_vertex_normals(x, f, shared=True)
    assert not np.allclose(split[rogue], split[-1])
    np.testing.assert_array_equal(shared[rogue], shared[-1])
    np.testing.assert_allclose(np.linalg.norm(shared, axis=-1), 1, atol=1e-6)
