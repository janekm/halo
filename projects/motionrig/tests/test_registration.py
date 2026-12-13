"""Tests for registration without privileged channels or scoring frames."""

import numpy as np
import pytest
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from projects.motionrig.eval_video_fit import _surface
from projects.motionrig.film_transfer import interpolate
from projects.motionrig.matte_motion import prediction
from projects.motionrig.matte_tracks import render
from projects.motionrig.registration_study import predict
from projects.motionrig.root_registration import closest_sequence, filter_pose, rigid, templates
from projects.motionrig.temporal_registration import coherent_path, image_loss, trajectory_target
from projects.motionrig.video_fit import Animation


def test_rigid_alignment_recovers_large_yaw_and_translation():
    x = np.random.default_rng(7).normal(size=(42, 3)) * [.17, .65, .31]
    faces = ConvexHull(x).simplices
    yaw = [-61, -39, -19, 5, 20, 42, 61, 75, 94]
    rotations = Rotation.from_euler("z", np.asarray(yaw)[:, None], degrees=True).as_matrix()
    center = (x.min(0) + x.max(0)) / 2.
    i = np.arange(len(yaw))
    shift = np.column_stack([.14 * i - .38, -.03 * i, .07 * i])
    y = (x - center) @ rotations.transpose(0, 2, 1) + center + shift[:, None]
    images = render(x, faces, y, size=320, zoom=.55)
    bank = templates(x, faces, zoom=.55)
    result = rigid(x, faces, np.arange(len(x)), images, bank, zoom=.55)
    error = np.linalg.norm(_surface(x, np.array([-1]), result) - y, axis=-1)
    assert error.mean() < .008 * np.ptp(x, axis=0).max()
    with pytest.raises(ValueError, match="rotation dictionary"):
        closest_sequence(bank[0][:0], bank[0])


def test_surface_solver_forbids_missing_times_and_extra_channels():
    x = np.random.default_rng(11).normal(size=(90, 3))
    faces = ConvexHull(x).simplices
    for shape in ((2, 33, 320, 320), (2, 17, 320, 320, 3), (2, 16, 320, 320)):
        images = np.zeros(shape, np.uint8)
        with pytest.raises(ValueError, match="greyscale"):
            prediction(images, x, faces, None, "pis", 33)
        with pytest.raises(ValueError, match="grayscale"):
            predict(x, faces, images, None, None, 33)


def test_blending_preserves_so3_and_samples_on_a_33_frame_clock():
    keys = np.arange(0, 33, 2)
    roots = np.column_stack([keys, np.sin(keys), -keys]).astype(float)
    rotations = Rotation.from_rotvec(np.random.default_rng(3).normal(size=(len(keys), 3))).as_matrix()
    initial = Animation(np.zeros((1, 3)), np.zeros((1, 1), int), np.ones((1, 1)), rotations[:, None], roots)
    smooth = filter_pose(initial)
    np.testing.assert_allclose(np.linalg.det(smooth.rotations), 1., atol=1.e-12)
    np.testing.assert_allclose(smooth.roots[[0, -1]], roots[[0, -1]])
    np.testing.assert_allclose(smooth.rotations[[0, -1], 0], rotations[[0, -1]], atol=1.e-12)
    offsets = np.zeros((len(keys), 1, 3))
    tree = np.array([-1])
    dense, shift = interpolate(tree, smooth, offsets, keys, samples=33)
    np.testing.assert_allclose(dense.rotations[keys], smooth.rotations, atol=1.e-12)
    np.testing.assert_allclose(dense.roots[:, 0], np.arange(33))
    assert shift.shape == (33, 1, 3)
    with pytest.raises(ValueError, match="spanning"):
        interpolate(tree, smooth, offsets, keys, samples=31)


def test_temporal_prior_keeps_a_constant_velocity_even_with_weak_tracks():
    rng = np.random.default_rng(7)
    path = rng.normal(size=(5, 3)) + np.arange(17)[:, None, None] * rng.normal(size=(5, 3))
    q = rng.random(path.shape)
    q[3:7] = 0.
    np.testing.assert_allclose(trajectory_target(path, q, 10.), path, atol=1.e-10)
    noisy = path.copy()
    noisy[6, 1, 2] += .2
    cleaned = trajectory_target(noisy, q, 10.)
    assert abs(cleaned[6, 1, 2] - path[6, 1, 2]) < .1
    np.testing.assert_allclose(cleaned[:, 2:], path[:, 2:], atol=1.e-10)


def test_pose_path_allows_a_real_burst_but_rejects_a_single_jump():
    p = np.zeros((5, 2, 6, 3))
    p[2, 1, :, 0] = 1.
    cost = np.array([[0., 1.], [0., 1.], [.02, 0.], [0., 1.], [0., 1.]])
    np.testing.assert_array_equal(coherent_path(cost, p, limit=.05), [0] * 5)
    cost[2, 0] = .95
    np.testing.assert_array_equal(coherent_path(cost, p, limit=.05), [0, 0, 1, 0, 0])
    with pytest.raises(ValueError, match="finite"):
        coherent_path(cost[:1], p[:1])


def test_view_loss_cannot_be_diluted_by_more_background():
    blank = np.full((2, 3, 8, 8), 28, dtype=np.uint8)
    a, b = blank.copy(), blank.copy()
    a[:, :, 2:5, 2:5] = 220
    b[:, :, 3:6, 3:6] = 220
    pad = [(0, 0), (0, 0), (32, 32), (10, 10)]
    result = image_loss(a, b)
    assert result.min() > 0.
    np.testing.assert_allclose(image_loss(a, a), 0.)
    np.testing.assert_allclose(result, image_loss(np.pad(a, pad), np.pad(b, pad)))
