"""Verify the two-view geometry, visibility and the action-pair protocol."""

import json

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from projects.motionrig.film_transport import _turn, projections
from projects.motionrig.native_score import completions
from projects.motionrig.part_fit import PartTracks
from projects.motionrig.region_video import observations, paint, patch_targets, render_panels
from projects.motionrig.track_stress import perturb, synchronize


def test_axis_projection_and_cayley_derivative():
    masks = np.zeros((2, 1, 10, 10), bool)
    masks[0, 0, 2, 6] = True
    masks[1, 0, 2, 4] = True
    directions, coords = projections(masks, size=4, angles=2)
    np.testing.assert_allclose(directions, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(coords[:, 0, :, 1], [[.65, .70], [.45, .70]])
    with pytest.raises(ValueError):
        projections(masks[:1])
    u = torch.tensor([[0., 0., 0.], [1., 2., -3.]], dtype=torch.float64)
    r = _turn(u)
    torch.testing.assert_close(r @ r.mT, torch.eye(3).to(u).expand_as(r))
    torch.testing.assert_close(torch.linalg.det(r), torch.ones(len(u)).to(u))
    np.testing.assert_allclose(_turn(u * .0001), Rotation.from_rotvec(u.numpy() * .0001).as_matrix(), atol=1e-11)


def test_panel_depth_and_side_orientation():
    # In front, larger Y is nearer. At the side the observer looks from negative X.
    front = np.array([[250, 150, 300], [750, 150, 300], [500, 150, 650]])
    side = np.array([[810, 220, 300], [810, 780, 300], [810, 500, 650]])
    v = np.concatenate([front, front + [0, 700, 0], side, side - [620, 0, 0]])
    f = np.arange(12).reshape(4, 3)
    ids = np.arange(4)
    frames = np.stack([v, v + [70, 70, 0]])
    rgb = render_panels(frames, f, ids, size=100)
    a = observations(rgb, ids, True)
    b = observations(rgb, ids, False)
    np.testing.assert_array_equal(a.labels[:, 0, 48, 50], [1, 3])
    np.testing.assert_array_equal(a.labels == -2, b.labels == -2)
    assert b.labels.max() == -1
    _, mean, deviation, weight = patch_targets(a)
    assert weight[0, 0, 0] == weight[1, 0, 2] == 0
    assert np.all(deviation >= 0)
    for i, j in ((0, 1), (1, 3)):
        np.testing.assert_allclose(mean[i, 1, j, [0, 2]] - mean[i, 0, j, [0, 2]], [.07, 0], atol=1e-8)


def test_rest_paint_invariant_at_duplicate_seams():
    v, f = [], []
    for x in range(5):
        for y in range(4):
            u = len(v)
            v.extend(((x, y, 0), (x + 1, y, 0), (x, y + 1, 0), (x + 1, y + 1, 0)))
            f.extend(((u, u + 1, u + 2), (u + 2, u + 1, u + 3)))
    v, f = np.array(v, float), np.array(f)
    labels = paint(v, f)
    points, idx = np.unique(v, axis=0, return_inverse=True)
    np.testing.assert_array_equal(np.unique(labels), np.arange(10))
    np.testing.assert_array_equal(labels, paint(points, idx.reshape(-1)[f]))


def test_pair_by_identity_not_file_position(tmp_path):
    p = tmp_path / "pairs.jsonl"
    rows = [{"name": "a", "action": i, "text": str(i)} for i in (1, 0)]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert completions(p, ["a"])[("a", 1)] == "1"
    for invalid in (rows[:1], rows + rows[:1]):
        p.write_text("".join(json.dumps(r) + "\n" for r in invalid))
        with pytest.raises(ValueError):
            completions(p, ["a"])


def test_center_agreement_recovers_camera_shift_without_changing_silhouettes():
    labels = np.full((2, 6, 64, 64), -2, dtype=np.int16)
    for frame, top in enumerate([10, 6, 13, 22, 29, 24]):
        for k in range(10):
            col = 6 * k + 1
            labels[:, frame, top:top + 5, col:col + 3] = k
    tracks = PartTracks(np.arange(10), labels.copy())
    for lag in (-1, 0, 1):
        partial, swapped, shifted = perturb(tracks, lag)
        np.testing.assert_array_equal(partial.labels == -2, labels == -2)
        np.testing.assert_array_equal(swapped.labels == -2, labels == -2)
        assert (partial.labels >= 0).sum() == (labels >= 0).sum() // 2
        assert not np.array_equal(swapped.labels[1, 2:4], labels[1, 2:4])
        corrected, offset = synchronize(shifted)
        assert offset == lag
        np.testing.assert_array_equal(corrected.labels[:, 1:-1], labels[:, 1:-1])
    np.testing.assert_array_equal(tracks.labels, labels)
    with pytest.raises(ValueError):
        perturb(tracks, -2)
