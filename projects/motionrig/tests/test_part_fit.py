"""Checks for material identity in calibrated two-view fitting."""

import numpy as np
import pytest
import torch

from projects.motionrig.part_fit import PartTracks, decode_parts
from projects.motionrig.raster import rasterize_orthographic
from projects.motionrig.schema import parse_prediction, serialize_prediction
from projects.motionrig.tests.test_verifier import _make_capsule_biped
from projects.motionrig.video_fit import initialize_animation, refine_animation


def test_hue_decode_is_invariant_to_shading_and_keeps_bright_foreground():
    palette = np.array([[0, 240, 240], [240, 0, 180]], dtype=np.uint8)
    rgb = np.full((2, 1, 16, 16, 3), 236, dtype=np.uint8)
    rgb[:, :, 6, :4] = palette[0] // 2
    rgb[:, :, 6, 4:8] = palette[1]
    rgb[:, :, 6, 8:12] = [235, 160, 120]
    labels = decode_parts(rgb, palette)
    np.testing.assert_array_equal(labels[0, 0, 6], np.repeat([0, 1, -1, -2], 4))
    with pytest.raises(ValueError, match="distinct"):
        decode_parts(rgb, np.stack([palette[0], palette[0] // 2]))


def test_equal_silhouettes_wrong_arm_and_occlusion():
    labels = np.full((2, 1, 100, 100), -2, dtype=np.int16)
    labels[0, 0, 43:47, 23:27] = 0
    labels[0, 0, 43:47, 73:77] = 1
    # One side is fully occluded. The only visible view has two identical shapes.
    tracks = PartTracks(np.array([0, 1]), labels)
    original = tracks.masks(2, 1)
    swapped = PartTracks(tracks.face_parts[::-1], labels)
    np.testing.assert_array_equal(original, swapped.masks(2, 1))
    points = torch.tensor([[[0.25, 0.5, 0.5]] * 4 + [[0.75, 0.5, 0.5]] * 4], requires_grad=True)
    samples = np.repeat([0, 1], 4)
    correct = tracks.objective(samples, "cpu")(points)
    wrong = swapped.objective(samples, "cpu")(points)
    assert correct < 0.02 and wrong > 0.45
    wrong.backward()
    assert torch.isfinite(points.grad).all()
    assert points.grad[0, 0, 0] < 0 and points.grad[0, -1, 0] > 0
    assert (points.grad[..., 1] == 0).all()


def test_unseen_markers_do_not_pull_or_poison_gradients():
    labels = np.full((2, 2, 16, 16), -1, dtype=np.int16)
    tracks = PartTracks(np.array([0]), labels)
    tracks.masks(1, 2)
    points = torch.rand((2, 4, 3), requires_grad=True)
    loss = tracks.objective(np.zeros(4, dtype=int), "cpu")(points)
    loss.backward()
    assert loss == 0 and (points.grad == 0).all()
    with pytest.raises(ValueError, match="per triangle"):
        tracks.masks(2, 2)
    with pytest.raises(ValueError, match="matching"):
        tracks.masks(1, 4)


def test_side_camera_matches_quarter_turn_preserving_projected_silhouette():
    vertices = np.array(
        [[150, 250, 200], [150, 800, 200], [150, 500, 700], [850, 250, 200], [850, 800, 200], [620, 500, 700]]
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    turned = np.column_stack([vertices[:, 1], 1000 - vertices[:, 0], vertices[:, 2]])
    legacy, legacy_mask = rasterize_orthographic(vertices, faces, view="side", size=48)
    side, mask = rasterize_orthographic(vertices, faces, view="side", size=48, side_from_negative_x=True)
    expected, _ = rasterize_orthographic(turned, faces[:1], view="front", size=48)
    np.testing.assert_array_equal(mask, legacy_mask)
    np.testing.assert_array_equal(side, expected)
    assert np.any(side != legacy)


def test_opt_in_fitter_uses_matched_pixel_and_face_ids():
    joints, _, parents, vertices, faces, spec = _make_capsule_biped()
    prediction = parse_prediction(serialize_prediction(joints, spec))
    initial = initialize_animation(vertices, prediction)
    labels = np.full((2, len(initial.roots), 48, 48), -2, dtype=np.int16)
    labels[:, :, 10:40, 15:35] = -1
    labels[:, :, 12:20, 15:20] = 0
    ids = np.full(len(faces), -1)
    ids[:24] = 0
    tracks = PartTracks(ids, labels)
    with pytest.raises(ValueError, match="either"):
        refine_animation(vertices, faces, parents, initial, None, device="cpu")
    solution = refine_animation(vertices, faces, parents, initial, None, device="cpu", parts=tracks, steps=3)
    assert np.isfinite(solution.rotations).all()
    np.testing.assert_allclose(solution.weights.sum(1), 1, atol=1e-6)
    labels[0, 0, 12, 15] = 2
    with pytest.raises(ValueError, match="matching"):
        tracks.masks(len(faces), len(initial.roots))
