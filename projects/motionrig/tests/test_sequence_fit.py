"""Long-sequence pose fitting invariants."""

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from projects.motionrig.eval_video_fit import _surface
from projects.motionrig.part_fit import PartTracks
from projects.motionrig.schema import parse_prediction, serialize_prediction
from projects.motionrig.sequence_fit import refine_sequence, rodrigues, temporal_basis
from projects.motionrig.tests.test_verifier import _make_capsule_biped
from projects.motionrig.video_fit import initialize_animation


def test_rotation_exponential_and_windows():
    x = torch.tensor([[0., 0, 0], [.2, .3, -1.5]], dtype=torch.float64, requires_grad=True)
    r = rodrigues(x)
    np.testing.assert_allclose(r.detach().numpy(), Rotation.from_rotvec(x.detach().numpy()).as_matrix(), atol=1e-13)
    r[:, 0, 1].sum().backward()
    assert torch.isfinite(x.grad).all()
    basis = temporal_basis(124)
    np.testing.assert_allclose(basis.sum(1), np.minimum(1, np.arange(124) / 5))
    with pytest.raises(ValueError):
        temporal_basis(1)


def test_pinned_rigid_tree_and_floor():
    joints, _, parents, vertices, faces, spec = _make_capsule_biped()
    prediction = parse_prediction(serialize_prediction(joints, spec))
    initial = initialize_animation(vertices, prediction)
    frames = 7
    initial.roots = np.tile(initial.pivots[0], (frames, 1))
    initial.rotations = np.tile(np.eye(3), (frames, len(parents), 1, 1))
    ground = np.linspace(0, 12, frames)
    ground[0] = vertices[:, 2].min()
    labels = np.full((2, frames, 32, 32), -2, dtype=int)
    labels[:, :, 7:28, 13:20] = -1
    parts = PartTracks(np.full(len(faces), -1, dtype=int), labels)
    regions = np.where(vertices[:, 0] > 500, 2, 3)
    out = refine_sequence(
        vertices, faces, parents, initial, parts, regions, ground, device="cpu",
        marked=False, steps=3, samples=512, resolution=32,
    )
    surface = _surface(vertices, parents, out)
    np.testing.assert_allclose(surface[0], vertices, atol=1e-6)
    np.testing.assert_allclose(surface[:, :, 2].min(1), ground, atol=1e-5)
    np.testing.assert_allclose(np.linalg.det(out.rotations), 1., atol=1e-5)
    for i in range(1, len(parents)):
        np.testing.assert_array_equal(out.rotations[:, i], out.rotations[:, 0])
    np.testing.assert_array_equal(initial.weights, out.weights)
