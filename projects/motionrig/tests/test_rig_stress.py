"""Independent finite-angle checks, including degenerate triangles."""

import numpy as np
import pytest

from projects.motionrig.rig_stress import edges_and_mass, evaluate_sweep, pose, sweep


def test_nonuniform_edges_and_coincident_vertices():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -4, 0], [1, 0, 0]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
    i, j, length, mass = edges_and_mass(vertices, faces)
    assert length.min() > 0
    np.testing.assert_allclose(mass.sum(), 1)
    times = dict(zip(zip(i, j, strict=True), mass, strict=True))
    assert times[0, 1] == pytest.approx(1 / 3)
    assert times[0, 3] == pytest.approx(4 * times[0, 2])
    assert times[0, 4] == 0
    data = {"vertices": vertices, "faces": faces, "joints": vertices[[0, 2]], "parents": np.array([-1, 0])}
    skin = np.tile([1., 0.], (len(vertices), 1))
    tear = skin.copy()
    tear[4] = [0, 1]
    result = evaluate_sweep("probe", data, {"artist": skin, "angular": tear, "pis": skin, "constant": skin})
    assert result["repeated_vertices"] == 1
    assert result["methods"]["artist"]["max_coincident_separation"] == 0
    assert result["methods"]["angular"]["max_coincident_separation"] > .01
    assert result["methods"]["angular"]["area_weighted_strain"] < 1e-12


def test_pivot_propagation_and_local_rotations():
    v = np.array([[0., 2., 0.]])
    j = np.array([[0., 0., 0.], [0., 1., 0.]])
    r = sweep("rotations", 2, frames=7)
    y = pose(v, j, np.array([-1, 0]), np.array([[0., 1.]]), r)
    np.testing.assert_allclose(y[:, 0] - j[1], r[:, 1, :, 1], atol=1.e-12)
    with pytest.raises(ValueError, match="root"):
        pose(v, j, np.array([-1, -1]), np.array([[0., 1.]]), r)
