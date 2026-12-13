"""Blind video fit, skin constraints and GLB channel semantics."""

import json
import struct

import numpy as np
import pytest
from PIL import Image

from projects.motionrig.eval_video_fit import _surface
from projects.motionrig.export_glb import export_prediction_to_glb
from projects.motionrig.raster import make_motion_filmstrip
from projects.motionrig.schema import parse_prediction, serialize_prediction
from projects.motionrig.tests.test_verifier import _make_capsule_biped
from projects.motionrig.video_fit import condition_skin, film_masks, initialize_animation, refine_animation


def test_occluded_view_and_invalid_films():
    image = np.full((288, 288, 3), 245, np.uint8)
    image[48:100, 30:143] = 160
    with pytest.raises(ValueError, match="at least one"):
        film_masks(Image.fromarray(image), 2)
    image[180:245, 180:200] = 110
    masks = film_masks(Image.fromarray(image), 2)
    np.testing.assert_array_equal(masks.any(axis=(-2, -1)), np.eye(2, dtype=bool))
    with pytest.raises(ValueError, match="synchronized"):
        film_masks(Image.fromarray(image), 3)


def test_refinement_exports_a_single_skin_with_fixed_bone_lengths(tmp_path):
    joints, _, parents, vertices, faces, spec = _make_capsule_biped()
    prediction = parse_prediction(serialize_prediction(joints, spec))
    # Split one corner into two vertices like a UV seam. They must stay coincident.
    vertices = np.vstack((vertices, vertices[faces[0, 0]]))
    seam = int(faces[0, 0])
    faces[0, 0] = len(vertices) - 1
    initial = initialize_animation(vertices, prediction)
    posed = _surface(vertices, parents, initial)
    film = make_motion_filmstrip(posed, faces, np.linspace(0, 1, len(posed)), panel_size=144)
    fitted = refine_animation(vertices, faces, parents, initial, film, device="cpu", steps=3)
    solution = condition_skin(vertices, faces, parents, fitted, device="cpu", steps=3)
    assert np.isfinite(_surface(vertices, parents, solution)).all()
    for stage in (fitted, solution):
        np.testing.assert_array_equal(stage.weights[seam], stage.weights[-1])
        np.testing.assert_array_equal(stage.indices[seam], stage.indices[-1])
    np.testing.assert_array_equal(solution.rotations, fitted.rotations)
    np.testing.assert_array_equal(solution.roots, fitted.roots)
    np.testing.assert_allclose(np.linalg.det(solution.rotations), 1, atol=1e-5)
    np.testing.assert_allclose(solution.weights.sum(1), 1, atol=1e-6)
    assert solution.weights.min() >= 0 and solution.weights.shape == (len(vertices), 4)
    result = export_prediction_to_glb(vertices, faces, prediction, tmp_path / "result.glb", animation=solution)
    raw = result.read_bytes()
    assert raw[:4] == b"glTF"
    doc = json.loads(raw[20 : 20 + struct.unpack_from("<I", raw, 12)[0]])
    targets = [c["target"] for c in doc["animations"][0]["channels"]]
    assert [t["node"] for t in targets if t["path"] == "translation"] == [0]
    assert sum(t["path"] == "rotation" for t in targets) == len(joints)
    assert len(doc["skins"]) == 1
    with pytest.raises(ValueError):
        export_prediction_to_glb(
            vertices, faces, prediction, tmp_path / "bad.glb", skin=(solution.indices, -solution.weights)
        )
