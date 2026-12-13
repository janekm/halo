"""Parent-space translation, observability limits and GLB portability."""

from dataclasses import replace

import numpy as np
import pytest
from pygltflib import GLTF2

from projects.motionrig.capture_fit import surface_markers
from projects.motionrig.elastic import elastic_surface, fit_elastic, fit_offsets, link_displacement
from projects.motionrig.eval_video_fit import _surface
from projects.motionrig.export_glb import export_prediction_to_glb
from projects.motionrig.replay_glb import replay
from projects.motionrig.rig_import import mesh_skin
from projects.motionrig.schema import Keyframe, MotionSpec, RigJoint, RigMotionPrediction
from projects.motionrig.tests.test_capture_fit import branch


def test_elastic_recovery_and_bounds():
    v, p, a = branch()
    offsets = np.zeros(a.rotations.shape[:2] + (3,))
    offsets[1:, 1] = (a.pivots[1] - a.pivots[0]) * .04
    target = elastic_surface(v, p, a, offsets)
    expected = _surface(v, p, a)
    np.testing.assert_allclose(target[:, :18], expected[:, :18], atol=1e-12)
    np.testing.assert_allclose(target[:, 36:54], expected[:, 36:54], atol=1e-12)
    markers = surface_markers(v, 59)
    fitted, change = fit_offsets(v, p, a, markers, target[:, markers], penalty=1e-8, sigma=0)
    np.testing.assert_allclose(change, offsets, atol=1e-9)
    np.testing.assert_allclose(elastic_surface(v, p, fitted, change), target, atol=1e-9)
    for amount in (0, .1):
        fitted, change = fit_elastic(v, p, a, markers, target[:, markers], axial=amount, slide=amount)
        np.testing.assert_array_equal(fitted.pivots, a.pivots)
        np.testing.assert_array_equal(fitted.weights, a.weights)
        bound = np.linalg.norm(a.pivots - a.pivots[p], axis=-1) * amount
        assert np.all(np.linalg.norm(change, axis=-1) <= bound + 1e-10)
    with pytest.raises(ValueError):
        fit_offsets(v, p, a, markers, target[:, markers], axial=1)
    offsets[:, 0] = .1
    with pytest.raises(ValueError):
        link_displacement(a, p, offsets)


def test_glb_child_translation_round_trip(tmp_path):
    vertices, parents, pose = branch()
    center = np.array([500., 500., 0.])
    pose = replace(pose, pivots=center + 600 * pose.pivots, roots=center + 600 * pose.roots)
    v = center + 600 * vertices
    faces = np.arange(len(v)).reshape(-1, 3)
    joints = [RigJoint(i, f"Joint_{i}", "limb", int(p), pose.pivots[i], np.full(3, 120.)) for i, p in enumerate(parents)]
    keys = [Keyframe(t, [], pose.pivots) for t in np.linspace(0, 1, len(pose.roots))]
    prediction = RigMotionPrediction(joints, MotionSpec(24, 1, False, keys))
    path = tmp_path / "test.glb"
    change = np.zeros(pose.rotations.shape[:2] + (3,))
    change[1:, 1] = [5., -3., 7.]
    change[2:, 3] = [10., 2., -4.]
    padding = np.full_like(pose.indices, len(parents) - 1)
    pose = replace(
        pose, indices=np.column_stack((pose.indices, padding)), weights=np.column_stack((pose.weights, padding * 0)),
    )
    export_prediction_to_glb(v, faces, prediction, path, animation=pose, link_offsets=change)
    decoded = mesh_skin(GLTF2().load(str(path)))
    assert np.all(decoded.indices[decoded.weights == 0] == 0)
    _, _, _, surface = replay(path, subdivisions=2)
    np.testing.assert_allclose(surface[::2], elastic_surface(v, parents, pose, change), atol=.0002)
    assert np.isfinite(surface).all()
    channels = GLTF2().load(str(path)).animations[0].channels
    assert {c.target.node for c in channels if c.target.path == "translation"} == {0, 1, 3}
    change[:, 0] = 1.
    with pytest.raises(ValueError):
        export_prediction_to_glb(v, faces, prediction, path, animation=pose, link_offsets=change)
