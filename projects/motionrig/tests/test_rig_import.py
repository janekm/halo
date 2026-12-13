"""Guard the geometry-only boundary and replay independent GLB bind transforms."""

import numpy as np
import pytest
from pygltflib import GLTF2, Node

from projects.motionrig.animal_study import convert_actions
from projects.motionrig.bare_mesh import export_mesh
from projects.motionrig.eval_video_fit import _surface
from projects.motionrig.export_glb import export_prediction_to_glb
from projects.motionrig.rig_import import align_rig, node_ancestry, sample_transform, world_matrices
from projects.motionrig.rocketbox import load_surface, replay_clip, split
from projects.motionrig.schema import parse_prediction, serialize_prediction
from projects.motionrig.tests.test_verifier import _make_capsule_biped
from projects.motionrig.video_fit import initialize_animation


def test_export_only_positions_and_triangles(tmp_path):
    _, _, _, vertices, faces, _ = _make_capsule_biped()
    path = tmp_path / "bare.glb"
    export_mesh(vertices, faces, path)
    g = GLTF2().load(str(path))
    assert not g.skins and not g.animations and not g.materials and not g.images
    assert len(g.nodes) == 1 and g.nodes[0].mesh == 0
    assert len(g.bufferViews) == len(g.accessors) == 2
    assert len(g.binary_blob()) == 4 * (vertices.size + faces.size)
    attr = g.meshes[0].primitives[0].attributes
    assert attr.POSITION is not None and attr.JOINTS_0 is None and attr.WEIGHTS_0 is None
    with pytest.raises(ValueError, match="indices"):
        export_mesh(vertices, np.full_like(faces, len(vertices)), path)


def test_parent_basis_and_invalid_ancestry():
    gltf = GLTF2(nodes=[
        Node(translation=[10, 20, 30]), Node(children=[0], scale=[0.01] * 3, translation=[1, 0, 0]),
    ])
    parents = node_ancestry(gltf)
    np.testing.assert_allclose(world_matrices(gltf, parents)[0, 0, :3, 3], [1.1, 0.2, 0.3])
    gltf.nodes[0].children = [1]
    with pytest.raises(ValueError, match="Cyclic"):
        node_ancestry(gltf)


def test_import_permuted_skin_and_animated_vertices(tmp_path):
    joints, _, parents, vertices, faces, spec = _make_capsule_biped()
    pred = parse_prediction(serialize_prediction(joints, spec))
    anim = initialize_animation(vertices, pred)
    path = export_prediction_to_glb(vertices, faces, pred, tmp_path / "rig.glb", animation=anim)
    loaded, tree = align_rig(path, vertices[::-1])
    np.testing.assert_allclose(loaded.pivots, anim.pivots, atol=0.001)
    np.testing.assert_allclose(loaded.weights, np.sort(anim.weights, axis=-1)[::-1, ::-1], atol=1e-6)
    np.testing.assert_array_equal(tree, parents)
    with pytest.raises(ValueError, match="geometry"):
        align_rig(path, vertices + 1)
    geo, clip = replay_clip(path, len(anim.roots))
    expected = _surface(vertices, parents, anim)
    # Rocketbox uses a rest bounding-box normalization. Apply the same similarity to all frames.
    scale = np.ptp(geo["vertices"][:, 2]) / np.ptp(vertices[:, 2])
    translation = geo["vertices"].mean(0) - scale * vertices.mean(0)
    np.testing.assert_allclose(load_surface(geo, clip), expected * scale + translation, atol=0.002)


def test_split_does_not_select_clips_by_order_or_fit():
    rows = [
        {"id": style + suffix, "style": style, "avatar": actor}
        for actor in ("Male_Adult_02", "Female_Adult_03")
        for style in ("gestic_talk", "sit_chair", "documents", "crouch", "other", "sit_table")
        for suffix in ("b", "a")
    ]
    selected = list(split(rows))
    assert selected == list(split(rows[::-1]))
    assert [group for _, group, _ in selected] == ["dev", "holdout"]
    for _, _, clips in selected:
        assert len({c["id"] for c in clips}) == 6
        assert all(c["id"].endswith("a") for c in clips)


def test_mesh_node_scale_does_not_change_an_already_bound_skin(tmp_path):
    joints, _, _, vertices, faces, spec = _make_capsule_biped()
    pred = parse_prediction(serialize_prediction(joints, spec))
    path = export_prediction_to_glb(vertices, faces, pred, tmp_path / "rig.glb")
    asset = GLTF2().load(str(path))
    clips = {"action": asset.animations[0]}
    rest, animation = convert_actions(asset, clips, 13)
    node = next(n for n in asset.nodes if n.skin == 0)
    node.scale = [0.01, 0.01, 0.01]
    node.translation = [0, 1.35, 0]
    fixed, other = convert_actions(asset, clips, 13)
    for k in ("vertices", "pivots", "parents", "indices", "weights"):
        np.testing.assert_array_equal(rest[k], fixed[k])
    np.testing.assert_array_equal(load_surface(rest, animation["action"][1]), load_surface(fixed, other["action"][1]))


def test_staggered_step_and_linear_keys():
    x = np.array([1., 2., 4.])
    y = np.array([[0., 0., 0.], [2., 4., 8.], [4., 0., -2.]])
    t = np.array([0., 1.5, 2., 3., 4., 5.])
    np.testing.assert_array_equal(sample_transform("translation", "STEP", t, x, y), y[[0, 0, 1, 1, 2, 2]])
    expected = np.array([y[0], y[1] / 2, y[1], (y[1] + y[2]) / 2, y[2], y[2]])
    np.testing.assert_allclose(sample_transform("translation", "LINEAR", t, x, y), expected)
    with pytest.raises(ValueError, match="Unsupported animation channel"):
        sample_transform("scale", "CUBICSPLINE", t, x, y)
    with pytest.raises(ValueError, match="ordered transform keys"):
        sample_transform("scale", "STEP", t, x[::-1], y)
