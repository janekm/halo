"""Guards for specialist comparisons and reference clips."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from pygltflib import GLTF2

from projects.motionrig.animal_study import actions, convert
from projects.motionrig.eval_video_fit import _surface
from projects.motionrig.export_glb import export_prediction_to_glb
from projects.motionrig.prepare_tokenrig import fix_export
from projects.motionrig.rocketbox import load_surface
from projects.motionrig.schema import parse_prediction, serialize_prediction
from projects.motionrig.specialist_video import summarize, transfer
from projects.motionrig.tests.test_verifier import _make_capsule_biped
from projects.motionrig.video_fit import initialize_animation


def test_reject_missing_pairs_and_unknown_exporter(tmp_path):
    with pytest.raises(ValueError, match="48 distinct"):
        summarize([{"id": "same", "seed": 42}] * 144)
    file = tmp_path / "parser.py"
    file.write_text("pass\n")
    with pytest.raises(ValueError, match="unmodified"):
        fix_export(file)
    assert file.read_text() == "pass\n"


def test_generated_proposal_invalid_fallback():
    joints, _, parents, vertices, _, spec = _make_capsule_biped()
    initial = initialize_animation(vertices, parse_prediction(serialize_prediction(joints, spec)))
    assert transfer(vertices, initial, parents, "invalid") is None


def test_action_partition_and_normalization(tmp_path):
    labels = ("Idle", "Walk", "Gallop", "Gallop_Jump", "Jump_toIdle")
    clips = [SimpleNamespace(name="AnimalArmature|" + k) for k in labels]
    assert [x.name.split("|")[-1] for x in actions(clips)] == ["Idle", "Walk", "Gallop", "Jump_toIdle"]
    joints, _, parents, vertices, faces, spec = _make_capsule_biped()
    pred = parse_prediction(serialize_prediction(joints, spec))
    anim = initialize_animation(vertices, pred)
    path = export_prediction_to_glb(vertices, faces, pred, tmp_path / "animal.glb", animation=anim)
    gltf = GLTF2().load(str(path))
    gltf.animations = [deepcopy(gltf.animations[0]) for _ in labels]
    for label, clip in zip(labels, gltf.animations, strict=True):
        clip.name = "AnimalArmature|" + label
    gltf.save_binary(str(path))
    data, motions = convert(path, len(anim.roots))
    ref = _surface(vertices, parents, anim)
    scale = np.ptp(data["vertices"][:, 2]) / np.ptp(vertices[:, 2])
    shift = data["vertices"].mean(0) - scale * vertices.mean(0)
    np.testing.assert_allclose(load_surface(data, motions["transfer1"][1]), scale * ref + shift, atol=0.002)
