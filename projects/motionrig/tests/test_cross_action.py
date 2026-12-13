"""Keep both directions, failures and control inputs in the transfer study."""

import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from projects.motionrig.cross_action import TIMES, contract_short_bones, proposal
from projects.motionrig.cross_inputs import SOURCES, STEPS, read_films
from projects.motionrig.cross_report import METRICS, report
from projects.motionrig.schema import parse_prediction, serialize_prediction
from projects.motionrig.tests.test_verifier import _make_capsule_biped


def test_visible_frames_and_anonymous_controls(tmp_path):
    assert TIMES == STEPS and set(STEPS) <= set(range(0, 33, 2))
    sources = json.loads(SOURCES.read_text())
    assert len(sources) == len({r["sha256"] for r in sources}) == 29
    assert all(len(set(r["motion"])) == 2 for r in sources)
    hashes = {}
    for i, name in enumerate(("rest", "0", "1", "still")):
        path = tmp_path / f"m000-{name}.png"
        Image.new("RGB", (3, 3), (i, 0, 0)).save(path)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    index = tmp_path / "index.json"
    row = {"key": "m000", "hashes": hashes}
    index.write_text(json.dumps([row]))
    assert read_films(tmp_path)["m000"]["1"].getpixel((0, 0)) == (2, 0, 0)
    index.write_text(json.dumps([{**row, "motion": "Jump"}]))
    with pytest.raises(ValueError, match="anonymous"):
        read_films(tmp_path)
    index.write_text(json.dumps([row]))
    (tmp_path / "m000-0.png").write_bytes((tmp_path / "m000-1.png").read_bytes())
    with pytest.raises(ValueError, match="Changed image"):
        read_films(tmp_path)


def test_short_bone_retains_the_same_geometry_and_a_rigid_fallback():
    joints, _, _, x, _, motion = _make_capsule_biped()
    motion["keyframes"].append(dict(motion["keyframes"][-1]))
    for frame, t in zip(motion["keyframes"], np.linspace(0, 1, 6), strict=True):
        frame["t"] = float(t)
    assert proposal(x, 1.0, serialize_prediction(joints, motion))[2] is None
    joints[-1]["pos"] = joints[joints[-1]["parent"]]["pos"]
    tree, rig, error = proposal(x, 1.0, serialize_prediction(joints, motion))
    assert error == "short"
    np.testing.assert_array_equal(tree, [-1])
    np.testing.assert_array_equal(rig.weights, np.ones((len(x), 1)))
    assert rig.rotations is None
    assert rig.roots is None
    tree, rig, error = proposal(x, 1.0, serialize_prediction(joints, motion), contract=True)
    assert error is None
    assert len(tree) == len(joints) - 1
    np.testing.assert_allclose(rig.weights.sum(1), 1)
    for joint in joints:
        joint["pos"] = joints[0]["pos"]
    assert proposal(x, 1.0, serialize_prediction(joints, motion), contract=True)[2] == "short"


def test_short_ancestor_contracts_without_changing_surviving_poses_or_source():
    joints, _, _, _, _, motion = _make_capsule_biped()
    original = parse_prediction(serialize_prediction(joints, motion))
    assert contract_short_bones(original) is original
    # In reverse array order 8 -> 7 -> 0. Relative to 0, both 7 and 8
    # are too close, even though the 8-to-7 edge is long enough.
    original.joints[7].pos = original.joints[0].pos + [2, 0, 0]
    original.joints[8].pos = original.joints[0].pos - [2, 0, 0]
    original.joints[3].pos = original.joints[1].pos
    original.motion.keyframes[0].contacts = [7, 8, 10]
    fitted = contract_short_bones(original)
    kept = [0, 1, 2, 4, 5, 6, 9, 10]
    np.testing.assert_array_equal(fitted.rest_positions, original.rest_positions[kept])
    np.testing.assert_array_equal(fitted.keyframe_positions, original.keyframe_positions[:, kept])
    assert fitted.joints[3].parent == 1
    assert fitted.motion.keyframes[0].contacts == [0, 7]
    assert original.motion.keyframes[0].contacts == [7, 8, 10]
    assert original.joints[4].parent == 3
    assert contract_short_bones(fitted) is fitted


def _row(uid, fitted, failed):
    names = [
        a + b for a in ("base", "sft", "token", "base_still", "sft_still") for b in ("", "_fit", "_paint", "_smooth")
    ]
    scores = []
    for error in fitted:
        row = {}
        for name in names:
            row[name] = dict.fromkeys(METRICS, error if name == "sft_fit" else 0.1)
            row[name].update(travel=1.0, reference_travel=1.0)
        scores.append(row)
    return {
        "key": uid,
        "family": uid,
        "bindings": [{"failures": {"sft": "short"} if failed else {}}, {"failures": {}}],
        "scores": scores,
        "direct_own_other": [{k: [1, 1] for k in ("base", "sft", "rest")}] * 2,
    }


def test_actor_is_the_unit_of_resampling_and_failures_remain_in_primary():
    first = _row("a", (0.4, 0.2), True)
    second = _row("b", (0.0, 0.1), False)
    result = report([first, second])
    assert result["fallbacks_by_direction"] == {"sft": 1}
    assert result["common_both_actions"]["hidden_error"]["delta"] == pytest.approx(-5)
    assert result["primary"]["hidden_error"]["delta"] == pytest.approx(7.5)
    assert result["primary"]["hidden_error"]["bootstrap_95"] == pytest.approx([-5, 20])
    assert result["primary_pass"] is False and result["ordered_pass"] is False
    with pytest.raises(ValueError, match="unique"):
        report([first, first])
    second["scores"].pop()
    with pytest.raises(ValueError, match="directions"):
        report([first, second])


def test_sensitivity_cannot_be_combined_with_primary_or_claim_a_pass():
    first, second = _row("a", (0.04, 0.05), False), _row("b", (0.01, 0.03), False)
    for b in first["bindings"]:
        b["contracted"] = {"sft": 3}
    with pytest.raises(ValueError, match="policy"):
        report([first, second])
    for b in second["bindings"]:
        b["contracted"] = {}
    result = report([first, second])
    assert result["contracted_directions"] == {"sft": 2}
    assert "primary_pass" not in result and "ordered_pass" not in result
    assert result["sensitivity"]["hidden_error"]["delta"] < 0
