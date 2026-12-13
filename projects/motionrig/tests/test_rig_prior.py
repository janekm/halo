"""The correction sees proposed rigs at rest. Motion targets are confined to training."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.spatial.distance import cdist

from projects.motionrig.prior_repeats import METHODS, METRICS, aggregate
from projects.motionrig.prior_transfer import deformation
from projects.motionrig.rig_features import extract
from projects.motionrig.rig_prior import RigPrior, apply, predict
from projects.motionrig.rig_selection import axis_bound, folded
from projects.motionrig.rig_targets import checked_prediction
from projects.motionrig.tests.test_capture_fit import branch


def test_correction_independent_of_animation_and_checkpoint_roundtrip(tmp_path):
    x, p, motion = branch()
    f = np.arange(len(x)).reshape(3, -1).T
    fields = extract(x, f, p, motion)
    changed = replace(motion, roots=motion.roots * 100, rotations=np.zeros_like(motion.rotations))
    other = extract(x, f, p, changed)
    for name in vars(fields):
        np.testing.assert_array_equal(getattr(fields, name), getattr(other, name))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        net = RigPrior(width=24)
        net.save(tmp_path / "network.npz")
        model = RigPrior.read(tmp_path / "network.npz")
    result = predict([model], fields)
    same = predict([net, model], other)
    np.testing.assert_allclose(result.weights, same.weights)
    np.testing.assert_allclose(result.shifts, same.shifts)
    assert not np.any(result.weights[~fields.allowed])
    np.testing.assert_allclose(result.weights.sum(1), 1., atol=1.e-6)
    _, unchanged = apply(x, p, motion, fields, result, threshold=0., shift=0., paint=0.)
    assert unchanged is motion
    tree, one = apply(x, p, motion, fields, result, threshold=1., shift=1., paint=1.)
    np.testing.assert_array_equal(tree, [-1])
    np.testing.assert_allclose(one.weights, 1., atol=1.e-6)
    with pytest.raises(ValueError, match="correction"):
        apply(x, p, motion, fields, result, threshold=0., shift=1.1, paint=0.)


def test_folding_and_pair_screen_lower_bound():
    x, _, _ = branch()
    a = folded(x)
    b = folded(x * [-1., 1., 1.] + 2.)
    np.testing.assert_allclose(cdist(a, b).min(1), 0., atol=1.e-12)
    y = a[::3] + [.005, -.001, .002]
    d = axis_bound(a, y.min(0)[None], y.max(0)[None])[0]
    assert 0 < d <= cdist(a, y).min(1).mean()


def test_repeated_predictions_average_failures_before_resampling():
    data = {"model": "actor", "reference_joints": 12, "unseen": 11}

    def score(value):
        return {**dict.fromkeys(METRICS, value), "reference_travel": 2.3}

    row = {**data, "methods": {name: score(i + 1) for i, name in enumerate(METHODS)}}
    miss = {**data, "failure": "generation", "rigid": score(10)}
    result = aggregate([row, miss, row])
    assert result["methods"]["raw"]["j2j"] == 4.
    np.testing.assert_allclose(result["methods"]["static"]["j2j"], 14 / 3)
    with pytest.raises(ValueError, match="identity"):
        aggregate([row, {**miss, "model": "other"}, row])
    with pytest.raises(ValueError, match="target"):
        aggregate([row, {**miss, "rigid": {**score(10), "reference_travel": 1.}}, row])


def test_repeat_requires_requested_seed(tmp_path):
    entry = {"model": "a", "glb": "hash"}
    attempt = {"file": "a.glb", "sha256": "hash", "seed": 43, "supplied_skeleton": False, "postprocess": True}
    with pytest.raises(ValueError, match="declared inputs"):
        checked_prediction(tmp_path, entry, attempt)
    assert checked_prediction(tmp_path, entry, attempt, seed=43) is None


def test_native_transfer_keeps_action_boundaries_and_weights() -> None:
    target = np.zeros((31, 2, 3))
    target[:, 0, 0] = np.arange(31)
    target[:, 1] = -20.
    y = target.copy()
    y[:, 0, 0] *= 2
    y[:, 1] = 500.
    assert deformation(y, target, np.array([.5, 0.])) == {
        "hidden_error": 7.5, "velocity_error": .5, "travel": 1., "reference_travel": .5,
    }
    with pytest.raises(ValueError):
        deformation(y[:30], target[:30], np.ones(2))
