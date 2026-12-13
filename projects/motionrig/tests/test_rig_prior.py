"""The correction sees proposed rigs at rest. Motion targets are confined to training."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.spatial.distance import cdist

from projects.motionrig.rig_features import extract
from projects.motionrig.rig_prior import RigPrior, apply, predict
from projects.motionrig.rig_selection import axis_bound, folded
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
