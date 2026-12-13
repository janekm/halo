"""Checks for motion-based joint relocation, insertion, pruning and held-out markers."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from projects.motionrig.capture_fit import fit_capture, subtree_weights
from projects.motionrig.eval_video_fit import _surface
from projects.motionrig.motion_branches import add_branches, collapse, orbit_centers, rigid_groups
from projects.motionrig.pivot_fit import marginal_step
from projects.motionrig.rig_stress import edges_and_mass, pose, sweep
from projects.motionrig.rignet_capture import evaluation_mass, markers, observe, sample
from projects.motionrig.tests.test_capture_fit import branch
from projects.motionrig.topology_report import METRICS, PAIRS, summarize
from projects.motionrig.video_fit import Animation


def test_samples_have_disjoint_support_including_seam_copies():
    x, p, skin = branch()
    v = x[np.r_[np.arange(len(x)), 0, 3, 40]]
    f = np.arange(len(v)).reshape(-1, 3)
    fit, query = markers(v)
    assert len(fit) == 30 and len(query) == 15
    assert len(np.unique(v[np.r_[fit, query]], axis=0)) == 45
    mass = evaluation_mass(v, f, fit, query)
    assert np.isclose(mass.sum(), 1) and not mass[np.r_[fit, query]].any()
    assert np.array_equal(mass[-3:] == 0, mass[[0, 3, 40]] == 0)
    weights = subtree_weights(skin.indices, skin.weights, p)[0]
    model = {"vertices": x, "joints": skin.pivots, "parents": p, "weights": weights}
    rng1 = sample("1", model, "calibration")
    np.testing.assert_array_equal(rng1, sample("1", model, "calibration"))
    assert not np.allclose(sample("1", model, "slow"), sample("1", model, "fast"))
    assert np.max(abs(observe(rng1, np.arange(5)) - rng1[:, :5])) < .37


def test_independent_lbs_and_scale():
    x, p, skin = branch()
    local = skin.rotations.copy()
    local[:, 1:] = skin.rotations[:, p[1:]].swapaxes(-1, -2) @ skin.rotations[:, 1:]
    motion = replace(skin, roots=np.tile(skin.pivots[0], (len(local), 1)))
    weights = subtree_weights(skin.indices, skin.weights, p)[0]
    prediction = pose(x, skin.pivots, p, weights, local)
    np.testing.assert_allclose(prediction, _surface(x, p, motion), atol=1e-12)
    np.testing.assert_allclose(pose(x * 101, skin.pivots * 101, p, weights, local), prediction * 101, atol=1e-10)
    turns = sweep("test", len(p))
    np.testing.assert_allclose(np.linalg.det(turns), 1.)
    np.testing.assert_array_equal(turns[:, 0], np.broadcast_to(np.eye(3), (64, 3, 3)))
    f = np.array([[0, 1, 2], [1, 0, 3], [4, 4, 4]])
    a, b, length, mass = edges_and_mass(x, f)
    assert len(a) == len(b) == 5 and np.isclose(mass.sum(), 1.) and min(length) > 0


def test_pivot_step_handles_translation_without_moving_root():
    x, p, exact = branch()
    marker = np.arange(len(x))
    target = _surface(x, p, exact)
    moved = exact.pivots.copy()
    moved[2] += [.025, .008, .002]
    noisy = replace(exact, pivots=moved)
    initial = fit_capture(x, p, noisy, marker, target)
    updated = marginal_step(x, p, initial, marker, target, moved)
    assert np.linalg.norm(updated.pivots - exact.pivots) < np.linalg.norm(moved - exact.pivots)
    offset = np.arange(len(target))[:, None] * np.array([1., 2., -1.])
    shifted = marginal_step(x, p, replace(initial, roots=initial.roots + offset), marker, target + offset[:, None], moved)
    np.testing.assert_allclose(updated.pivots, shifted.pivots, atol=1.e-11)
    np.testing.assert_array_equal(updated.pivots[0], moved[0])
    with pytest.raises(ValueError):
        marginal_step(x, p, initial, marker, target[:1], moved)


def test_reparent_and_preserve_ancestor_mass():
    x, p, skin = branch()
    parents, reduced = collapse(p, skin, np.array([True, False, True, True, True]))
    np.testing.assert_array_equal(parents, [-1, 0, 0, 1])
    weights, _ = subtree_weights(reduced.indices, reduced.weights, parents)
    np.testing.assert_allclose(weights[18:36, 0], 1.)
    np.testing.assert_allclose(weights[54:72, 0], .09)
    assert len(weights) == len(x)
    with pytest.raises(ValueError, match="root"):
        collapse(p, skin, p >= 0)


def test_missing_branch_recovered_from_orbits():
    rng = np.random.default_rng(91)
    hinge = np.array([.21, .04, .12])
    rest = np.concatenate([rng.uniform(-.35, .35, (90, 3)), hinge + rng.normal([.13, 0, 0], .03, (12, 3))])
    frames = 24
    angles = rng.uniform(-.52, .52, (frames, 1))
    axes = rng.normal(size=(frames, 3))
    turn = Rotation.from_rotvec(angles * axes / np.linalg.norm(axes, axis=1, keepdims=True)).as_matrix()
    motion = np.tile(rest, (frames, 1, 1))
    motion[:, 90:] = hinge + (rest[90:] - hinge) @ turn.swapaxes(1, 2)
    rot = np.broadcast_to(np.eye(3), (frames, 1, 3, 3))
    shift = np.zeros((frames, 1, 3))
    center, _, _, residual, _ = orbit_centers(rest[90:], motion[:, 90:], rot, shift)
    np.testing.assert_allclose(center[0], hinge, atol=1.e-4)
    assert residual[0] < 1.e-5
    assert sorted(map(len, rigid_groups(rest, motion))) == [12, 90]
    initial = Animation(np.zeros((1, 3)), np.zeros((len(rest), 1), int), np.ones((len(rest), 1)), rot, shift[:, 0])
    p, found = add_branches(
        rest, np.arange(len(rest)).reshape(-1, 3), np.array([-1]), initial, np.arange(len(rest)), motion,
    )
    np.testing.assert_array_equal(p, [-1, 0])
    np.testing.assert_allclose(found.pivots[1], hinge, atol=1.e-4)
    assert (found.indices[90:, 0] == 1).all()


def test_character_summary_includes_common_fallback():

    unit = dict.fromkeys(METRICS, .1)
    unit.update(joints=12, reference_travel=.1)
    methods = {arm: unit for pair in PAIRS for arm in pair}
    methods["final"] = {**unit, "j2j": .05, "hidden_error": .06}
    record = {"unseen": 25, "reference_joints": 14}
    row = {**record, "methods": methods}
    clean = summarize([row])
    assert clean["passes_declared_primary"]
    fallback = {**record, "failure": "generation", "rigid": unit}
    combined = summarize([row, fallback])
    effect = combined["paired"]["raw_to_final"]["hidden_error"]
    assert np.isclose(effect["delta"], -.02) and effect["equal"] == 1
    assert not combined["passes_declared_primary"]
    with pytest.raises(ValueError):
        summarize([row, {**row, "unseen": 0}])
