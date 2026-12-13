"""Checks for unpainted camera input and the replication split."""

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from projects.motionrig.matte_study import contrasts, jpeg
from projects.motionrig.matte_tracks import align, follow, render, track
from projects.motionrig.rig_selection import partition
from projects.motionrig.rignet_capture import sample
from projects.motionrig.topology_report import METRICS, summarize


def test_matte_tracks_translation_without_depth_or_colour():
    x = np.random.default_rng(18).normal(size=(80, 3))
    x /= np.linalg.norm(x, axis=1)[:, None]
    faces = ConvexHull(x).simplices
    shift = np.array([.075, -.048, .06])
    frames = x[None] + shift * np.linspace(.25, 1, 4)[:, None, None]
    images = render(x, faces, frames)
    assert images.shape == (2, 4, 256, 256) and images.dtype == np.uint8
    m = np.arange(len(x))
    observed, confidence = track(x, faces, m, images[:, None])
    for k in range(3):
        good = confidence[0, :, k] > .75
        assert good.sum() > 15
        assert np.median(observed[0, good, k] - x[good, k]) == pytest.approx(shift[k], abs=.006)
    same, quality = align(x, faces, m, images[:, -1:], frames[-1:])
    assert quality.mean() > .25
    np.testing.assert_allclose(same, frames[-1:], atol=.001)
    with pytest.raises(ValueError, match="greyscale"):
        track(x, faces, m, images[:, None, :, :, :, None], zoom=.68)
    challenged = jpeg(render(x, faces, frames, key=(.18, .74, .65)))
    assert challenged.dtype == np.uint8 and challenged.shape == images.shape
    assert np.mean(np.abs(challenged.astype(float) - images)) > 1.


def test_invalid_optical_flow_has_zero_weight():
    blank = np.full((64, 64), 28, dtype=np.uint8)
    points = np.array([[16, 16], [40, 48]], dtype=np.float32)
    flow, quality = follow(blank, [blank, blank], points)
    np.testing.assert_array_equal(quality, np.zeros(2))
    np.testing.assert_array_equal(flow, np.zeros((2, 2)))


def test_calibration_from_rest_leaves_scoring_motions_untouched():
    x = np.array([[0., 0., 0.], [0., 0., 1.], [1., 0., 1.]])
    model = {"vertices": x, "parents": [-1, 0], "joints": x[:2], "weights": np.eye(2)[[0, 1, 1]]}
    start = sample("1", model, "calibration", fraction=0.)
    np.testing.assert_allclose(start, np.broadcast_to(x, start.shape))
    np.testing.assert_array_equal(sample("1", model, "calibration"), sample("1", model, "calibration", fraction=1.))
    with pytest.raises(ValueError, match="calibration"):
        sample("1", model, "fast", fraction=.5)


def test_replication_excludes_the_full_previous_screen():
    files = [str(i) for i in range(2703)]
    old, candidates, _ = partition(files, files[:270])
    reserved, fresh, sizes = partition(files[::-1], files[:270], confirmation=True)
    assert reserved == old + candidates and len(reserved) == 1670
    assert not set(reserved).intersection(fresh) and len(fresh) == 384
    assert sizes == {"confirmation": 256}


def test_primary_candidate_and_failed_generation_are_explicit():
    baseline = dict.fromkeys(METRICS, 1.)
    baseline["reference_travel"] = 1.
    better = {**baseline, "hidden_error": .85, "j2j": .9}
    methods = {"raw": baseline, "final": baseline, "static_fit": better}
    row = {"methods": methods, "unseen": 20, "reference_joints": 10}
    failure = {"failure": "generation", "rigid": baseline, "unseen": 20, "reference_joints": 10}
    pairs = (("raw", "final"), ("raw", "static_fit"))
    rows = [row] * 10 + [failure]
    assert not summarize(rows, pairs=pairs)["passes_declared_primary"]
    result = summarize(rows, pairs=pairs, candidate="static_fit")
    assert result["passes_declared_primary"]
    assert result["paired"]["raw_to_static_fit"]["hidden_error"]["equal"] == 1


def test_second_seed_retains_every_predeclared_comparison():
    pairs = contrasts("confirmation", repeat=True)
    assert set(pairs) <= set(contrasts("confirmation"))
    assert {new for _, new in pairs} == {"static_fit"}
    assert {old for old, _ in pairs} == {"raw", "static", "static_paint", "static_smooth"}
    with pytest.raises(ValueError, match="confirmation"):
        contrasts("test", repeat=True)
