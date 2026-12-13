"""Neutral calibration must discard proposal poses and retain a shared rest skeleton."""

from dataclasses import replace

import numpy as np
import pytest

from projects.motionrig.eval_video_fit import _surface
from projects.motionrig.fit_glb import calibrate_skin
from projects.motionrig.raster import make_motion_filmstrip
from projects.motionrig.schema import parse_prediction, serialize_prediction
from projects.motionrig.tests.test_verifier import _make_capsule_biped
from projects.motionrig.video_fit import film_masks, initialize_animation


def test_skin_uses_only_calibration_poses():
    joints, pivots, parents, vertices, faces, spec = _make_capsule_biped()
    proposal = initialize_animation(vertices, parse_prediction(serialize_prediction(joints, spec)))
    poses = _surface(vertices, parents, proposal)
    film = make_motion_filmstrip(poses, faces, np.arange(len(poses)), panel_size=144)
    mask = film_masks(film, len(poses))
    clips = [mask, mask[:, ::-1]]
    kwargs = {"device": "cpu", "pose_steps": 2, "skin_steps": 2}
    neutral, skin = calibrate_skin(vertices, faces, parents, proposal, clips, **kwargs)
    altered = replace(proposal, rotations=proposal.rotations[::-1].copy(), roots=proposal.roots + 100)
    repeated_neutral, repeat = calibrate_skin(vertices, faces, parents, altered, clips, **kwargs)
    np.testing.assert_array_equal(neutral.rotations, repeated_neutral.rotations)
    np.testing.assert_array_equal(neutral.roots, repeated_neutral.roots)
    # Multithreaded float32 gradient accumulation can differ in the final digits.
    np.testing.assert_allclose(skin.weights, repeat.weights, atol=1e-4)
    np.testing.assert_allclose(skin.pivots, pivots)
    np.testing.assert_allclose(neutral.weights, proposal.weights)
    np.testing.assert_allclose(skin.weights.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(skin.rotations, np.broadcast_to(np.eye(3), skin.rotations.shape))
    with pytest.raises(ValueError, match="boolean"):
        calibrate_skin(vertices, faces, parents, proposal, [mask.astype(int)], **kwargs)
