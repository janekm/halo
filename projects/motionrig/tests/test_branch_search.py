"""Large rotations should be recoverable from two silhouettes without joint labels."""

from dataclasses import replace

import numpy as np
import pytest

from projects.motionrig.branch_search import search_branches
from projects.motionrig.eval_video_fit import _surface
from projects.motionrig.raster import make_motion_filmstrip
from projects.motionrig.schema import parse_prediction, serialize_prediction
from projects.motionrig.tests.test_verifier import _make_capsule_biped
from projects.motionrig.video_fit import film_masks, initialize_animation


def test_discrete_swing_from_rest():
    joints, pivots, parents, vertices, faces, spec = _make_capsule_biped()
    prediction = parse_prediction(serialize_prediction(joints, spec))
    initial = initialize_animation(vertices, prediction)
    initial.rotations[:] = np.eye(3)
    initial.roots[:] = pivots[0]
    raised = initial.rotations.copy()
    raised[1:-1, [3, 4]] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
    target = _surface(vertices, parents, replace(initial, rotations=raised))
    film = make_motion_filmstrip(target, faces, np.arange(len(target)), panel_size=144)
    masks = film_masks(film, len(target))
    result = search_branches(vertices, faces, parents, initial, masks)
    actual = _surface(vertices, parents, result)
    assert np.linalg.norm(actual - target) < np.linalg.norm(vertices - target) * 0.75
    np.testing.assert_array_equal(initial.rotations, np.broadcast_to(np.eye(3), raised.shape))
    np.testing.assert_array_equal(result.pivots, pivots)
    np.testing.assert_array_equal(result.weights, initial.weights)
    np.testing.assert_allclose(np.linalg.det(result.rotations), 1, atol=1e-6)
    masks[:, 2] = False
    with pytest.raises(ValueError, match="Missing silhouettes"):
        search_branches(vertices, faces, parents, initial, masks)
