"""Temporal errors distinguish movement from accurate static placement."""

import numpy as np
import pytest

from projects.motionrig.motion_audit import displacement_errors


def test_displacement_is_invariant_to_bind_offset_and_reports_collapsed_matches():
    rest = np.array([[0, 0, 0], [0, 0, 5]])
    pose = np.stack([rest, rest + [1, 0, 0]])
    scores = displacement_errors(rest[:1], pose[:, :1] + 2, rest, pose, 5)
    assert scores["step_error"] == 0
    assert scores["stationary_step_error"] == 0.2
    assert scores["unique_match_fraction"] == 0.5
    scores = displacement_errors(rest, np.stack([rest, rest]), rest, pose, 5)
    assert scores["step_error"] == 0.2
    assert scores["centered_step_error"] == 0
    pose[1, 1, 0] = -1
    scores = displacement_errors(rest, np.stack([rest, rest]), rest, pose, 5)
    assert scores["centered_step_error"] == scores["stationary_centered_step_error"] == 0.2
    with pytest.raises(ValueError, match="synchronized"):
        displacement_errors(rest, pose[:1], rest, pose, 5)
