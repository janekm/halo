"""One independent unit per character, including when valid seed counts differ."""

import numpy as np
import pytest

from projects.motionrig.paired_report import paired_effect


def test_unequal_repeats_have_equal_character_weight():
    report = paired_effect([("a", 0, 2), ("a", 0, 4), ("b", 2, 1)])
    assert report["characters"] == 2
    assert report["observations"] == 3
    assert report["delta"] == 1
    assert report["lower"] == report["higher"] == 1
    np.testing.assert_equal(report["bootstrap_95"], [-1, 3])


def test_nonfinite_or_empty_observations_fail():
    with pytest.raises(ValueError, match="finite"):
        paired_effect([("a", 1, np.nan)])
    with pytest.raises(ValueError, match="No matched"):
        paired_effect([])
