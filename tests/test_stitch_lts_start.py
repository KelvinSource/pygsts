"""``stitch(handoff="lts_start")``."""

import numpy as np
import pytest

from pygsts import stitch


@pytest.mark.parametrize(
    ("sts_lntts", "kept"),
    [
        ([-12.0, -10.0, -9.0, -8.6, -8.2], 4),  # overlaps the LTS start: keep STS points below it
        ([-12.0, -10.0, -9.0], 3),  # ends before it: keep all
        ([-12.0, -8.5, -8.0], 2),  # has a point exactly at the LTS start: keep it too
    ],
)
def test_lts_start_concatenates_the_branches(sts_lntts, kept):
    lts_lntts = [-8.5, -7.8, -7.2, -6.5]
    sts_g = [0.1 * i for i in range(len(sts_lntts))]
    lts_g = [1.0, 1.5, 2.0, 2.5]
    result = stitch((sts_lntts, sts_g), (lts_lntts, lts_g), handoff="lts_start")
    np.testing.assert_array_equal(result.lntts, sts_lntts[:kept] + lts_lntts)
    np.testing.assert_array_equal(result.g, sts_g[:kept] + lts_g)
    assert result.transition == -8.5


def test_unknown_handoff_rejected():
    with pytest.raises(ValueError, match="handoff must be one of"):
        stitch(([0.0, 1.0], [0.0, 1.0]), ([0.0, 1.0], [0.0, 1.0]), handoff="midpoint")
