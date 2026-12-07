"""Hachure tracing: limits of its settings."""

import numpy as np
import pytest

from aquarelle._core import hachure_trace
from aquarelle._hachure import hachure_lines


def ramp():
    x = np.arange(20.0)
    return np.tile(100 - 10 * x, (12, 1))


def test_lines_longer_than_any_line_can_be_give_none():
    assert len(hachure_lines(ramp(), 1, min_length=1e300)) == 0
    assert len(hachure_lines(ramp(), 1, min_length=1e300, step=1e-300)) == 0
    assert len(hachure_lines(ramp(), 1)) > 0


@pytest.mark.parametrize("max_steps", [1e30, 2**31, -1, 2.5])
def test_max_steps_is_an_r_integer(max_steps):
    with pytest.raises(ValueError, match="max_steps"):
        hachure_lines(ramp(), 1, max_steps=max_steps)


@pytest.mark.parametrize(
    "separation", [1e-300, 10 / 2**32, 10 / 2**33, 10 / (2**32 + 1)]
)
def test_too_many_blocks_is_out_of_memory(separation):
    ones = np.ones((10, 10))
    with pytest.raises(MemoryError):
        hachure_trace(
            ones,
            ones,
            np.zeros((10, 10)),
            np.array([1.5]),
            np.array([1.5]),
            separation,
            0.5,
            10,
            1,
        )
