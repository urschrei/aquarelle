"""The thread limit of the compiled kernels."""

import sys

import numpy as np
import pytest

import aquarelle
from aquarelle import _threads


def test_set_threads_returns_the_limit_before(threads_restored):
    aquarelle.set_threads(None)
    assert aquarelle.set_threads(4) is None
    assert aquarelle.set_threads(np.int64(2)) == 4
    assert _threads.THREADS == 2
    assert type(_threads.THREADS) is int
    assert aquarelle.set_threads(None) == 2


@pytest.mark.parametrize("threads", [True, 2.0, "2", [2]])
def test_set_threads_refuses_other_types(threads_restored, threads):
    aquarelle.set_threads(3)
    with pytest.raises(TypeError, match="whole number or None"):
        aquarelle.set_threads(threads)
    assert _threads.THREADS == 3


@pytest.mark.parametrize("threads", [0, -1, sys.maxsize + 1])
def test_set_threads_refuses_numbers_out_of_range(threads_restored, threads):
    aquarelle.set_threads(3)
    with pytest.raises(ValueError, match="between 1 and"):
        aquarelle.set_threads(threads)
    assert _threads.THREADS == 3
