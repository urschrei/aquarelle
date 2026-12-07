"""Properties of R's numerics (Hypothesis)."""

import math

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from aquarelle import _rstats
from aquarelle._rstats import (
    approx,
    long_double_add,
    long_double_product,
    long_double_cumsum,
    r_mean,
    seq_by,
)

finite = st.floats(allow_nan=False, allow_infinity=False, width=64)
spread = st.builds(math.ldexp, st.floats(-1, 1), st.integers(-80, 80))

native = pytest.mark.skipif(
    not _rstats.NATIVE_LONG_DOUBLE,
    reason="NumPy's long double is not x87 extended precision here",
)


def exact(f, *args):
    """Run ``f`` with the Fraction emulation instead of NumPy's long double."""
    saved = _rstats.NATIVE_LONG_DOUBLE
    _rstats.NATIVE_LONG_DOUBLE = False
    try:
        return f(*args)
    finally:
        _rstats.NATIVE_LONG_DOUBLE = saved


@native
@given(st.lists(spread, min_size=1, max_size=40))
def test_exact_long_double_sums_agree_with_x87(terms):
    x = np.array(terms)
    np.testing.assert_array_equal(exact(long_double_cumsum, x), long_double_cumsum(x))
    assert exact(r_mean, x) == r_mean(x)


@native
@given(spread, spread)
def test_exact_long_double_add_agrees_with_x87(a, b):
    a, b = np.array([a]), np.array([b])
    np.testing.assert_array_equal(exact(long_double_add, a, b), long_double_add(a, b))


@given(st.lists(finite, min_size=1, max_size=20))
def test_mean_of_equal_values_is_that_value(values):
    assert r_mean(np.full(5, values[0])) == values[0]


@given(st.floats(-1e6, 1e6), st.floats(0, 1e4), st.floats(1e-2, 1e3))
def test_seq_by_steps_up_to_stop(start, length, by):
    stop = start + length
    x = seq_by(start, stop, by)
    assert x[0] == start
    assert np.all(x <= stop)
    assert np.all(np.diff(x) >= 0)
    # The last value is within one step (and R's 1e-10 fuzz) of stop.
    assert stop - x[-1] < by * (1 + 1e-9)


@given(st.floats(-1e3, 1e3), st.floats(-1e3, 1e3), st.data())
def test_approx_reproduces_lines(a, b, data):
    x = np.sort(
        np.array(
            data.draw(
                st.lists(st.floats(-100, 100), min_size=2, max_size=10, unique=True)
            )
        )
    )
    xout = np.array(data.draw(st.lists(st.floats(-120, 120), max_size=10)))
    got = approx(x, a + b * x, xout)
    inside = (xout >= x[0]) & (xout <= x[-1])
    assert np.all(np.isnan(got[~inside]))
    np.testing.assert_allclose(
        got[inside], a + b * xout[inside], rtol=1e-9, atol=1e-9 * (1 + abs(b) * 100)
    )


@given(st.floats(-1e3, 1e3))
def test_seq_by_refuses_wrong_sign(start):
    assume(start != 0)
    with pytest.raises(ValueError, match="sign"):
        seq_by(0.0, start, -start)


def test_long_double_product_overflows_to_infinity():
    assert exact(long_double_product, 1e200, 1e200) == math.inf
    assert exact(long_double_product, -1e200, 1e200) == -math.inf
