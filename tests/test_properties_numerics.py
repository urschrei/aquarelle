"""Properties of R's numerics (Hypothesis)."""

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from aquarelle._rstats import approx, seq_by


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
