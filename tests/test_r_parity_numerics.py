"""R's numerics as the brush uses them: outputs equal R's, bit for bit."""

import numpy as np
import pytest

from aquarelle import _rstats
from aquarelle._rstats import (
    approx,
    long_double_add,
    long_double_cumsum,
    r_mean,
    seq_by,
    spline,
)


def vec(values) -> np.ndarray:
    """Return a numeric vector from the manifest, where NaN and NA are strings."""
    values = values if isinstance(values, list) else [values]
    return np.array(
        [np.nan if v in ("NaN", "NA", None) else v for v in values], dtype=np.float64
    )


@pytest.fixture(params=["native", "exact"])
def long_double(request, monkeypatch):
    """Run with NumPy's long double, and with the exact fallback."""
    if request.param == "native" and not _rstats.NATIVE_LONG_DOUBLE:
        pytest.skip("NumPy's long double is not x87 extended precision here")
    monkeypatch.setattr(_rstats, "NATIVE_LONG_DOUBLE", request.param == "native")


def test_seq_by_matches_r(meta):
    for k in meta["seq_cases"]:
        np.testing.assert_array_equal(
            seq_by(k["from"], k["to"], k["by"]), vec(k["out"])
        )


@pytest.mark.usefixtures("long_double")
def test_approx_and_spline_match_r(meta):
    # Some cases have unsorted or tied x, averaged with R's mean().
    for k in meta["approx_cases"]:
        x, y, xout = vec(k["x"]), vec(k["y"]), vec(k["xout"])
        np.testing.assert_array_equal(approx(x, y, xout), vec(k["linear"]))
        np.testing.assert_array_equal(spline(x, y, xout), vec(k["spline"]))


def test_spline_matches_r_at_knots_and_beyond(meta, r):
    for k in meta["spline_cases"]:
        got = spline(vec(k["x"]), vec(k["y"]), vec(k["xout"]))
        np.testing.assert_array_equal(got, vec(k["out"]))
    s = meta["spline"]
    np.testing.assert_array_equal(
        spline(vec(s["x"]), vec(s["y"]), vec(s["xout"])), r("spline_fmm").ravel()
    )


@pytest.mark.usefixtures("long_double")
def test_long_double_sums_match_r(meta):
    k = meta["long_double"]
    np.testing.assert_array_equal(long_double_cumsum(vec(k["terms"])), vec(k["cumsum"]))
    np.testing.assert_array_equal(
        long_double_add(vec(k["a"]), vec(k["b"])), vec(k["row_sums"])
    )
    got = [r_mean(vec(g)) for g in k["groups"]]
    np.testing.assert_array_equal(got, vec(k["means"]))
