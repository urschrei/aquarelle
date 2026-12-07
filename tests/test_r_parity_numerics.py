"""R's numerics as the brush uses them: ``seq`` equals R's; interpolation is
within rounding of R's."""

import numpy as np

from aquarelle._rstats import approx, seq_by, spline


def vec(values) -> np.ndarray:
    """Return a numeric vector from the manifest, where NaN and NA are strings."""
    values = values if isinstance(values, list) else [values]
    return np.array(
        [np.nan if v in ("NaN", "NA", None) else v for v in values], dtype=np.float64
    )


def test_seq_by_matches_r(meta):
    for k in meta["seq_cases"]:
        np.testing.assert_array_equal(
            seq_by(k["from"], k["to"], k["by"]), vec(k["out"])
        )


def close(got, want):
    np.testing.assert_allclose(
        got, want, rtol=1e-12, atol=1e-12 * np.nanmax(np.abs(want))
    )


def test_approx_and_spline_match_r(meta):
    # Some cases have unsorted or tied x, averaged as R's mean() does.
    for k in meta["approx_cases"]:
        x, y, xout = vec(k["x"]), vec(k["y"]), vec(k["xout"])
        close(approx(x, y, xout), vec(k["linear"]))
        close(spline(x, y, xout), vec(k["spline"]))


def test_spline_matches_r_at_knots_and_beyond(meta, r):
    # Without ties, the spline follows R's arithmetic exactly.
    for k in meta["spline_cases"]:
        got = spline(vec(k["x"]), vec(k["y"]), vec(k["xout"]))
        np.testing.assert_array_equal(got, vec(k["out"]))
    s = meta["spline"]
    np.testing.assert_array_equal(
        spline(vec(s["x"]), vec(s["y"]), vec(s["xout"])), r("spline_fmm").ravel()
    )
