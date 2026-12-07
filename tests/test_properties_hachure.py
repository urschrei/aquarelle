"""Properties of hachure lines (Hypothesis)."""

import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from scipy.ndimage import correlate

from aquarelle._hachure import (
    auto_exaggeration,
    hachure_lines,
    light_weight,
    slope_field,
    smooth_heights,
)
from aquarelle._r import INTEGER_MAX

seeds = st.integers(-INTEGER_MAX, INTEGER_MAX)


@st.composite
def surfaces(draw, min_side=1):
    """Hills of random shape, some cells unknown, sometimes coarse steps."""
    rows = draw(st.integers(min_side, 24))
    cols = draw(st.integers(min_side, 24))
    z = draw(
        arrays(
            np.float64,
            (rows, cols),
            elements=st.floats(-500, 3000, allow_subnormal=False),
        )
    )
    unknown = draw(arrays(bool, (rows, cols)))
    # Heights to the micrometre; near 1e-154 a gradient's square is
    # subnormal, which test_slope_field_points_downhill_at_a_slope covers.
    z = np.round(z / 100) * 100 if draw(st.booleans()) else np.round(z, 6)
    return np.where(unknown & draw(st.booleans()), np.nan, z)


def blocks(x, y, separation, shape):
    rows = int(np.ceil(shape[0] / separation))
    cols = int(np.ceil(shape[1] / separation))
    row = np.maximum(np.minimum(rows, rows - np.floor(y / separation)), 1)
    col = np.minimum(cols, np.floor(x / separation) + 1)
    return set(zip(row.astype(int).tolist(), col.astype(int).tolist(), strict=True))


@given(
    surfaces(),
    st.floats(0.1, 100),
    st.floats(0.6, 4),
    st.floats(0, 30),
    st.floats(0, 6),
    st.floats(0.1, 1.5),
    seeds,
)
def test_lines_run_downhill_apart_and_on_the_grid(
    z, cell, separation, min_slope, min_length, step, seed
):
    kwargs = {
        "separation": separation,
        "min_slope": min_slope,
        "min_length": min_length,
        "step": step,
        "seed": seed,
    }
    lines = hachure_lines(z, cell, **kwargs)
    rows, cols = z.shape
    for a in (lines.x, lines.xend):
        assert np.all((a >= 0) & (a < cols))
    for a in (lines.y, lines.yend):
        assert np.all((a >= 0) & (a < rows))
    assert np.all(lines.slope >= min_slope)
    np.testing.assert_allclose(
        np.hypot(lines.xend - lines.x, lines.yend - lines.y), step, rtol=1e-9
    )
    # Each step goes down the slope of the cell it starts in.
    field = slope_field(z, cell)
    row = rows - 1 - np.floor(lines.y).astype(int)
    col = np.floor(lines.x).astype(int)
    np.testing.assert_allclose(lines.slope, field.slope[row, col], rtol=0)
    _, starts, counts = np.unique(lines.line, return_index=True, return_counts=True)
    assert np.all(np.diff(starts) > 0)
    assert np.all(counts >= max(1, np.ceil(min_length / step)))
    # Lines chain their segments, and keep out of earlier lines' blocks.
    taken: set = set()
    for start, n in zip(starts, counts, strict=True):
        part = slice(start, start + n)
        np.testing.assert_array_equal(lines.xend[part][:-1], lines.x[part][1:])
        np.testing.assert_array_equal(lines.yend[part][:-1], lines.y[part][1:])
        x = np.append(lines.x[part], lines.xend[part][-1])
        y = np.append(lines.y[part], lines.yend[part][-1])
        mine = blocks(x, y, separation, z.shape)
        assert not mine & taken
        taken |= mine
    # The same seed, the same lines.
    again = hachure_lines(z, cell, **kwargs)
    np.testing.assert_array_equal(again.x, lines.x)
    np.testing.assert_array_equal(again.line, lines.line)


@given(
    arrays(
        np.float64,
        st.tuples(st.integers(1, 12), st.integers(1, 12)),
        elements=st.floats(-1e6, 1e6) | st.just(np.nan),
    ),
    st.floats(0.1, 100),
)
def test_slope_field_points_downhill_at_a_slope(z, cell):
    field = slope_field(z, cell)
    known = ~np.isnan(field.slope)
    assert np.all((field.slope[known] > 0) & (field.slope[known] <= 90))
    # A unit direction, except where the gradient's square is subnormal: then,
    # as in R, sqrt() loses precision.
    tan = np.tan(np.radians(field.slope))
    normal = known & (tan * tan >= np.finfo(np.float64).tiny)
    np.testing.assert_allclose(np.hypot(field.dx, field.dy)[normal], 1, rtol=1e-12)
    assert np.all(np.isnan(field.slope[np.isnan(z)]))


@given(surfaces(min_side=2), st.floats(0.5, 50), st.floats(5, 60), st.floats(0.5, 1))
def test_exaggeration_brings_the_quantile_to_the_steep_slope(z, cell, steep, prob):
    k = auto_exaggeration(z, cell, steep, prob)
    slope = slope_field(z, cell).slope
    slope = slope[~np.isnan(slope)]
    if len(slope) == 0 or np.quantile(np.tan(np.radians(slope)), prob) <= 0:
        assert k == 1
        return
    scaled = slope_field(z * k, cell).slope
    scaled = scaled[~np.isnan(scaled)]
    q = np.quantile(np.tan(np.radians(scaled)), prob)
    np.testing.assert_allclose(q, np.tan(np.radians(steep)), rtol=1e-6)


@given(surfaces(), st.floats(0, 5))
def test_smoothing_averages_known_heights(z, sigma):
    out = smooth_heights(z, sigma)
    known = ~np.isnan(z)
    np.testing.assert_array_equal(np.isnan(out), ~known)
    if known.any():
        lo, hi = np.nanmin(z), np.nanmax(z)
        tol = 1e-9 * max(abs(lo), abs(hi), 1)
        assert np.all((out[known] >= lo - tol) & (out[known] <= hi + tol))


@given(surfaces(min_side=2), st.floats(0, 360), st.floats(0, 1), seeds)
def test_light_weight_stays_within_strength(z, bearing, strength, seed):
    lines = hachure_lines(z, 10, min_slope=0, min_length=0, seed=seed)
    w = light_weight(lines, bearing, strength)
    assert np.all((w >= 1 - strength - 1e-12) & (w <= 1 + strength + 1e-12))


@given(surfaces(), st.floats(0, 5))
def test_smoothing_is_the_whole_gaussian_blur(z, sigma):
    # The blur runs along each axis in turn; it must equal the 2-D kernel.
    out = smooth_heights(z, sigma)
    known = ~np.isnan(z)
    if sigma == 0 or not known.any():
        return
    radius = max(1, int(np.ceil(min(3 * sigma, max(z.shape)))))
    offsets = np.arange(-radius, radius + 1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        u = (offsets / sigma) ** 2
    u[radius] = 0
    weights = np.exp(-(u[:, None] + u[None, :]) / 2)
    filled = np.where(known, z, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        want = correlate(filled, weights, mode="constant") / correlate(
            known.astype(np.float64), weights, mode="constant"
        )
    scale = max(1, np.nanmax(np.abs(z)))
    np.testing.assert_allclose(out[known], want[known], rtol=0, atol=1e-12 * scale)
