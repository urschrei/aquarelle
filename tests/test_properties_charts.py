"""Properties of the statistics and shapes of charts (Hypothesis)."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

import aquarelle as aq
from aquarelle import _charts, _stats

mpl.use("agg")

values = st.floats(-1e4, 1e4, allow_nan=False)


def samples(min_size=2, max_size=60):
    return arrays(np.float64, st.integers(min_size, max_size), elements=values)


def spread(x):
    """Whether a sample spreads enough for its statistics to be well posed:
    its bandwidth must be well above the rounding of its values, or where
    the grid falls, in bandwidths, is itself rounding."""
    size = max(1.0, np.abs(x).max())
    return np.ptp(x) > 1e-6 * size and _stats.bw_nrd0(x) > 1e-6 * size


# Multiples of 1/64, whose variances do not underflow.
@given(
    arrays(
        np.float64,
        st.integers(2, 60),
        elements=st.integers(-(10**6), 10**6).map(lambda i: i / 64),
    ),
    st.integers(-20, 20),
    st.sampled_from([1, -1]),
)
def test_bandwidths_scale_with_the_data(x, k, sign):
    # Powers of 2 scale exactly. R's fallbacks for a sample whose IQR is 0
    # (its sd, then its first value) do not shift with it, so no shift; and
    # a sample of zeros falls back to 1, which does not scale.
    assume(np.any(x))
    a = sign * 2.0**k
    for rule in (_stats.bw_nrd0, _stats.bw_nrd):
        bw = rule(x)
        assert np.isfinite(bw) and bw >= 0
        assert rule(a * x) == pytest.approx(abs(a) * bw, rel=1e-12)
    assert _stats.bw_nrd0(x) > 0


@given(samples(max_size=40), st.floats(0.2, 3))
def test_densities_are_positive_and_hold_one(x, adjust):
    assume(spread(x))
    grid, d = _stats.kde(x, bw_adjust=adjust, gridsize=256)
    assert (d >= 0).all()
    # Eight bandwidths past the values hold all of it, where the grid is
    # fine enough to integrate the kernels.
    grid, d = _stats.kde(x, bw_adjust=adjust, gridsize=4096, cut=8)
    bw = (np.ptp(grid) - np.ptp(x)) / 16
    assume(np.diff(grid)[0] < bw / 4)
    assert np.trapezoid(d, grid) == pytest.approx(1, rel=1e-3)


@given(samples(max_size=40), st.floats(0.1, 10), st.sampled_from(["scott", "nrd0"]))
def test_equal_weights_are_no_weights(x, w, bw_method):
    assume(spread(x))
    want = _stats.kde(x, bw_method=bw_method)[1]
    got = _stats.kde(x, np.full(len(x), w), bw_method=bw_method)[1]
    # The weights' normalisation rounds the covariance in its last places.
    np.testing.assert_allclose(got, want, rtol=1e-7, atol=1e-12 * want.max())


@given(samples(min_size=3, max_size=40), st.floats(-10, 10), st.floats(-1e3, 1e3))
def test_lm_fits_lines_exactly(x, slope, intercept):
    assume(spread(x))
    fit = _stats.fit_lm(x, slope * x + intercept, x)
    scale = max(1.0, np.abs(slope * x).max(), abs(intercept))
    np.testing.assert_allclose(fit.y, slope * x + intercept, atol=1e-7 * scale)
    np.testing.assert_allclose(fit.ymax - fit.ymin, 0, atol=1e-6 * scale)


@given(samples(min_size=3, max_size=40), st.data(), st.floats(0.5, 0.99))
def test_lm_bands_hold_the_line_and_narrow_at_the_mean(x, data, level):
    assume(spread(x))
    y = data.draw(arrays(np.float64, len(x), elements=values))
    at = np.r_[x.min(), x.mean(), x.max()]
    fit = _stats.fit_lm(x, y, at, level=level)
    assert (fit.ymin <= fit.y + 1e-9).all() and (fit.y <= fit.ymax + 1e-9).all()
    half = fit.ymax - fit.ymin
    tol = 1e-9 * max(1.0, half.max())
    assert half[1] <= half[0] + tol and half[1] <= half[2] + tol
    wider = _stats.fit_lm(x, y, at, level=(1 + level) / 2)
    assert ((wider.ymax - wider.ymin) >= half - tol).all()


@given(
    # Gaps under sqrt(eps) are no gaps to ggplot2, whose bars then overlap.
    st.lists(
        st.integers(-6400, 6400).map(lambda i: i / 64),
        min_size=1,
        max_size=20,
        unique=True,
    ),
    st.data(),
)
def test_bars_cover_their_heights(x, data):
    heights = data.draw(arrays(np.float64, len(x), elements=st.floats(-1e3, 1e3)))
    fig, ax = plt.subplots()
    try:
        bars = aq.bar(ax, np.array(x), heights)
        bounds = np.array([b.bounds for b in bars._shapes])
        # Each 0.8 wide, centred on its position, from 0 to its height.
        np.testing.assert_allclose(bounds[:, 2] - bounds[:, 0], 0.8)
        np.testing.assert_allclose((bounds[:, 0] + bounds[:, 2]) / 2, x)
        np.testing.assert_allclose(bounds[:, 1], np.minimum(heights, 0))
        np.testing.assert_allclose(bounds[:, 3], np.maximum(heights, 0))
    finally:
        plt.close(fig)


@given(
    arrays(np.float64, st.integers(2, 30), elements=st.floats(-100, 100), unique=True),
    st.data(),
)
def test_areas_measure_their_integrals(x, data):
    lo = data.draw(arrays(np.float64, len(x), elements=st.floats(-50, 50)))
    hi = lo + data.draw(arrays(np.float64, len(x), elements=st.floats(0, 50)))
    fig, ax = plt.subplots()
    try:
        # In order of x: Matplotlib fills in the order given.
        order = np.argsort(x)
        area = aq.fill_between(ax, x[order], hi[order], lo[order])
        want = np.trapezoid((hi - lo)[order], x[order])
        # An area of nothing is not painted.
        got = sum(shape.area for shape in area._shapes)
        assert got == pytest.approx(want, rel=1e-9, abs=1e-6)
    finally:
        plt.close(fig)


@given(
    st.lists(
        st.integers(-50, 50).map(lambda i: i / 4), min_size=2, max_size=12, unique=True
    ),
    st.data(),
)
def test_stacked_areas_tile_without_overlap(x, data):
    # Areas of values not below 0, stacked as Matplotlib stacks them: each
    # measures its own integral, and together they measure their sum's.
    x = np.sort(x)
    k = data.draw(st.integers(2, 4))
    ys = [
        data.draw(arrays(np.float64, len(x), elements=st.integers(0, 20).map(float)))
        for _ in range(k)
    ]
    # One outline for each series, those of nothing included.
    areas = _charts._matplotlibs("stackplot", x, *ys)
    for area, y in zip(areas, ys, strict=True):
        assert area.is_valid
        # Outlines are rounded to 2^-40 of their extent.
        assert area.area == pytest.approx(np.trapezoid(y, x), rel=1e-9, abs=1e-9)
    union = shapely.union_all(list(areas))
    assert union.area == pytest.approx(
        np.trapezoid(np.sum(ys, axis=0), x), rel=1e-9, abs=1e-9
    )


def winding(rings, points):
    """Return the winding number of each point about rings: how Matplotlib
    fills a path, by the non-zero rule."""
    w = np.zeros(len(points), dtype=int)
    px, py = points[:, :1], points[:, 1:]
    for ring in rings:
        a, b = ring[None, :, :], np.roll(ring, -1, axis=0)[None, :, :]
        cross = (b[..., 0] - a[..., 0]) * (py - a[..., 1]) - (px - a[..., 0]) * (
            b[..., 1] - a[..., 1]
        )
        up = (a[..., 1] <= py) & (b[..., 1] > py) & (cross > 0)
        down = (a[..., 1] > py) & (b[..., 1] <= py) & (cross < 0)
        w += up.sum(axis=1) - down.sum(axis=1)
    return w


@given(
    st.integers(2, 7),
    st.integers(2, 7),
    st.data(),
    st.sampled_from(["neither", "min", "max", "both"]),
)
def test_filled_contours_tile_the_grid_as_matplotlib_fills_it(nx, ny, data, extend):
    # Whole numbers, with levels on and between them, make bands touch
    # themselves and each other at saddles and along cells' edges.
    z = data.draw(arrays(np.float64, (ny, nx), elements=st.integers(0, 6).map(float)))
    missing = data.draw(arrays(bool, (ny, nx), elements=st.booleans()))
    missing &= data.draw(st.booleans())
    levels = data.draw(
        st.lists(
            st.integers(-1, 14).map(lambda i: i / 2),
            min_size=2,
            max_size=6,
            unique=True,
        )
    )
    levels = np.sort(levels)
    # Bands that reach past the values, so that they cover the grid.
    if extend in ("neither", "max"):
        levels = np.r_[-1, levels[levels > -1]]
    if extend in ("neither", "min"):
        levels = np.r_[levels[levels < 7], 7]
    x = np.arange(nx) * 0.75
    y = np.arange(ny) * 1.25
    zm = np.ma.masked_array(z, missing)
    fig = plt.figure()
    try:
        cs = fig.add_subplot().contourf(
            x, y, zm, levels, extend=extend, corner_mask=False
        )
        paths = [_charts._rings(p) for p in cs.get_paths()]
        bands = _charts._areas(paths)
    finally:
        plt.close(fig)
    assert all(band.is_valid for band in bands)
    # A cell is contoured where none of its corners is masked.
    whole = ~(missing[:-1, :-1] | missing[1:, :-1] | missing[:-1, 1:] | missing[1:, 1:])
    want = whole.sum() * 0.75 * 1.25
    total = sum(band.area for band in bands)
    assert total == pytest.approx(want, abs=1e-9)
    assert shapely.union_all(bands).area == pytest.approx(want, abs=1e-9)
    # Holes are holes, and islands in them are islands.
    rng = np.random.default_rng(0)
    points = rng.uniform((0, 0), (x[-1], y[-1]), (200, 2))
    for band, rings in zip(bands, paths, strict=True):
        edges = shapely.boundary(band) if not band.is_empty else shapely.Point()
        near = shapely.distance(shapely.points(points), edges) < 1e-6
        if rings:
            near |= (
                shapely.distance(shapely.points(points), shapely.MultiLineString(rings))
                < 1e-6
            )
        inside = shapely.contains_xy(band, points[:, 0], points[:, 1])
        filled = winding(rings, points) != 0
        assert (inside == filled)[~near].all()
