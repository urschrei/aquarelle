"""Properties of the statistics and shapes of charts (Hypothesis)."""

import itertools

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

import aquarelle as aq
from aquarelle import _stats

mpl.use("agg")

values = st.floats(-1e4, 1e4, allow_nan=False)


def samples(min_size=2, max_size=60):
    return arrays(np.float64, st.integers(min_size, max_size), elements=values)


def spread(x):
    """Whether a sample spreads enough for its statistics to be well posed."""
    return np.ptp(x) > 1e-6 * max(1.0, np.abs(x).max()) and _stats.bw_nrd0(x) > 1e-300


@given(samples(min_size=1))
def test_resolution_is_the_smallest_gap(x):
    got = _stats.resolution(x)
    gaps = np.diff(np.unique(x))
    assert got > 0
    # The smallest gap over sqrt(eps), as ggplot2 4 has it, or 1.
    gaps = gaps[gaps > np.sqrt(np.finfo(float).eps)]
    assert got == (gaps.min() if len(gaps) else 1)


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
def test_densities_are_positive_and_hold_at_most_one(x, adjust):
    assume(spread(x))
    bw = _stats.bw_nrd0(x) * adjust
    grid, d = _stats.kde(x, adjust=adjust, n=256)
    assert (d >= 0).all()
    # Only where the grid is fine enough to integrate the kernels.
    assume(np.diff(grid)[0] < bw / 4)
    assert np.trapezoid(d, grid) <= 1 + 1e-3
    # Over a range wide enough to hold every kernel, nearly all of it.
    lo, hi = x.min() - 8 * bw, x.max() + 8 * bw
    grid, d = _stats.kde(x, adjust=adjust, n=4096, lo=lo, hi=hi)
    assume(np.diff(grid)[0] < bw / 4)
    assert np.trapezoid(d, grid) == pytest.approx(1, rel=1e-3)


@given(samples(max_size=40), st.floats(0.1, 10))
def test_equal_weights_are_no_weights(x, w):
    assume(spread(x))
    want = _stats.kde(x)[1]
    # The FFT's rounding is a few units in the last place of the peak.
    np.testing.assert_allclose(
        _stats.kde(x, np.full(len(x), w))[1], want, rtol=0, atol=1e-13 * want.max()
    )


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
        width = 0.9 * _stats.resolution(np.array(x))
        total = sum(b.area for b in bars._shapes)
        assert total == pytest.approx(width * np.abs(heights).sum(), rel=1e-9, abs=1e-9)
        # Neighbouring bars never overlap.
        if len(bars._shapes) > 1:
            union = bars._shapes[0]
            for b in bars._shapes[1:]:
                assert union.intersection(b).area <= 1e-9 * max(1.0, total)
                union = union.union(b)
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
        area = aq.fill_between(ax, x, hi, lo)
        order = np.argsort(x)
        want = np.trapezoid((hi - lo)[order], x[order])
        assert area._shapes[0].area == pytest.approx(want, rel=1e-9, abs=1e-6)
    finally:
        plt.close(fig)


@given(
    st.lists(st.integers(-50, 50).map(lambda i: i / 4), min_size=2, max_size=12),
    st.data(),
    st.booleans(),
)
def test_stacked_areas_tile_without_overlap(x, data, reverse):
    # Areas on shared positions, some missing: as ggplot2 stacks them, at
    # each position they cover from the sum of the negatives to the sum of
    # the positives, each once.
    x = np.array(x)
    k = data.draw(st.integers(2, 4))
    series = []
    for _ in range(k):
        y = data.draw(
            arrays(np.float64, len(x), elements=st.integers(-20, 20).map(float))
        )
        keep = data.draw(arrays(bool, len(x)))
        series.append((x[keep], y[keep]))
    stacked = _stats.stack_areas(_stats.align_areas(series), reverse=reverse)
    spans = {}
    for area in stacked:
        if area is None:
            continue
        at, lo, hi = area
        assert (lo <= hi).all()
        for p, a, b in zip(at, lo, hi, strict=True):
            spans.setdefault(p, []).append((a, b))
    for here in spans.values():
        here.sort()
        tol = 1e-9 * max(1.0, *(abs(v) for span in here for v in span))
        # None overlaps another, and they leave no gap, about 0.
        for (_, top), (bottom, _) in itertools.pairwise(here):
            assert bottom >= top - tol
        lo, hi = here[0][0], max(b for _, b in here)
        assert lo <= tol and hi >= -tol
        assert sum(b - a for a, b in here) == pytest.approx(hi - lo, abs=tol)
