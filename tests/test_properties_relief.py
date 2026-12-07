"""Properties of elevation sampling (Hypothesis)."""

import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from aquarelle._relief import Elevation, sample_heights


@st.composite
def grids(draw, coarsest=4.0):
    """Draw an elevation and a target grid of points over and around it.

    Target cells are up to ``coarsest`` source cells wide.
    """
    rows, cols = draw(st.integers(1, 12)), draw(st.integers(1, 12))
    res_x, res_y = draw(st.floats(0.5, 50)), draw(st.floats(0.5, 50))
    x0, y0 = draw(st.floats(-1e5, 1e5)), draw(st.floats(-1e5, 1e5))
    bounds = (x0, y0, x0 + cols * res_x, y0 + rows * res_y)
    n, m = draw(st.integers(1, 15)), draw(st.integers(1, 15))
    step_x = res_x * draw(st.floats(0.2, coarsest))
    step_y = res_y * draw(st.floats(0.2, coarsest))
    tx = draw(st.floats(x0 - 2 * res_x, bounds[2])) + np.arange(m) * step_x
    ty = draw(st.floats(y0, bounds[3] + 2 * res_y)) - np.arange(n) * step_y
    x, y = np.meshgrid(tx, ty)
    return (rows, cols), bounds, x, y


def source_cell(bounds, shape, x, y):
    rows, cols = shape
    cx = np.floor((x - bounds[0]) / ((bounds[2] - bounds[0]) / cols))
    cy = np.floor((bounds[3] - y) / ((bounds[3] - bounds[1]) / rows))
    inside = (cx >= 0) & (cx < cols) & (cy >= 0) & (cy < rows)
    return cx, cy, inside


@given(grids(), st.data())
def test_a_point_is_unknown_exactly_when_its_cell_is(grid, data):
    shape, bounds, x, y = grid
    unknown = data.draw(arrays(bool, shape))
    z = np.where(unknown, np.nan, 1.0)
    got = sample_heights(Elevation(z, bounds), x, y)
    cx, cy, inside = source_cell(bounds, shape, x, y)
    known = np.zeros(x.shape, dtype=bool)
    known[inside] = ~unknown[cy[inside].astype(int), cx[inside].astype(int)]
    np.testing.assert_array_equal(~np.isnan(got), known)
    # A level surface stays level, whatever drops out of the weights.
    np.testing.assert_allclose(got[known], 1.0, rtol=1e-12)


@given(grids(coarsest=1), st.floats(-10, 10), st.floats(-10, 10), st.floats(-1e3, 1e3))
def test_planes_are_reproduced_between_centres(grid, a, b, c):
    # Bilinear interpolation is exact for planes. With coarser target cells,
    # GDAL samples a wider tent at whole cells, which is not symmetric about
    # the point, and is not.
    shape, bounds, x, y = grid
    rows, cols = shape
    res_x = (bounds[2] - bounds[0]) / cols
    res_y = (bounds[3] - bounds[1]) / rows
    px = (x - bounds[0]) / res_x
    py = (bounds[3] - y) / res_y
    z = c + a * (np.arange(cols) + 0.5)[None, :] + b * (np.arange(rows) + 0.5)[:, None]
    got = sample_heights(Elevation(z, bounds), x, y)
    inner = (px >= 0.5) & (px <= cols - 0.5) & (py >= 0.5) & (py <= rows - 0.5)
    want = c + a * px + b * py
    scale = 1 + abs(c) + 10 * (abs(a) * cols + abs(b) * rows)
    np.testing.assert_allclose(got[inner], want[inner], rtol=0, atol=1e-9 * scale)


@given(grids(), st.data())
def test_heights_are_means_of_the_heights_in_reach(grid, data):
    shape, bounds, x, y = grid
    rows, cols = shape
    z = data.draw(
        arrays(np.float64, shape, elements=st.floats(-1e3, 1e3) | st.just(np.nan))
    )
    got = sample_heights(Elevation(z, bounds), x, y)
    res_x = (bounds[2] - bounds[0]) / cols
    res_y = (bounds[3] - bounds[1]) / rows
    reach_x = max(1, abs(x[0, 1] - x[0, 0]) / res_x if x.shape[1] > 1 else 1)
    reach_y = max(1, abs(y[1, 0] - y[0, 0]) / res_y if y.shape[0] > 1 else 1)
    px = (x - bounds[0]) / res_x - 0.5
    py = (bounds[3] - y) / res_y - 0.5
    for i, j in zip(*np.nonzero(~np.isnan(got)), strict=True):
        near = z[
            max(0, int(np.floor(py[i, j] - reach_y))) : int(np.ceil(py[i, j] + reach_y))
            + 1,
            max(0, int(np.floor(px[i, j] - reach_x))) : int(np.ceil(px[i, j] + reach_x))
            + 1,
        ]
        lo, hi = np.nanmin(near), np.nanmax(near)
        tol = 1e-9 * (1 + abs(lo) + abs(hi))
        assert lo - tol <= got[i, j] <= hi + tol
