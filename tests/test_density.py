"""The density of points on the page, and the paint that shows it."""

import matplotlib as mpl
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from aquarelle._density import (
    GAUSS_COEF,
    auto_vmax,
    density_paint,
    displaced,
    point_density,
)
from aquarelle._r import INTEGER_MAX
from aquarelle._raster import Frame

r_int = st.integers(-INTEGER_MAX, INTEGER_MAX)


def square(n: int, cell: float, xmin: float = 0.0) -> Frame:
    """Return a frame of ``n`` by ``n`` cells from ``(xmin, xmin)``."""
    side = n * cell
    return Frame(
        cell=cell,
        rows=n,
        cols=n,
        xmin=xmin,
        xmax=xmin + side,
        ymin=xmin,
        ymax=xmin + side,
    )


def centre(frame: Frame, row: int, col: int) -> np.ndarray:
    """Return the centre of a cell of ``frame``, in mm."""
    return np.array(
        [
            frame.xmin + (col + 0.5) * frame.cell,
            frame.ymax - (row + 0.5) * frame.cell,
        ]
    )


def test_a_point_adds_maplibres_gaussian():
    frame = square(41, 0.5)
    density = point_density(frame, centre(frame, 20, 20)[None], np.array([2.0]), 4.0)
    assert density[20, 20] == pytest.approx(2 * GAUSS_COEF)
    # Along a row and a diagonal, out to the radius, and nothing past it.
    for k in range(9):
        d = k * 0.5 / 4.0
        assert density[20, 20 + k] == pytest.approx(
            2 * GAUSS_COEF * np.exp(-4.5 * d * d)
        )
        assert density[20 + k, 20 + k] == pytest.approx(
            2 * GAUSS_COEF * np.exp(-9 * d * d)
        )
    assert density[20, 29] == density[29, 20] == 0
    assert density.sum() > 0


points = st.lists(
    st.tuples(st.floats(-2, 12), st.floats(-2, 12)), min_size=1, max_size=30
).map(np.array)


@given(points, st.data())
def test_density_adds_up_the_weights(xy, data):
    frame = square(20, 0.5)
    n = len(xy)
    w1, w2 = (data.draw(arrays(float, n, elements=st.floats(0, 10))) for _ in range(2))
    scale = data.draw(st.floats(0, 5))
    one, two = (point_density(frame, xy, w, 2.0) for w in (w1, w2))
    np.testing.assert_allclose(
        point_density(frame, xy, w1 + w2, 2.0), one + two, atol=1e-9
    )
    np.testing.assert_allclose(
        point_density(frame, xy, scale * w1, 2.0), scale * one, atol=1e-9
    )


@given(st.integers(0, 9), st.integers(0, 9), st.floats(0.6, 3))
def test_density_is_the_same_at_any_resolution(row, col, radius):
    # A point at a cell's centre in both grids: at those centres the coarse
    # grid shares, the density is the same.
    coarse, fine = square(10, 0.5), square(30, 0.5 / 3)
    xy = centre(coarse, row, col)[None]
    a = point_density(coarse, xy, np.ones(1), radius)
    b = point_density(fine, xy, np.ones(1), radius)
    np.testing.assert_allclose(a, b[1::3, 1::3], atol=1e-12)


def test_points_outside_the_frame_add_nothing():
    frame = square(10, 1.0)
    xy = np.array([[-50.0, 5.0], [5.0, 50.0], [np.nan, 5.0]])
    density = point_density(frame, xy, np.ones(3), 3.0)
    assert not density.any()


@given(
    arrays(float, (6, 7), elements=st.floats(0, 100)),
    arrays(float, (6, 7), elements=st.floats(-3, 3)),
    arrays(float, (6, 7), elements=st.floats(-3, 3)),
)
def test_displacing_a_field_stays_within_its_values(field, dx, dy):
    moved = displaced(field, dx, dy)
    assert moved.min() >= 0
    assert moved.max() <= field.max() + 1e-9
    np.testing.assert_allclose(displaced(field, 0 * dx, 0 * dy), field)


def test_auto_vmax_takes_a_high_percentile_of_the_painted_cells():
    assert auto_vmax(np.zeros((4, 4))) == 1
    assert auto_vmax(np.full((4, 4), 0.3)) == pytest.approx(0.3)
    density = np.zeros((100, 100))
    density[:10, :10] = np.linspace(1, 2, 100).reshape(10, 10)
    # The empty cells and the faint ones count for nothing.
    density[50:, :] = 1e-4
    assert auto_vmax(density) == pytest.approx(np.percentile(density[:10, :10], 99))


LOOK = {
    "opacity": 0.8,
    "fade": 0.1,
    "pooling": 0.25,
    "pooling_size": 40,
    "wobble": 4,
    "wobble_size": 20,
    "granulation": 0.35,
    "grain_size": 2,
}


@given(r_int)
def test_paint_leaves_empty_cells_clear_and_stays_in_range(seed):
    frame = square(60, 0.25)
    xy = np.array([centre(frame, 30, 30), centre(frame, 20, 35)])
    density = point_density(frame, xy, np.ones(2), 3.0)
    rgba = density_paint(
        density, mpl.colormaps["viridis"], vmax=GAUSS_COEF, seed=seed, **LOOK
    )
    assert rgba.shape == (*frame.shape, 4)
    assert ((rgba >= 0) & (rgba <= 1)).all()
    # Far from the points, past the radius and the strays, no paint.
    # The points reach rows 18 and 8, and the strays 4 cells past them.
    assert not rgba[:3, :, 3].any()
    assert rgba[30, 30, 3] > 0


def test_paint_fades_in_whatever_the_colormap():
    density = np.linspace(0, 1, 101)[None, :]
    flat = {**LOOK, "pooling": 0, "wobble": 0, "granulation": 0}
    opaque = mpl.colormaps["viridis"]
    rgba = density_paint(density, opaque, vmax=1, seed=1, **flat)
    np.testing.assert_allclose(rgba[0, :11, 3], 0.8 * np.linspace(0, 1, 11))
    np.testing.assert_allclose(rgba[0, 10:, 3], 0.8)
    # With no fade, the colormap's own opacity decides, as MapLibre's does.
    rgba = density_paint(density, opaque, vmax=1, seed=1, **{**flat, "fade": 0})
    np.testing.assert_allclose(rgba[0, :, 3], 0.8)
    # Past vmax, the colour is the colormap's last.
    rgba = density_paint(2 * density, opaque, vmax=1, seed=1, **flat)
    np.testing.assert_allclose(rgba[0, 60:, :3], np.tile(opaque(1.0)[:3], (41, 1)))


def test_the_same_seed_paints_the_same():
    density = point_density(square(30, 0.5), np.array([[7.0, 7.0]]), np.ones(1), 4.0)
    paint = [
        density_paint(density, mpl.colormaps["magma"], vmax=0.3, seed=s, **LOOK)
        for s in (5, 5, 6)
    ]
    np.testing.assert_array_equal(paint[0], paint[1])
    assert not np.array_equal(paint[0], paint[2])


@pytest.mark.parametrize(
    ("name", "value"),
    [("vmax", 0), ("opacity", 1.5), ("fade", -0.1), ("wobble_size", 0)],
)
def test_bad_settings_are_refused(name, value):
    args = {**LOOK, "vmax": 1, name: value}
    with pytest.raises(ValueError, match=name):
        density_paint(np.zeros((3, 3)), mpl.colormaps["viridis"], seed=1, **args)
