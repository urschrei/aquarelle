"""Polygons from Matplotlib paths."""

import numpy as np
import pytest
import shapely
from hypothesis import given
from hypothesis import strategies as st
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Wedge
from matplotlib.path import Path
from matplotlib.textpath import TextPath

import aquarelle

FONT = FontProperties(family="DejaVu Sans")


def square(x0, y0, x1, y1, *, clockwise=False) -> np.ndarray:
    ring = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
    return ring[::-1] if clockwise else ring


def path(*rings: np.ndarray) -> Path:
    vertices, codes = [], []
    for ring in rings:
        vertices += [*ring, ring[0]]
        codes += [Path.MOVETO] + [Path.LINETO] * (len(ring) - 1) + [Path.CLOSEPOLY]
    return Path(vertices, codes)


@pytest.mark.parametrize(("letter", "holes"), [("o", [1]), ("B", [2]), ("l", [0])])
def test_letters_keep_their_holes(letter, holes):
    shape = aquarelle.shape_from_path(TextPath((0, 0), letter, size=10, prop=FONT))
    assert shape.is_valid
    assert [len(p.interiors) for p in shape.geoms] == holes


def test_a_ring_inside_a_ring_wound_the_other_way_is_a_hole():
    shape = aquarelle.shape_from_path(
        path(square(0, 0, 4, 4), square(1, 1, 3, 3, clockwise=True))
    )
    assert shape.area == pytest.approx(12)


def test_a_ring_inside_a_ring_wound_the_same_way_is_filled():
    shape = aquarelle.shape_from_path(path(square(0, 0, 4, 4), square(1, 1, 3, 3)))
    assert shape.area == pytest.approx(16)
    assert len(shape.geoms[0].interiors) == 0


def test_rings_that_cross_are_joined():
    shape = aquarelle.shape_from_path(path(square(0, 0, 2, 2), square(1, 1, 3, 3)))
    assert len(shape.geoms) == 1
    assert shape.area == pytest.approx(7)


def test_a_ring_that_crosses_itself_fills_where_it_winds():
    # A pentagram winds twice round its centre, so the centre is filled.
    angles = np.pi / 2 + np.arange(5) * 4 * np.pi / 5
    star = np.column_stack([np.cos(angles), np.sin(angles)])
    shape = aquarelle.shape_from_path(path(star))
    assert shape.contains(shapely.Point(0, 0))
    assert len(shape.geoms) == 1
    assert len(shape.geoms[0].interiors) == 0


def test_a_run_that_is_not_closed_is_closed():
    open_run = Path([[0, 0], [2, 0], [2, 2], [0, 2]])
    assert aquarelle.shape_from_path(open_run).area == pytest.approx(4)


def test_curves_become_lines():
    shape = aquarelle.shape_from_path(Path.unit_circle())
    assert shape.area == pytest.approx(np.pi, rel=1e-3)


@pytest.mark.parametrize("radius", [1e-3, 1, 1e4])
def test_curves_keep_to_the_circle_at_any_size(radius):
    circle = Path.circle((0, 0), radius)
    shape = aquarelle.shape_from_path(circle)
    xy = np.asarray(shape.geoms[0].exterior.coords)
    r = np.hypot(*xy.T) / radius
    # Matplotlib draws a circle with cubic curves, which stray from it by up
    # to 3e-4 of its radius; the lines stray from the curves by up to 1e-4
    # of the circle's diagonal, under 3e-4 of its radius.
    assert r.max() < 1 + 3e-4
    assert r.min() > 1 - 3e-4 - 3e-4


def test_curves_of_letters_are_smooth():
    shape = aquarelle.shape_from_path(TextPath((0, 0), "o", size=100, prop=FONT))
    # Each quadratic curve of the outline is drawn with several lines.
    assert shapely.get_num_coordinates(shape) > 100


def test_a_vertex_that_is_not_finite_ends_its_run():
    shape = aquarelle.shape_from_path(
        Path([[0, 0], [4, 0], [4, 4], [np.nan, np.nan], [0, 4], [1, 5], [0, 6]])
    )
    assert shape.area == pytest.approx(8 + 1)


def test_a_wedge_of_a_ring_is_its_area():
    wedge = Wedge((0, 0), 1, 0, 90, width=0.2).get_path()
    area = np.pi / 4 * (1 - 0.8**2)
    assert aquarelle.shape_from_path(wedge).area == pytest.approx(area, rel=1e-3)


@pytest.mark.parametrize(
    "empty",
    [
        Path(np.empty((0, 2))),
        Path([[0, 0], [1, 1]]),
        Path([[0, 0], [1, 1], [2, 2], [0, 0]]),
        Path([[0, 0], [np.nan, 1], [2, 2]]),
    ],
)
def test_a_path_that_fills_nothing_is_empty(empty):
    shape = aquarelle.shape_from_path(empty)
    assert isinstance(shape, shapely.MultiPolygon)
    assert shape.is_empty


rectangles = st.lists(
    st.tuples(
        st.integers(0, 8),
        st.integers(0, 8),
        st.integers(1, 4),
        st.integers(1, 4),
        st.booleans(),
    ),
    min_size=1,
    max_size=6,
)


@given(rectangles)
def test_points_are_inside_where_the_rings_wind_round_them(boxes):
    rings = [
        square(x, y, x + w, y + h, clockwise=clockwise)
        for x, y, w, h, clockwise in boxes
    ]
    shape = aquarelle.shape_from_path(path(*rings))
    assert shape.is_valid
    # Corners are on whole numbers: centres of the half-unit grid are on no edge.
    grid = np.arange(0.25, 13, 0.5)
    x, y = (a.ravel() for a in np.meshgrid(grid, grid))
    winding = np.zeros(len(x), dtype=int)
    for x0, y0, w, h, clockwise in boxes:
        inside = (x > x0) & (x < x0 + w) & (y > y0) & (y < y0 + h)
        winding += np.where(inside, -1 if clockwise else 1, 0)
    np.testing.assert_array_equal(shapely.contains_xy(shape, x, y), winding != 0)
