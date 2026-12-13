"""The density of points on the page, and the paint that shows it."""

import io
import pickle

import matplotlib as mpl
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from aquarelle import DensityPaint, point_density
from aquarelle._artist import Painted
from aquarelle._density import (
    GAUSS_COEF,
    auto_vmax,
    density_paint,
    displaced,
    density_grid,
)
from aquarelle._r import INTEGER_MAX
from aquarelle._raster import Frame

mpl.use("agg")
import matplotlib.pyplot as plt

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
    density = density_grid(frame, centre(frame, 20, 20)[None], np.array([2.0]), 4.0)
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
    one, two = (density_grid(frame, xy, w, 2.0) for w in (w1, w2))
    np.testing.assert_allclose(
        density_grid(frame, xy, w1 + w2, 2.0), one + two, atol=1e-9
    )
    np.testing.assert_allclose(
        density_grid(frame, xy, scale * w1, 2.0), scale * one, atol=1e-9
    )


@given(st.integers(0, 9), st.integers(0, 9), st.floats(0.6, 3))
def test_density_is_the_same_at_any_resolution(row, col, radius):
    # A point at a cell's centre in both grids: at those centres the coarse
    # grid shares, the density is the same.
    coarse, fine = square(10, 0.5), square(30, 0.5 / 3)
    xy = centre(coarse, row, col)[None]
    a = density_grid(coarse, xy, np.ones(1), radius)
    b = density_grid(fine, xy, np.ones(1), radius)
    np.testing.assert_allclose(a, b[1::3, 1::3], atol=1e-12)


def test_points_outside_the_frame_add_nothing():
    frame = square(10, 1.0)
    xy = np.array([[-50.0, 5.0], [5.0, 50.0], [np.nan, 5.0]])
    density = density_grid(frame, xy, np.ones(3), 3.0)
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
    density = density_grid(frame, xy, np.ones(2), 3.0)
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
    density = density_grid(square(30, 0.5), np.array([[7.0, 7.0]]), np.ones(1), 4.0)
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


# The artist.

PX = np.array([0.5, 1.0, 1.2, 2.0, 2.5, 1.5])
PY = np.array([0.5, 1.0, 0.8, 2.0, 2.6, 1.5])


def on_axes(artist):
    fig, ax = plt.subplots(figsize=(3, 2.5), dpi=40)
    ax.add_artist(artist)
    ax.set(xlim=(-0.5, 3.5), ylim=(-0.5, 3.5))
    return fig, ax


def render(fig) -> np.ndarray:
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)
    return plt.imread(buf)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_points_missing_a_coordinate_or_a_weight_are_left_out():
    x = np.array([0.0, np.nan, 1.0, 2.0, 3.0])
    w = np.array([1.0, 1.0, np.nan, 0.0, 2.0])
    layer = DensityPaint(x, np.ones(5), w, seed=1)
    assert len(layer._shapes) == 2
    np.testing.assert_array_equal(layer._weights, [1.0, 2.0])


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"y": [1.0, 2.0]}, ValueError, "same length"),
        ({"weights": [1.0, 2.0]}, ValueError, "one value per point"),
        ({"weights": -np.ones(6)}, ValueError, "0 or more"),
        ({"vmax": "most"}, ValueError, "'auto'"),
        ({"vmax": 0}, ValueError, "vmax"),
        ({"radius": 0}, ValueError, "radius"),
        ({"opacity": [0.5, 0.6]}, (TypeError, ValueError), None),
        ({"x": ["a"] * 6}, TypeError, "numbers"),
    ],
)
def test_bad_arguments_are_refused(kwargs, error, match):
    with pytest.raises(error, match=match):
        DensityPaint(**{"x": PX, "y": PY, **kwargs})


def test_the_paint_shows_where_the_points_are():
    fig, ax = on_axes(DensityPaint(PX, PY, radius=4, opacity=1, seed=1))
    image = render(fig)[..., :3]
    paper = image[2, 2]
    # Up and to the right of the points, nothing; among them, paint.
    (x0, y0), (x1, y1) = ax.transData.transform([[3.4, 0], [1.5, 1.5]])
    h = image.shape[0]
    assert np.allclose(image[int(h - y0) - 3, int(x0)], paper, atol=0.02)
    assert not np.allclose(image[int(h - y1), int(x1)], paper, atol=0.1)


def test_a_colorbar_shows_the_colours_as_painted():
    fig, ax = on_axes(
        DensityPaint(PX, PY, opacity=0.6, fade=0.2, cmap="viridis", seed=1)
    )
    layer = ax.artists[0]
    cbar = fig.colorbar(layer)
    assert (cbar.norm.vmin, cbar.norm.vmax) == (0, 1)
    shares = np.linspace(0, 1, 11)
    want = mpl.colormaps["viridis"](shares)
    want[:, 3] = 0.6 * np.clip(shares / 0.2, 0, 1)
    # The colormap has 256 colours: the fade is within one of them.
    np.testing.assert_allclose(cbar.cmap(shares), want, atol=0.6 / 0.2 / 256)
    layer.set_vmax(0.5)
    assert cbar.norm.vmax == 0.5
    layer.set_opacity(0.9)
    np.testing.assert_allclose(cbar.cmap(1.0)[3], 0.9)
    layer.set_cmap("magma")
    assert cbar.cmap.name == "magma"
    render(fig)


def test_a_new_colormap_paints_anew():
    layer = DensityPaint(PX, PY, radius=4, seed=1)
    fig, _ = on_axes(layer)
    before = render(fig)
    layer.set_cmap("magma")
    assert layer.stale
    after = render(fig)
    assert not np.array_equal(before, after)
    np.testing.assert_array_equal(
        after, render(on_axes(DensityPaint(PX, PY, radius=4, seed=1, cmap="magma"))[0])
    )


def test_monochrome_paint_is_grey():
    fig, _ = on_axes(
        DensityPaint(PX, PY, radius=4, cmap="viridis", monochrome=True, seed=1)
    )
    rgb = render(fig)[..., :3]
    paper = rgb[2, 2]
    tinted = np.abs(rgb - paper).max(axis=2) > 0.05
    assert tinted.any()
    painted = rgb[tinted]
    # Grey paint over the paper keeps the paper's tint, and no other.
    assert np.ptp(painted - painted.mean(axis=1, keepdims=True), axis=0).max() < 0.06


def test_the_layer_has_a_legend_key_and_pickles():
    layer = DensityPaint(PX, PY, seed=1, label="Quakes")
    fig, ax = on_axes(layer)
    ax.containers.append(Painted(layer))
    ax.legend()
    copy = pickle.loads(pickle.dumps(fig))  # noqa: S301 (our own figure)
    np.testing.assert_array_equal(render(copy), render(fig))


FLAT = {**LOOK, "pooling": 0, "wobble": 0, "granulation": 0}


@given(st.floats(0.05, 0.9), st.floats(0, 1), st.floats(0.5, 10))
def test_an_edge_leaves_no_paint_below_it(edge, rim, rim_width):
    # A ramp of density across 200 cells: the edge is a straight line.
    density = np.tile(np.linspace(0, 1, 200), (5, 1))
    rgba = density_paint(
        density,
        mpl.colormaps["viridis"],
        vmax=1,
        seed=1,
        edge=edge,
        rim=rim,
        rim_width=rim_width,
        **FLAT,
    )
    level = density[0]
    # The edge is soft over a cell either side of it.
    below = level < edge - 1.5 / 199
    above = level > edge + 1.5 / 199
    assert not rgba[:, below, 3].any()
    assert (rgba[:, above, 3] > 0).all()


def test_the_rim_is_darker_than_the_paint_inside_it():
    density = np.tile(np.linspace(0, 1, 200), (5, 1))
    flat = {**FLAT, "opacity": 0.5}
    args = {"vmax": 1, "seed": 1, "edge": 0.2, "rim_width": 4, **flat}
    plain = density_paint(density, mpl.colormaps["viridis"], rim=0, **args)
    rimmed = density_paint(density, mpl.colormaps["viridis"], rim=0.4, **args)
    inner = 0.2 * 199 + 2
    rim = rimmed[2, int(inner), 3]
    np.testing.assert_allclose(plain[2, int(inner) :, 3], 0.5)
    assert rim > 0.5 + 0.2
    # Past the rim, the paint is as plain.
    np.testing.assert_allclose(rimmed[2, int(inner) + 60 :, 3], 0.5, atol=1e-5)
    assert (np.diff(rimmed[2, int(inner) :, 3]) <= 1e-12).all()


def test_a_colorbar_shows_an_edge():
    fig, ax = on_axes(
        DensityPaint(PX, PY, opacity=0.6, edge=0.25, cmap="viridis", seed=1)
    )
    cbar = fig.colorbar(ax.artists[0])
    assert cbar.cmap(0.2)[3] == 0
    np.testing.assert_allclose(cbar.cmap([0.3, 1.0])[:, 3], 0.6)
    render(fig)


def test_setting_the_rim_paints_as_making_with_it():
    layer = DensityPaint(PX, PY, radius=4, edge=0.1, seed=1)
    fig, _ = on_axes(layer)
    before = render(fig)
    layer.set(rim=0.9, rim_width=2)
    after = render(fig)
    assert not np.array_equal(before, after)
    want = DensityPaint(PX, PY, radius=4, edge=0.1, rim=0.9, rim_width=2, seed=1)
    np.testing.assert_array_equal(after, render(on_axes(want)[0]))


# The function.


def test_point_density_adds_a_layer_with_room_for_its_radius():
    fig, ax = plt.subplots(figsize=(4, 3))
    layer = point_density(ax, PX, PY, radius=8, seed=1)
    assert isinstance(layer, DensityPaint)
    assert layer in ax.artists
    assert [c.artist for c in ax.containers] == [layer]
    x0, y0 = ax.get_xlim()[0], ax.get_ylim()[0]
    # The paint reaches 8 mm and its strays past the points: the limits
    # leave at least that much room on the page.
    mm = ax.transData.transform([[x0, y0], [PX.min(), PY.min()]])
    assert (mm[1] - mm[0]).min() >= (8 + 0.8) / 25.4 * fig.dpi - 1e-6
    render(fig)


def test_point_density_takes_columns_of_data():
    table = {"lon": PX, "lat": PY, "w": np.arange(6.0)}
    _, ax = plt.subplots()
    layer = point_density(ax, "lon", "lat", data=table, weights="w", seed=1)
    # The point of weight 0 adds nothing, and is left out.
    np.testing.assert_array_equal(layer._weights, np.arange(1.0, 6.0))
    assert len(layer._shapes) == 5


def test_point_density_passes_on_its_settings():
    _, ax = plt.subplots()
    layer = point_density(
        ax, PX, PY, radius=3, cmap="magma", vmax=0.5, edge=0.2, opacity=0.6, rim=0
    )
    assert layer.get_cmap().name == "magma"
    assert (layer._look["radius"], layer._vmax, layer._edge) == (3, 0.5, 0.2)
    assert (layer._opacity, layer._look["rim"]) == (0.6, 0)
