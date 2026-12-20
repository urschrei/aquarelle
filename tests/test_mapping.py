"""Colours mapped from values, as Matplotlib's scatter plots and collections map them."""

import io
import pickle

import matplotlib as mpl
import numpy as np
import pytest
import shapely
from hypothesis import given
from hypothesis import strategies as st
from matplotlib.colors import LogNorm, Normalize, to_hex

import aquarelle as aq
from aquarelle import Brush, ContourPaint, Dots, Lettering, MeshPaint, Paint

mpl.use("agg")
import matplotlib.pyplot as plt

SHAPES = [shapely.box(0, 0, 1, 1), shapely.box(1.5, 0, 2.5, 1), shapely.box(3, 0, 4, 1)]
LINES = [np.array([[0, y], [4, y + 0.5]]) for y in (0.0, 1.0, 2.0)]
X, Y = np.array([0.5, 2.0, 3.5]), np.array([0.5, 1.5, 0.8])
VALUES = np.array([1.0, 4.0, 10.0])
# Three cells in a row, as SHAPES lie.
GRID = np.dstack(np.meshgrid(np.linspace(0, 4, 4), [0.0, 1.0]))

MAKERS = {
    "paint": lambda **kw: Paint(SHAPES, seed=1, dpi=40, **kw),
    "brush": lambda **kw: Brush(LINES, seed=1, dpi=40, **kw),
    "dots": lambda **kw: Dots(X, Y, seed=1, dpi=40, **kw),
    "lettering": lambda **kw: Lettering(X, Y, "Ab", fontsize=24, seed=1, dpi=40, **kw),
    "mesh": lambda **kw: MeshPaint(GRID, seed=1, dpi=40, **kw),
}


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture
def ax():
    return plt.subplots(figsize=(3, 2.5), dpi=40)[1]


def render(fig) -> np.ndarray:
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)
    return plt.imread(buf)


def on_axes(artist):
    fig, ax = plt.subplots(figsize=(3, 2.5), dpi=40)
    ax.add_artist(artist)
    ax.set(xlim=(-0.5, 4.5), ylim=(-0.5, 3))
    return fig


def mapped(values, cmap="viridis", norm=None):
    """Return the colours Matplotlib maps ``values`` to, as hex."""
    norm = Normalize(np.nanmin(values), np.nanmax(values)) if norm is None else norm
    return [to_hex(c) for c in mpl.colormaps[cmap](norm(values))]


@pytest.mark.parametrize("kind", MAKERS)
def test_values_paint_as_the_colours_they_map_to(kind):
    by_values = MAKERS[kind](array=VALUES, cmap="viridis")
    by_colours = MAKERS[kind](color=mapped(VALUES))
    assert by_values._colours == by_colours._colours
    assert np.array_equal(render(on_axes(by_values)), render(on_axes(by_colours)))


@pytest.mark.parametrize("kind", MAKERS)
def test_a_new_colormap_paints_anew(kind):
    artist = MAKERS[kind](array=VALUES)
    fig = on_axes(artist)
    before = render(fig)
    artist.set_cmap("magma")
    assert artist.stale
    assert artist._colours == mapped(VALUES, "magma")
    assert not np.array_equal(render(fig), before)


@pytest.mark.parametrize("kind", MAKERS)
def test_new_limits_map_the_colours_anew(kind):
    artist = MAKERS[kind](array=VALUES)
    artist.set_clim(0, 20)
    assert artist._colours == mapped(VALUES, norm=Normalize(0, 20))
    assert artist.get_clim() == (0, 20)


@pytest.mark.parametrize("kind", MAKERS)
def test_a_new_norm_maps_the_colours_anew(kind):
    artist = MAKERS[kind](array=VALUES)
    artist.set_norm(LogNorm())
    assert artist._colours == mapped(VALUES, norm=LogNorm(1, 10))


@pytest.mark.parametrize("kind", MAKERS)
def test_missing_values_are_not_painted_unless_the_colormap_says(kind):
    values = np.array([1.0, np.nan, 10.0])
    artist = MAKERS[kind](array=values)
    assert len(artist._shapes) == 2
    assert np.ma.is_masked(artist.get_array())
    artist.set_cmap(mpl.colormaps["viridis"].with_extremes(bad="#808080"))
    assert len(artist._shapes) == 3
    assert "#808080" in artist._colours


@pytest.mark.parametrize("kind", MAKERS)
def test_the_colormaps_opacity_multiplies_the_paints(kind):
    cmap = mpl.colormaps["viridis"].with_alpha(0.5)
    artist = MAKERS[kind](array=VALUES, cmap=cmap, opacity=0.8)
    assert artist._alphas == pytest.approx([0.4] * 3)


@pytest.mark.parametrize("kind", MAKERS)
def test_no_values_paints_in_the_colour_again(kind):
    artist = MAKERS[kind](array=VALUES, color="#253171")
    artist.set_array(None)
    assert artist.get_array() is None
    assert set(artist._colours) == {"#253171"}


@pytest.mark.parametrize("kind", MAKERS)
def test_bad_values_are_refused_and_change_nothing(kind):
    artist = MAKERS[kind](array=VALUES)
    with pytest.raises(TypeError, match="array must be numbers"):
        artist.set_array(["a", "b", "c"])
    with pytest.raises(ValueError, match="one value per"):
        artist.set_array([1.0, 2.0])
    assert np.array_equal(artist.get_array(), VALUES)


@pytest.mark.parametrize("kind", MAKERS)
def test_a_colorbar_follows_the_layer(kind):
    fig = on_axes(artist := MAKERS[kind](array=VALUES))
    bar = fig.colorbar(artist)
    assert bar.norm.vmin == 1
    assert bar.norm.vmax == 10
    artist.set_cmap("magma")
    assert bar.cmap.name == "magma"
    render(fig)


def colorbar_colours(bar) -> np.ndarray:
    """Return the RGBA colours a colorbar draws, from the lowest."""
    return bar.cmap(bar.norm(bar._values))


@pytest.mark.parametrize("kind", MAKERS)
def test_a_colorbar_shows_the_colours_at_the_typical_opacity(kind):
    fig = on_axes(artist := MAKERS[kind](array=VALUES, opacity=0.6, cmap="viridis"))
    bar = fig.colorbar(artist)
    want = mpl.colormaps["viridis"](bar.norm(bar._values))
    want[:, 3] = 0.6
    np.testing.assert_allclose(colorbar_colours(bar), want)
    # The shapes' colours are mapped from the colormap given.
    assert artist.get_cmap().name == artist.cmap.name == "viridis"
    assert artist._colours == mapped(VALUES)
    render(fig)


@pytest.mark.parametrize("kind", MAKERS)
def test_the_typical_opacity_is_the_median(kind):
    artist = MAKERS[kind](array=VALUES, opacity=[0.1, 0.9, 0.3])
    assert artist._typical == pytest.approx(0.3)
    artist.set_opacity(0.7)
    assert artist._typical == 0.7


@pytest.mark.parametrize("kind", MAKERS)
def test_the_colormaps_extremes_and_own_opacity_are_faded(kind):
    cmap = mpl.colormaps["viridis"].with_extremes(
        under=(1, 0, 0, 1), over=(0, 0, 1, 0.5), bad=(0, 1, 0, 1)
    )
    faded = MAKERS[kind](array=VALUES, opacity=0.4, cmap=cmap).cmap
    np.testing.assert_allclose(faded.get_under(), (1, 0, 0, 0.4))
    np.testing.assert_allclose(faded.get_over(), (0, 0, 1, 0.2))
    np.testing.assert_allclose(faded.get_bad(), (0, 1, 0, 0.4))


@pytest.mark.parametrize("kind", MAKERS)
def test_a_colorbar_follows_new_opacities_and_greys(kind):
    fig = on_axes(artist := MAKERS[kind](array=VALUES, opacity=0.5))
    bar = fig.colorbar(artist)
    artist.set_opacity(0.8)
    np.testing.assert_allclose(colorbar_colours(bar)[:, 3], 0.8)
    artist.set_monochrome(True)
    rgb = colorbar_colours(bar)[:, :3]
    np.testing.assert_allclose(rgb, rgb[:, :1].repeat(3, axis=1))
    render(fig)


@pytest.mark.parametrize("kind", MAKERS)
def test_a_mapped_layer_pickles(kind):
    artist = MAKERS[kind](array=VALUES, cmap="magma")
    fig = on_axes(artist)
    copy = pickle.loads(pickle.dumps(fig))  # noqa: S301 (our own figure)
    (again,) = (a for a in copy.axes[0].artists if isinstance(a, type(artist)))
    assert again._colours == artist._colours
    assert np.array_equal(render(copy), render(fig))


def test_points_and_values_change_together():
    dots = MAKERS["dots"](array=VALUES)
    dots.set(offsets=np.array([[0, 0], [1, 1]]), array=[2.0, 3.0])
    assert len(dots.get_offsets()) == 2
    assert np.array_equal(dots.get_array(), [2.0, 3.0])


def test_contours_keep_their_colours():
    assert ContourPaint.set_array is None


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_scatter_maps_a_column(ax, library):
    data = pytest.importorskip(library).DataFrame({"x": X, "y": Y, "v": VALUES})
    dots = aq.scatter(ax, "x", "y", data=data, c="v", cmap="viridis", seed=1)
    assert dots._colours == mapped(VALUES)


def test_scatter_maps_values_as_matplotlib(ax):
    dots = aq.scatter(ax, X, Y, c=VALUES, cmap="magma", vmin=0, vmax=20, seed=1)
    points = plt.subplots()[1].scatter(X, Y, c=VALUES, cmap="magma", vmin=0, vmax=20)
    expected = points.to_rgba(points.get_array())
    assert dots._colours == [to_hex(c) for c in expected]
    assert dots.get_clim() == points.get_clim()


def test_scatter_with_values_leaves_the_colour_cycle(ax):
    aq.scatter(ax, X, Y, c=VALUES, seed=1)
    first = aq.scatter(ax, X, Y, seed=1)
    assert first._colours[0] == to_hex(
        mpl.rcParams["axes.prop_cycle"].by_key()["color"][0]
    )


def test_scatter_takes_a_scale_by_name(ax):
    dots = aq.scatter(ax, X, Y, c=VALUES, norm="log", seed=1)
    assert dots._colours == mapped(VALUES, norm=LogNorm(1, 10))


def test_fill_maps_a_column_of_shapes(ax):
    gpd = pytest.importorskip("geopandas")
    frame = gpd.GeoDataFrame({"v": VALUES}, geometry=SHAPES)
    painted = aq.fill(ax, frame, c="v", seed=1)
    assert painted._colours == mapped(VALUES)


def test_brush_maps_values(ax):
    strokes = aq.brush(ax, LINES, c=VALUES, cmap="magma", seed=1)
    assert strokes._colours == mapped(VALUES, "magma")


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"c": VALUES, "color": "red"}, ValueError, "not both"),
        ({"c": VALUES, "norm": Normalize(), "vmin": 0}, ValueError, "to the norm"),
        ({"c": "v"}, ValueError, "no data"),
        ({"c": ["a", "b", "c"]}, TypeError, "array must be numbers"),
    ],
)
def test_scatter_refuses_bad_mappings(ax, kwargs, error, match):
    with pytest.raises(error, match=match):
        aq.scatter(ax, X, Y, **kwargs)


def test_a_colormap_without_values_is_ignored_with_a_warning(ax):
    with pytest.warns(UserWarning, match="cmap is ignored"):
        aq.fill(ax, SHAPES, cmap="magma", seed=1)


def test_a_mapped_key_takes_the_first_colour(ax):
    aq.scatter(ax, X, Y, c=VALUES, label="v", seed=1)
    (handle,) = ax.get_legend_handles_labels()[0]
    assert handle.artist._colours[0] == mapped(VALUES)[0]


@given(
    st.lists(
        st.one_of(st.floats(-1e6, 1e6), st.just(float("nan"))), min_size=1, max_size=8
    )
)
def test_shapes_are_painted_where_their_values_are_known(values):
    shapes = [shapely.box(i, 0, i + 0.8, 1) for i in range(len(values))]
    painted = Paint(shapes, array=values, seed=1)
    known = np.isfinite(values)
    assert len(painted._shapes) == known.sum()
    assert len(painted._keys) == len(values)
