"""Behaviour of the Matplotlib artists."""

import io

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely

import aquarelle
import aquarelle.datasets
from aquarelle import Brush, Paint, Wash, add_paper, brush, fill, paper_style, wash

mpl.use("agg")

SQUARE = shapely.box(0, 0, 1, 1)
SHAPES = [shapely.box(0, 0, 1, 1), shapely.Point(2, 2).buffer(0.7)]
LINES = [
    np.array([[0, 0], [1, 1], [2, 0.5]]),
    shapely.LineString([(0, 2), (2.7, 2.7)]),
]
HELPERS = [(fill, SHAPES), (wash, SHAPES), (brush, LINES)]


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def render(fig, **kwargs):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", **kwargs)
    buf.seek(0)
    return plt.imread(buf)


def figure(size=(3, 2.5)):
    fig, ax = plt.subplots(figsize=size, dpi=60)
    return fig, ax


@pytest.mark.parametrize(("helper", "shapes"), HELPERS)
def test_limits_cover_the_shapes(helper, shapes):
    _, ax = figure()
    helper(ax, shapes, seed=1, dpi=50)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    assert x0 <= 0 and x1 >= 2.7 and y0 <= 0 and y1 >= 2.7


@pytest.mark.parametrize(("helper", "shapes"), HELPERS)
def test_same_seed_draws_the_same_image(helper, shapes):
    images = []
    for _ in range(2):
        fig, ax = figure()
        helper(ax, shapes, seed=5, dpi=60)
        images.append(render(fig))
    np.testing.assert_array_equal(*images)


def test_seed_none_is_fixed_at_creation():
    paint = Paint(SHAPES)
    assert isinstance(paint.seed, int) and 1 <= paint.seed <= 2147483647
    fig, ax = figure()
    ax.add_artist(paint)
    np.testing.assert_array_equal(render(fig), render(fig))


def test_paint_is_computed_once_per_size(monkeypatch):
    fig, ax = figure()
    artist = fill(ax, SHAPES, seed=1, dpi=50)
    calls = []
    original = Paint._images

    def counting(self, *args):
        calls.append(args[0])
        return original(self, *args)

    monkeypatch.setattr(Paint, "_images", counting)
    render(fig)
    render(fig)
    assert len(calls) == 1
    fig.set_size_inches(4, 3)
    render(fig)
    assert len(calls) == 2
    # Lengths are on the page: a larger axes needs a larger grid.
    assert calls[1][0] > calls[0][0]
    assert artist.axes is ax


def test_tight_bbox_draws_without_error():
    fig, ax = figure()
    fill(ax, SHAPES, seed=1, dpi=50)
    render(fig, bbox_inches="tight")


@pytest.mark.parametrize("fmt", ["pdf", "svg", "ps"])
def test_vector_backends_embed_images(fmt):
    fig, ax = figure()
    fill(ax, SHAPES, seed=1, dpi=50)
    wash(ax, SHAPES, seed=1, dpi=50)
    brush(ax, LINES, seed=1, dpi=50)
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt)
    assert buf.tell() > 0


def test_log_axes_transform_shapes():
    fig, ax = figure()
    fill(ax, [shapely.box(1, 1, 100, 100)], seed=1, dpi=50)
    ax.set_xscale("log")
    ax.set_yscale("log")
    render(fig)


def test_nothing_to_paint_draws_nothing():
    fig, ax = figure()
    # A path that stays at one point has no stroke, but is in the data limits.
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    blank = render(fig)
    fill(ax, [shapely.Polygon(), None], seed=1)
    wash(ax, [], seed=1)
    brush(ax, [[[0, 0], [np.nan, 1]], np.full((3, 2), 1.0), None], seed=1)
    np.testing.assert_array_equal(render(fig), blank)


def test_invisible_paint_draws_nothing():
    fig, ax = figure()
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    blank = render(fig)
    fill(ax, SHAPES, seed=1, visible=False)
    np.testing.assert_array_equal(render(fig), blank)


def test_geopandas_input():
    gpd = pytest.importorskip("geopandas")
    frame = gpd.GeoDataFrame({"name": ["a", "b"]}, geometry=SHAPES)
    a, b = Paint(frame, seed=1), Paint(frame.geometry, seed=1)
    assert list(a._shapes) == list(b._shapes) == SHAPES


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"by": "colour"}, "by"),
        ({"blend": "screen"}, "blend"),
        ({"color": ["red"] * 3}, "color"),
        ({"alpha": [0.5] * 3}, "alpha"),
        ({"alpha": 2}, "alpha"),
        ({"wobble": -1}, "wobble"),
        ({"dpi": 0}, "dpi"),
        ({"seed": 0.5}, "seed"),
        ({"seed": 2**31}, "seed"),
    ],
)
def test_paint_refuses_bad_settings(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Paint(SHAPES, **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"direction": "up"}, "direction"),
        ({"width": 0}, "width"),
        ({"roughness": 1.5}, "roughness"),
        ({"mask_tolerance": -1}, "mask_tolerance"),
    ],
)
def test_wash_refuses_bad_settings(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Wash(SHAPES, **kwargs)


def test_colours_one_or_per_shape():
    assert Paint(SHAPES, color=(1, 0, 0))._colours == ["#ff0000"] * 2
    assert Paint(SHAPES, color=["red", "blue"])._colours == ["#ff0000", "#0000ff"]


def test_resolution_is_capped_with_a_warning():
    fig, ax = figure()
    fill(ax, SHAPES, seed=1, dpi=5000, max_cells=1e4)
    with pytest.warns(aquarelle.ResolutionWarning):
        render(fig)


def test_paper_fills_the_figure():
    fig, _ = figure()
    add_paper(fig, "warm", texture=0.5, seed=2)
    image = render(fig)
    # Opaque, and near the paper's colour everywhere.
    assert np.all(image[..., 3] == 1)
    warm = np.array([0xF4, 0xF1, 0xE4]) / 255
    assert np.abs(image[..., :3].mean(axis=(0, 1)) - warm).max() < 0.05


def test_paper_style_is_valid():
    with plt.style.context(paper_style("neutral")):
        fig, ax = plt.subplots()
        assert ax.get_facecolor()[3] == 0
        assert mpl.colors.to_hex(fig.get_facecolor()) == "#f4f3ed"
        # Layers take the pigments in turn.
        bars = [aquarelle.bar(ax, [i], [1], seed=1) for i in range(7)]
        colours = [mpl.colors.to_hex(bar._colours[0]) for bar in bars]
        pigments = [mpl.colors.to_hex(c) for c in aquarelle.PIGMENTS]
        assert colours == [*pigments, pigments[0]]
        plt.close(fig)


def test_aran_islands_load():
    gpd = pytest.importorskip("geopandas")
    aran = gpd.read_file(aquarelle.datasets.aran_islands())
    assert set(aran["kind"]) == {"island", "mainland"}
    assert {"Inis Mór", "Inis Meáin", "Inis Oírr"} <= set(aran["name_ga"])
    assert aran.is_valid.all()


def test_brush_takes_lines_in_many_forms():
    path = np.array([[0, 0], [1, 1], [2, 0.5]])
    line = shapely.LineString(path)
    for lines in (path, [path], line, [line], [path.tolist()], path[None]):
        assert list(Brush(lines, seed=1)._shapes) == [line]
    # Each part of a MultiLineString is a stroke, painted as its line.
    multi = shapely.MultiLineString([path, path + 5])
    b = Brush([multi, line], color=["red", "blue"], width=[1, 2], seed=1)
    assert b._colours == ["#ff0000", "#ff0000", "#0000ff"]
    assert b._widths == [1, 1, 2]
    # Ragged sequences, and GeoSeries with missing values.
    assert len(Brush([path, path[:2]], seed=1)._shapes) == 2
    gpd = pytest.importorskip("geopandas")
    assert len(Brush(gpd.GeoSeries([line, None, multi]), seed=1)._shapes) == 3


def test_brush_drops_nan_rows_and_short_paths():
    path = np.array([[0, 0], [np.nan, 5], [1, 1], [2, np.nan]])
    b = Brush([path, [[3, 3], [np.nan, 1]]], color=["red", "blue"], seed=1)
    assert list(b._shapes) == [shapely.LineString([(0, 0), (1, 1)])]
    assert b._colours == ["#ff0000"]


@pytest.mark.parametrize(
    ("lines", "error", "match"),
    [
        ([SQUARE], TypeError, "boundary"),
        ([[0, 0], [np.inf, 1]], ValueError, "finite"),
        ([[[0, 0, 0], [1, 1, 1]]], ValueError, "shape"),
        ([1, 2], ValueError, "shape"),
    ],
)
def test_brush_refuses_what_is_not_a_line(lines, error, match):
    with pytest.raises(error, match=match):
        Brush(lines)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"width": 0}, "width"),
        ({"width": [1, 2, 3]}, "width"),
        ({"width_variation": 1.5}, "width_variation"),
        ({"dry_brush": -0.1}, "dry_brush"),
        ({"taper": -1}, "taper"),
        ({"variation_size": 0}, "variation_size"),
        ({"alpha": 1.5}, "alpha"),
    ],
)
def test_brush_refuses_bad_settings(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Brush(LINES, **kwargs)


def test_brush_on_log_axes_drops_points_off_the_scale():
    fig, ax = figure()
    ax.set_xscale("log")
    b = brush(ax, [[[-1, 1], [1, 1], [10, 5], [100, 2]]], seed=1, dpi=50)
    images = b._images(*_page_args(b, fig))
    assert len(images) == 1


def _page_args(artist, fig):
    renderer = fig.canvas.get_renderer()
    panel_mm, _, _ = artist._page(renderer)
    return panel_mm, artist._to_mm(artist._shapes, panel_mm), None
