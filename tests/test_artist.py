"""Behaviour of the Matplotlib artists."""

import io

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely

import aquarelle
import aquarelle.datasets
from aquarelle import Paint, Wash, add_paper, fill, paper_style, wash

mpl.use("agg")

SQUARE = shapely.box(0, 0, 1, 1)
SHAPES = [shapely.box(0, 0, 1, 1), shapely.Point(2, 2).buffer(0.7)]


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


@pytest.mark.parametrize("helper", [fill, wash])
def test_limits_cover_the_shapes(helper):
    _, ax = figure()
    helper(ax, SHAPES, seed=1, dpi=50)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    assert x0 <= 0 and x1 >= 2.7 and y0 <= 0 and y1 >= 2.7


@pytest.mark.parametrize("helper", [fill, wash])
def test_same_seed_draws_the_same_image(helper):
    images = []
    for _ in range(2):
        fig, ax = figure()
        helper(ax, SHAPES, seed=5, dpi=60)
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
    blank = render(fig)
    fill(ax, [shapely.Polygon(), None], seed=1)
    wash(ax, [], seed=1)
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


def test_aran_islands_load():
    gpd = pytest.importorskip("geopandas")
    aran = gpd.read_file(aquarelle.datasets.aran_islands())
    assert set(aran["kind"]) == {"island", "mainland"}
    assert {"Inis Mór", "Inis Meáin", "Inis Oírr"} <= set(aran["name_ga"])
    assert aran.is_valid.all()
