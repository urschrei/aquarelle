"""Behaviour of the Matplotlib artists."""

import io
import pickle

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely
from matplotlib.colors import to_hex
from matplotlib.transforms import Affine2D
from scipy import ndimage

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


def test_paper_seed_none_is_fixed_at_creation():
    fig, _ = figure()
    paper = add_paper(fig, texture=0.5, seed=None, dpi=50)
    assert isinstance(paper.get_seed(), int)
    first = render(fig)
    paper._changed(set())
    np.testing.assert_array_equal(render(fig), first)


@pytest.mark.parametrize("wrong", [None, plt.figure, "warm"])
def test_add_paper_refuses_what_is_not_a_figure(wrong):
    with pytest.raises(TypeError, match=r"^add_paper\(\) takes the figure first"):
        add_paper(wrong)


def test_add_paper_takes_a_subfigure():
    left, _ = plt.figure().subfigures(1, 2)
    assert add_paper(left, seed=1) in left.artists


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
        ({"blend": "screen"}, "blend"),
        ({"color": ["red"] * 3}, "color"),
        ({"opacity": [0.5] * 3}, "opacity"),
        ({"opacity": 2}, "opacity"),
        ({"wobble": -1}, "wobble"),
        ({"dpi": 0}, "dpi"),
        ({"dpi": "screen"}, "dpi"),
        ({"seed": 0.5}, "seed"),
        ({"seed": 2**31}, "seed"),
    ],
)
def test_paint_refuses_bad_settings(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Paint(SHAPES, **kwargs)


def test_merge_is_true_or_false():
    with pytest.raises(TypeError, match="merge must be True or False"):
        Paint(SHAPES, merge="fill")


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
        ({"opacity": 1.5}, "opacity"),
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


def tripled(shapes):
    """Return shapes or lines with their coordinates three times larger."""
    return [
        shapely.transform(s, lambda xy: 3 * xy)
        if isinstance(s, shapely.Geometry)
        else 3 * np.asarray(s)
        for s in shapes
    ]


@pytest.mark.parametrize(("helper", "shapes"), HELPERS)
def test_paint_is_placed_by_its_transform(helper, shapes):
    fig, ax = figure()
    helper(ax, shapes, seed=1, dpi=50, transform=Affine2D().scale(3) + ax.transData)
    other, other_ax = figure()
    helper(other_ax, tripled(shapes), seed=1, dpi=50)
    assert ax.get_xlim() == other_ax.get_xlim()
    assert ax.get_ylim() == other_ax.get_ylim()
    np.testing.assert_array_equal(render(fig), render(other))


def test_wash_mask_is_placed_by_the_transform():
    fig, ax = figure()
    scale = Affine2D().scale(3) + ax.transData
    wash(ax, SHAPES[:1], mask=SHAPES[1], seed=1, dpi=50, transform=scale)
    other, other_ax = figure()
    wash(other_ax, tripled(SHAPES[:1]), mask=tripled(SHAPES[1:]), seed=1, dpi=50)
    np.testing.assert_array_equal(render(fig), render(other))


def test_paint_in_axes_coordinates_leaves_the_limits():
    fig, ax = figure()
    fill(ax, shapely.box(0.25, 0.25, 0.75, 0.75), seed=1, dpi=50)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    want = render(fig)
    fig, ax = figure()
    ax.set(xlim=(10, 20), ylim=(-5, 5))
    painted = fill(
        ax, shapely.box(0.25, 0.25, 0.75, 0.75), seed=1, dpi=50, transform=ax.transAxes
    )
    assert painted.get_datalim(ax.transData).width < 0
    assert ax.get_xlim() == (10, 20) and ax.get_ylim() == (-5, 5)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    np.testing.assert_array_equal(render(fig), want)


def test_limits_follow_a_blended_transform_on_its_data_axis():
    _, ax = figure()
    fill(ax, shapely.box(5, 0.2, 7, 0.8), seed=1, transform=ax.get_xaxis_transform())
    assert ax.dataLim.intervalx == pytest.approx((5, 7))
    assert not np.isfinite(ax.dataLim.intervaly).any()


WIDE = shapely.box(0, 0, 4, 1)
TALL = shapely.box(0, 0, 1, 3)
#: How far a wash with the default settings reaches past its shapes, in mm.
REACH = 4 * (1 + 0.6)


def gaps(artist) -> np.ndarray:
    """Return the gaps on the page, in mm, between an artist's shapes and
    the edges of its axes, as last drawn: left, right, bottom, top."""
    ax = artist.axes
    _, xy = artist._placed(artist._shapes)
    per_mm = ax.get_figure(root=True).dpi / 25.4
    size = np.array([ax.bbox.width, ax.bbox.height]) / per_mm
    low, high = xy.min(axis=0) * size, (1 - xy.max(axis=0)) * size
    return np.array([low[0], high[0], low[1], high[1]])


@pytest.mark.parametrize("shape", [WIDE, TALL])
@pytest.mark.parametrize(
    "aspect",
    [{}, {"aspect": "equal"}, {"aspect": "equal", "adjustable": "datalim"}],
)
def test_limits_make_room_for_a_wash(shape, aspect):
    fig, ax = figure((4, 3))
    washed = wash(ax, shape, seed=1, dpi=20)
    # Set afterwards, as GeoPandas sets it when it plots.
    ax.set(**aspect)
    render(fig)
    assert gaps(washed).min() >= REACH


@pytest.mark.parametrize(
    "aspect",
    [{}, {"aspect": "equal"}, {"aspect": 2}, {"box_aspect": 1}],
)
def test_room_without_margins_is_the_reach(aspect):
    fig, ax = figure((4, 3))
    ax.set(**aspect)
    washed = wash(ax, WIDE, seed=1, dpi=20, width=3, roughness=0.5)
    ax.margins(0)
    render(fig)
    # The shapes' edges on the binding axis, or every edge when the box
    # takes the shape of the limits.
    assert gaps(washed).min() == pytest.approx(4.5, abs=1e-6)


def test_room_is_made_on_every_panel_of_a_layout():
    fig, axs = plt.subplots(2, 3, figsize=(6, 4), dpi=60, layout="compressed")
    washes = []
    for ax in axs.flat:
        washes.append(wash(ax, TALL, seed=1, dpi=20))
        ax.set_aspect("equal")
        ax.set_title("title")
    render(fig)
    # The room is worked out before the layout engine sizes the axes, for
    # the size they have then. Here the layout makes them larger, so the
    # room is more than the reach; the margins add more still.
    for washed in washes:
        assert gaps(washed).min() >= REACH


@pytest.mark.parametrize(
    "later",
    [
        lambda ax: fill(ax, shapely.box(3, 0, 9, 2), seed=1, dpi=20),
        lambda ax: ax.plot([-3, 6], [-2, 0.5]),
        lambda ax: ax.set_aspect("equal"),
    ],
)
def test_room_outlasts_later_layers(later):
    fig, ax = figure((4, 3))
    washed = wash(ax, WIDE, seed=1, dpi=20)
    later(ax)
    render(fig)
    assert gaps(washed).min() >= REACH


@pytest.mark.parametrize(
    "first",
    [
        lambda fig, ax: None,
        lambda fig, ax: ax.set_aspect("equal"),
        lambda fig, ax: ax.autoscale(tight=True),
        lambda fig, ax: (render(fig), ax.margins(0.2)),
        lambda fig, ax: (render(fig), ax.plot([-3, 6], [-2, 0.5])),
    ],
)
@pytest.mark.parametrize("scaled", [{}, {"scalex": False}, {"scaley": False}])
def test_room_outlasts_autoscale_view(first, scaled):
    fig, ax = figure((4, 3))
    washed = wash(ax, WIDE, seed=1, dpi=20)
    first(fig, ax)
    # Matplotlib works the limits out, then brings the view up to date,
    # which makes the room, then sets the limits it worked out before.
    ax.autoscale_view(**scaled)
    limits = (ax.get_xlim(), ax.get_ylim())
    render(fig)
    assert gaps(washed).min() >= REACH - 1e-9
    assert (ax.get_xlim(), ax.get_ylim()) == limits


def test_bounds_set_after_autoscale_view_are_kept():
    fig, ax = figure((4, 3))
    wash(ax, WIDE, seed=1, dpi=20)
    ax.autoscale_view()
    # The limits autoscaling gives without the room, with autoscaling on.
    ax.set_xbound(-0.2, 4.2)
    ax.set_ybound(-0.05, 1.05)
    render(fig)
    assert ax.get_xlim() == (-0.2, 4.2) and ax.get_ylim() == (-0.05, 1.05)


def test_room_reaches_past_other_data():
    fig, ax = figure((4, 3))
    ax.plot([0, 4], [-0.01, 1.01])
    washed = wash(ax, WIDE, seed=1, dpi=20)
    render(fig)
    assert gaps(washed).min() >= REACH


def test_a_box_too_small_for_the_reach_keeps_the_shapes_in_view():
    fig, ax = figure((1, 1))
    washed = wash(ax, SQUARE, width=8, seed=1, dpi=20)
    render(fig)
    # The room stops at the shapes' own width: with the margins, they take
    # 1 / 3.3 of the axes, and the wash is cut.
    width = ax.bbox.width / (fig.dpi / 25.4)
    left, right, *_ = gaps(washed)
    assert width - left - right == pytest.approx(width / 3.3)
    assert left < washed._reach()


def test_inward_wash_makes_no_room():
    _, ax = figure((4, 3))
    wash(ax, WIDE, direction="in", seed=1, dpi=20)
    ax.get_xlim()
    assert ax.dataLim.bounds == (0, 0, 4, 1)


def test_room_follows_the_margins():
    fig, ax = figure((4, 3))
    washed = wash(ax, WIDE, seed=1, dpi=20)
    render(fig)
    tight = gaps(washed)
    ax.margins(0.2)
    render(fig)
    assert (gaps(washed) > tight).all()


def test_user_limits_win_over_room():
    fig, ax = figure((4, 3))
    ax.set_ylim(-1, 2)
    wash(ax, WIDE, seed=1, dpi=20)
    ax.set_xlim(1, 3)
    render(fig)
    assert ax.get_xlim() == (1, 3) and ax.get_ylim() == (-1, 2)
    fig, ax = figure((4, 3))
    wash(ax, WIDE, seed=1, dpi=20)
    render(fig)
    ax.set_xbound(1, 3)
    render(fig)
    assert ax.get_xlim() == (1, 3)


def test_room_follows_the_transform():
    fig, ax = figure((4, 3))
    ax.set(xlim=(10, 20), ylim=(-5, 5))
    wash(ax, shapely.box(0.4, 0.4, 0.6, 0.6), seed=1, dpi=20, transform=ax.transAxes)
    render(fig)
    assert ax.get_xlim() == (10, 20) and ax.get_ylim() == (-5, 5)
    fig, ax = figure((4, 3))
    span = shapely.box(5, 0.2, 7, 0.8)
    washed = wash(ax, span, seed=1, dpi=20, transform=ax.get_xaxis_transform())
    render(fig)
    assert gaps(washed)[:2].min() >= REACH
    assert not np.isfinite(ax.dataLim.intervaly).any()


@pytest.mark.parametrize("scale", ["log", "symlog"])
def test_room_on_other_scales(scale):
    fig, ax = figure((4, 3))
    ax.set_yscale(scale)
    ax.invert_xaxis()
    washed = wash(ax, shapely.box(1, 10, 4, 1000), seed=1, dpi=20)
    render(fig)
    assert gaps(washed).min() >= REACH


def test_shared_axes_make_room_for_each_wash():
    fig, axs = plt.subplots(1, 2, figsize=(6, 3), dpi=60, sharex=True, sharey=True)
    washes = [
        wash(axs[0], WIDE, seed=1, dpi=20),
        wash(axs[1], shapely.box(1, 0, 2, 0.5), width=8, seed=1, dpi=20),
    ]
    render(fig)
    for washed in washes:
        assert gaps(washed).min() >= washed._reach()


def test_room_after_the_axes_are_cleared():
    fig, ax = figure((4, 3))
    wash(ax, WIDE, seed=1, dpi=20)
    ax.clear()
    washed = wash(ax, TALL, seed=1, dpi=20)
    render(fig)
    assert gaps(washed).min() >= REACH


def test_polar_axes_make_no_room():
    fig = plt.figure(figsize=(3, 3), dpi=60)
    ax = fig.add_subplot(projection="polar")
    wash(ax, shapely.box(0, 1, 1, 2), seed=1, dpi=20)
    render(fig)
    assert ax.get_ylim() == pytest.approx((0, 2.05))


def test_paint_follows_a_change_of_its_transform(monkeypatch):
    fig, ax = figure()
    ax.set(xlim=(0, 4), ylim=(0, 4))
    shift = Affine2D()
    painted = fill(ax, SQUARE, seed=1, dpi=50, transform=shift + ax.transData)
    calls = []
    original = Paint._images

    def counting(self, *args):
        calls.append(args)
        return original(self, *args)

    monkeypatch.setattr(Paint, "_images", counting)
    before = render(fig)
    render(fig)
    key = painted._cache[0]
    shift.translate(2, 1)
    after = render(fig)
    assert painted._cache[0] != key
    assert len(calls) == 2
    assert not np.array_equal(before, after)


def test_legend_keys_of_paint_with_a_transform():
    fig, ax = figure()
    fill(ax, SQUARE, label="square", seed=1, dpi=50, transform=ax.transAxes)
    brush(ax, LINES, label="lines", seed=1, dpi=50, transform=ax.transAxes)
    keys = ax.legend().legend_handles
    assert [type(k).__name__ for k in keys] == ["Paint", "Brush"]
    render(fig)
    assert all(k._cache[1] for k in keys)


def test_paint_on_a_cartopy_map_is_reprojected():
    ccrs = pytest.importorskip("cartopy.crs")
    gpd = pytest.importorskip("geopandas")
    counties = gpd.read_file(aquarelle.datasets.ireland()).to_crs("EPSG:4326")
    projection = ccrs.Orthographic(-8, 53)
    images, limits = [], []
    for shapes, transform in [
        (counties, {"transform": ccrs.PlateCarree()}),
        (counties.to_crs(projection), {}),
    ]:
        fig = plt.figure(figsize=(3, 3), dpi=60)
        ax = fig.add_subplot(projection=projection)
        fill(ax, shapes, seed=1, dpi=50, **transform)
        limits.append((ax.get_xlim(), ax.get_ylim()))
        images.append(render(fig))
    np.testing.assert_allclose(*limits)
    np.testing.assert_array_equal(*images)


def test_paint_is_cut_at_the_edge_of_a_cartopy_map():
    ccrs = pytest.importorskip("cartopy.crs")
    fig = plt.figure(figsize=(4, 2), dpi=60)
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    ax.set_global()
    # Across the antimeridian: a polygon with a hole, and a line.
    ring = shapely.box(160, -20, 200, 20).difference(shapely.box(175, -5, 185, 5))
    painted = fill(ax, ring, seed=1, dpi=50, transform=ccrs.PlateCarree())
    stroke = brush(ax, [[170, 0], [190, 5]], seed=1, dpi=50, transform=ccrs.Geodetic())
    (shape,), _ = painted._placed(painted._shapes)
    assert len(shapely.get_parts(shape)) == 2
    assert shapely.get_coordinates(shape)[:, 0].max() <= 180
    assert shape.area == pytest.approx(ring.area)
    (line,), _ = stroke._placed(stroke._shapes)
    assert len(shapely.get_parts(line)) == 2
    # Two strokes, one each side of the map, not one across it.
    assert len(stroke._images(*_page_args(stroke, fig))) == 2
    assert painted.get_datalim(ax.transData).intervalx == pytest.approx((-180, 180))
    render(fig)


def _count_images(monkeypatch, cls) -> list:
    """Record the grid's dpi each time ``cls`` paints."""
    calls = []
    original = cls._images

    def counting(self, *args):
        calls.append(args[3])
        return original(self, *args)

    monkeypatch.setattr(cls, "_images", counting)
    return calls


def _blue(make, dpi, **kwargs) -> np.ndarray:
    """Return the blue channel of a figure 3 by 2.5 inches drawn at ``dpi``."""
    fig = plt.figure(figsize=(3, 2.5), dpi=dpi)
    make(fig, **kwargs)
    return render(fig)[..., 2]


def _square(fig, **kwargs):
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    fill(ax, [SQUARE], color="#B9794F", seed=1, **kwargs)
    ax.set(xlim=(-0.1, 1.1), ylim=(-0.1, 1.1))


def _sheet(fig, **kwargs):
    add_paper(fig, texture=0.5, dpi=300, seed=1, **kwargs)


def _thirds(image: np.ndarray) -> np.ndarray:
    """Return the means of 3 by 3 blocks of pixels."""
    rows, cols = image.shape[0] // 3, image.shape[1] // 3
    return image[: 3 * rows, : 3 * cols].reshape(rows, 3, cols, 3).mean(axis=(1, 3))


@pytest.mark.parametrize("make", [_square, _sheet], ids=["paint", "paper"])
def test_cells_are_averaged_into_coarser_pixels(make):
    # Computed at 300 dpi and drawn at 100, paint is the mean of what is
    # drawn at 300 to within a level, grain and all. Matplotlib alone
    # samples the cells, and the grain comes out rougher.
    fine = _thirds(_blue(make, 300))
    inside = ndimage.binary_erosion(fine < 0.95, iterations=3)

    def roughness(image):
        return np.abs(np.diff(image, axis=1))[inside[:, 1:]].mean()

    averaged = _blue(make, 100)[: fine.shape[0], : fine.shape[1]]
    assert np.abs(averaged - fine)[inside].mean() < 1 / 255
    assert roughness(averaged) == pytest.approx(roughness(fine), rel=0.05)
    sampled = _blue(make, 100, antialiased=False)[: fine.shape[0], : fine.shape[1]]
    assert roughness(sampled) > 1.4 * roughness(fine)


def _coarse_square(fig, **kwargs):
    _square(fig, dpi=100, **kwargs)


def _coarse_sheet(fig, **kwargs):
    add_paper(fig, texture=0.5, dpi=100, seed=1, **kwargs)


@pytest.mark.parametrize(
    "make", [_coarse_square, _coarse_sheet], ids=["paint", "paper"]
)
def test_cells_drawn_at_their_own_size_are_left_alone(make):
    np.testing.assert_array_equal(_blue(make, 100), _blue(make, 100, antialiased=False))


@pytest.mark.parametrize(
    "paint",
    [
        lambda ax, **kw: fill(ax, SHAPES, **kw),
        lambda ax, **kw: wash(ax, SHAPES, **kw),
        lambda ax, **kw: brush(ax, LINES, **kw),
        lambda ax, **kw: aquarelle.scatter(ax, [0, 1], [1, 0], **kw),
        lambda ax, **kw: aquarelle.contourf(ax, np.arange(16.0).reshape(4, 4), **kw),
        lambda ax, **kw: add_paper(ax.figure, **kw),
    ],
    ids=["fill", "wash", "brush", "scatter", "contourf", "add_paper"],
)
def test_functions_take_antialiased(paint):
    _, ax = figure()
    assert paint(ax, seed=1).get_antialiased()
    assert not paint(ax, seed=1, antialiased=False).get_antialiased()


def test_antialiased_switched_back_paints_nothing_anew(monkeypatch):
    fig, ax = figure()
    painted = fill(ax, SHAPES, seed=1)
    calls = _count_images(monkeypatch, Paint)
    first = render(fig)
    painted.set_antialiased(False)
    assert painted.stale
    assert not np.array_equal(render(fig), first)
    painted.set_antialiased(True)
    np.testing.assert_array_equal(render(fig), first)
    assert len(calls) == 2
    painted.set_antialiased(False)
    copy = pickle.loads(pickle.dumps(painted))  # noqa: S301 (our own artist)
    assert not copy.get_antialiased()


def test_threads_do_not_change_paint(monkeypatch):
    rng = np.random.default_rng(3)
    images = []
    for threads in (1, None, 3):
        monkeypatch.setattr("aquarelle._r.THREADS", threads)
        fig, ax = figure((4, 3))
        fill(ax, SHAPES, seed=1, dpi=150)
        wash(ax, SHAPES, seed=2, dpi=150, direction="both")
        brush(ax, LINES, seed=3, dpi=150)
        aquarelle.scatter(ax, rng.uniform(0, 3, 300), rng.uniform(0, 3, 300), seed=4)
        rng = np.random.default_rng(3)
        images.append(render(fig))
    np.testing.assert_array_equal(images[0], images[1])
    np.testing.assert_array_equal(images[0], images[2])


def test_many_layers_are_drawn_as_one_image():
    fig, ax = figure((4, 3))
    rng = np.random.default_rng(1)
    dots = aquarelle.scatter(ax, *rng.normal(size=(2, 400)), seed=1)
    render(fig)
    assert len(dots._cache[1]) == 1


def _draw_layers_alone(monkeypatch) -> None:
    """Draw each layer that would be laid into an image as an image of its
    own, as aquarelle 0.1.0 drew it."""
    composite = aquarelle._artist.composite

    def alone(run, box, grid):
        return [(image, frame) for image, frame, _ in run]

    monkeypatch.setattr("aquarelle._artist._flatten", alone)
    monkeypatch.setattr(
        "aquarelle._artist.composite",
        lambda images: [layer for part in composite(images) for layer in part],
    )


def _boxes_and_dots(ax):
    rng = np.random.default_rng(1)
    fill(ax, [shapely.box(-2, -2, 0, 0), shapely.box(-0.5, -0.5, 1.5, 1.5)], seed=2)
    aquarelle.scatter(ax, *rng.normal(size=(2, 300)), seed=1)


def _dots_in_four_colours(ax):
    rng = np.random.default_rng(1)
    colours = ["#D9B25A", "#4E9DB5", "#B9794F", "#3B5B2E"] * 30
    aquarelle.scatter(
        ax, *rng.normal(size=(2, 120)), color=colours, opacity=0.9, size=4, seed=1
    )


@pytest.mark.parametrize(
    ("paint", "size", "dpi"),
    [(_boxes_and_dots, (4, 3), 60), (_dots_in_four_colours, (3, 2.25), 100)],
    ids=["boxes and dots", "dots in four colours"],
)
def test_one_image_draws_as_its_layers_did(monkeypatch, paint, size, dpi):
    # Laid over one another before Matplotlib resamples them, rather than
    # after: the same but at the edges of paint over paint. Matplotlib
    # resamples the cells, not aquarelle.
    monkeypatch.setattr("aquarelle._properties.Antialiased._antialiased", False)
    images = []
    for each in (False, True):
        if each:
            _draw_layers_alone(monkeypatch)
        fig, ax = plt.subplots(figsize=size, dpi=dpi)
        paint(ax)
        images.append(render(fig))
    levels = 255 * np.abs(images[0] - images[1]).max(axis=-1)
    assert levels.mean() < 0.25
    assert np.mean(levels < 2.5) > 0.98
    assert np.mean(levels < 10.5) > 0.998


def test_paint_is_kept_for_the_limits_before(monkeypatch):
    fig, ax = figure()
    fill(ax, SHAPES, seed=1, dpi=50)
    calls = _count_images(monkeypatch, Paint)
    first = render(fig)
    limits = ax.get_xlim()
    ax.set_xlim(0, 1)
    render(fig)
    ax.set_xlim(limits)
    np.testing.assert_array_equal(render(fig), first)
    ax.set_xlim(0, 1)
    render(fig)
    assert len(calls) == 2
    # Only the last two are kept.
    ax.set_xlim(0, 2)
    render(fig)
    ax.set_xlim(limits)
    render(fig)
    assert len(calls) == 4


def test_paint_at_the_figures_resolution(monkeypatch):
    fig, ax = figure()
    painted = fill(ax, SHAPES, seed=1, dpi="figure", label="squares")
    brush(ax, LINES, seed=1, dpi="figure")
    ax.legend()
    calls = _count_images(monkeypatch, Paint)
    render(fig)
    render(fig, dpi=150)
    render(fig)
    fig.savefig(io.BytesIO(), format="pdf", dpi=100)
    assert painted._grid_dpi() == 60
    # Painted on screen, saved at other resolutions, and on screen again in
    # between, where the screen's paint is kept; the key is painted as its
    # artist is.
    assert calls == [60, 60, 150, 150, 100, 100]


def test_pickled_paint_leaves_its_images_behind():
    fig, ax = figure()
    painted = fill(ax, SHAPES, seed=1, dpi=50)
    before = render(fig)
    ax.set_xlim(0, 2)
    render(fig)
    ax.autoscale()
    copy = pickle.loads(pickle.dumps(fig))  # noqa: S301 (our own figure)
    (again,) = (a for a in copy.axes[0].artists if isinstance(a, Paint))
    assert again._cache == again._spare == (None, [])
    assert painted._cache[1]
    np.testing.assert_array_equal(render(copy), before)


@pytest.mark.parametrize(
    "make",
    [
        lambda ax, **kw: fill(ax, [shapely.box(0, 0, 1, 1)], seed=1, **kw),
        lambda ax, **kw: aquarelle.scatter(ax, [0, 1], [0, 1], seed=1, **kw),
        lambda ax, **kw: ax.add_artist(Paint([shapely.box(0, 0, 1, 1)], seed=1, **kw)),
        lambda ax, **kw: aquarelle.hachure(
            ax, aquarelle.Elevation(np.zeros((3, 3)), (0, 0, 3, 3)), seed=1, **kw
        ),
    ],
    ids=["fill", "scatter", "Paint", "hachure"],
)
def test_alpha_fades_the_layer(make):
    layer = make(plt.subplots()[1], alpha=0.4)
    assert layer.get_alpha() == 0.4
    assert layer.get_opacity() != 0.4


def test_opacity_sets_the_paint_and_alpha_fades_it():
    painted = Paint([shapely.box(0, 0, 1, 1)], opacity=0.3, seed=1)
    assert painted.get_opacity() == 0.3
    assert painted.get_alpha() is None
    painted.set(alpha=0.5)
    assert painted.get_opacity() == 0.3
    assert painted.get_alpha() == 0.5


def test_fill_and_brush_take_the_axes_next_colours_as_matplotlib():
    ax, matplotlibs = plt.subplots(1, 2)[1]
    square, path = shapely.box(0, 0, 1, 1), np.array([[0, 0], [1, 1]])
    painted = [
        fill(ax, square, seed=1),
        fill(ax, square, color="#253171", seed=1),
        fill(ax, square, seed=1),
        brush(ax, path, seed=1),
        brush(ax, path, seed=1),
    ]
    drawn = [
        matplotlibs.fill([0, 1, 1], [0, 0, 1])[0].get_facecolor(),
        matplotlibs.fill([0, 1, 1], [0, 0, 1], color="#253171")[0].get_facecolor(),
        matplotlibs.fill([0, 1, 1], [0, 0, 1])[0].get_facecolor(),
        matplotlibs.plot(*path.T)[0].get_color(),
        matplotlibs.plot(*path.T)[0].get_color(),
    ]
    assert [p._colours[0] for p in painted] == [to_hex(c) for c in drawn]


def test_layers_made_by_their_classes_keep_their_colours():
    assert Paint(shapely.box(0, 0, 1, 1), seed=1)._colours == ["#b9794f"]
    assert Brush(np.array([[0, 0], [1, 1]]), seed=1)._colours == ["#4e9db5"]
