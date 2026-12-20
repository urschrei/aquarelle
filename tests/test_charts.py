"""Behaviour of the chart functions and legend keys."""

import inspect
import io
import pickle
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely
from matplotlib.colors import to_hex, to_rgba_array
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D

import aquarelle as aq

mpl.use("agg")

X = np.array([1.0, 2.5, 3.0, 4.5, 6.0, 7.5])
Y = np.array([2.0, 3.5, 2.5, 5.0, 6.5, 7.0])


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture
def ax():
    return plt.subplots(figsize=(3, 2.5), dpi=60)[1]


#: The public functions that take the axes first.
TAKE_AXES = sorted(
    name
    for name in aq.__all__
    if inspect.isfunction(getattr(aq, name))
    and next(iter(inspect.signature(getattr(aq, name)).parameters)) == "ax"
)


def test_every_function_that_paints_on_axes_takes_them_first():
    assert TAKE_AXES == sorted(
        [
            *("bar", "barh", "brush", "contourf", "density", "fill"),
            *("fill_between", "fill_betweenx", "hachure", "hist", "line"),
            *("pcolormesh", "pie", "point_density", "relim", "scatter", "smooth"),
            *("stackplot", "text", "wash"),
        ]
    )


@pytest.mark.parametrize("name", TAKE_AXES)
@pytest.mark.parametrize(
    ("wrong", "kind"),
    [
        (None, "NoneType"),
        (np.array([None, None]), "ndarray"),
        ([shapely.box(0, 0, 1, 1)], "list"),
    ],
)
def test_a_function_refuses_what_is_not_axes(name, wrong, kind):
    function = getattr(aq, name)
    required = [
        p
        for p in inspect.signature(function).parameters.values()
        if p.kind is p.POSITIONAL_OR_KEYWORD and p.default is p.empty
    ]
    rest = [None] * (len(required) - 1)
    with pytest.raises(
        TypeError, match=rf"^{name}\(\) takes the axes first.*not {kind}$"
    ):
        function(wrong, *rest)


def test_a_function_takes_any_kind_of_axes():
    polar = plt.figure().add_subplot(projection="polar")
    aq.line(polar, [0, 1, 2], [1, 2, 1], seed=1)
    aq.relim(polar)


def render(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)
    return plt.imread(buf)


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_columns_of_data_frames_are_arrays(library):
    data = pytest.importorskip(library).DataFrame({"x": X, "y": Y})
    a = aq.scatter(plt.subplots()[1], "x", "y", data=data, seed=1)
    b = aq.scatter(plt.subplots()[1], X, Y, seed=1)
    c = aq.scatter(plt.subplots()[1], data["x"], data["y"], seed=1)
    assert shapely.equals_exact(a._shapes, b._shapes).all()
    assert shapely.equals_exact(c._shapes, b._shapes).all()


def test_a_missing_column_is_named(ax):
    pd = pytest.importorskip("pandas")
    with pytest.raises(KeyError, match="no column 'z'"):
        aq.scatter(ax, "x", "z", data=pd.DataFrame({"x": X, "y": Y}))


def bounds_of(rectangles):
    """Return Matplotlib's bars as shapely's bounds."""
    return np.array(
        [
            [
                r.get_x(),
                r.get_y(),
                r.get_x() + r.get_width(),
                r.get_y() + r.get_height(),
            ]
            for r in rectangles
        ]
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"width": [0.1, 0.2, 0.3, 0.4], "bottom": 1},
        {"width": -0.5, "align": "edge"},
        {"bottom": [0, 2, 0, 1]},
    ],
)
def test_bars_are_matplotlibs(ax, kwargs):
    # Bars at one position overlap, as Matplotlib's do.
    x, height = [1.0, 1.0, 2.5, 4.0], [2.0, 3.0, -1.0, 4.0]
    bars = aq.bar(ax, x, height, **kwargs)
    want = bounds_of(ax.bar(x, height, **kwargs))
    np.testing.assert_allclose(
        np.sort(shapely.bounds(bars._shapes), axis=1), np.sort(want, axis=1)
    )
    sideways = aq.barh(
        ax,
        x,
        height,
        **{
            {"width": "height", "bottom": "left"}.get(k, k): v
            for k, v in kwargs.items()
        },
    )
    np.testing.assert_allclose(
        np.sort(shapely.bounds(sideways._shapes), axis=1),
        np.sort(want[:, [1, 0, 3, 2]], axis=1),
    )


def test_bars_take_the_axes_next_colour(ax):
    first = aq.bar(ax, [1], [1])
    ax.bar([1], [1])
    third = aq.bar(ax, [1], [1])
    assert first._colours == ["#1f77b4"]
    assert third._colours == ["#2ca02c"]


def test_bars_refuse_an_unknown_alignment(ax):
    with pytest.raises(ValueError, match="align must be"):
        aq.bar(ax, [1], [1], align="left")


def test_bars_on_categories_are_eight_tenths_wide(ax):
    aq.bar(ax, ["a", "b", "c"], [1, 2, 3])
    bars = aq.bar(ax, ["a", "c"], [1, 2])
    widths = np.diff(shapely.bounds(bars._shapes)[:, [0, 2]]).ravel()
    np.testing.assert_allclose(widths, 0.8)


def test_bar_lengths_and_widths_take_units(ax):
    start = np.array(["2024-01-01", "2024-01-05"], dtype="datetime64[D]")
    bars = aq.barh(ax, ["a", "b"], np.array([3, 4], dtype="m8[D]"), left=start)
    lo, hi = shapely.bounds(bars._shapes)[:, [0, 2]].T
    np.testing.assert_allclose(hi - lo, [3, 4])
    assert "Date" in type(ax.xaxis.get_major_locator()).__name__
    bars = aq.bar(plt.subplots()[1], start, [1, 2], width=np.timedelta64(2, "D"))
    np.testing.assert_allclose(np.diff(shapely.bounds(bars._shapes)[:, [0, 2]]), 2)


def test_bars_curve_on_polar_axes():
    ax = plt.figure().add_subplot(projection="polar")
    bars = aq.bar(ax, [0.0], [3.0], width=1.0)
    # Enough vertices along each side to follow the arc.
    assert shapely.get_num_coordinates(bars._shapes[0]) > 100
    render(ax.figure)


def test_bars_on_a_log_scale_have_matplotlibs_limits(ax):
    # The limits start from the shortest bar, not the tallest.
    aq.bar(ax, [1, 2, 3], [1, 10, 100])
    ax.set_yscale("log")
    other = plt.subplots()[1]
    other.bar([1, 2, 3], [1, 10, 100])
    other.set_yscale("log")
    np.testing.assert_allclose(ax.get_ylim(), other.get_ylim(), rtol=1e-12)


def test_bars_take_colours_from_columns(ax):
    data = {"x": [1, 2], "y": [1, 2], "c": ["red", "blue"]}
    bars = aq.bar(ax, "x", "y", data=data, color="c")
    assert bars._colours == ["#ff0000", "#0000ff"]


def test_missing_categories_are_dropped(ax):
    bars = aq.bar(ax, ["b", None, "c"], [1, 2, 3])
    assert len(bars._shapes) == 2


def test_barh_lies_along_x(ax):
    bars = aq.barh(ax, [1, 2], [3, -1])
    np.testing.assert_allclose(
        shapely.bounds(bars._shapes), [[0, 0.6, 3, 1.4], [-1, 1.6, 0, 2.4]]
    )
    assert 0 in bars.sticky_edges.x


def test_bars_with_missing_values_are_not_painted(ax):
    bars = aq.bar(ax, [1, 2, 3], [1, np.nan, 2])
    assert len(bars._shapes) == 2


def matplotlibs(collection):
    """Return the area of a Matplotlib fill, as shapely sees it."""
    return shapely.union_all(
        shapely.make_valid(
            [shapely.Polygon(p.vertices) for p in collection.get_paths()]
        )
    )


def same_area(a, b):
    """Whether two areas are the same, but for rounding."""
    return a.symmetric_difference(b).area <= 1e-9 * max(1.0, a.area, b.area)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"where": [True, True, False, True, True, True], "interpolate": True},
        {"step": "mid"},
    ],
)
def test_fill_between_is_matplotlibs(ax, kwargs):
    x = np.array([0, 1, 2, 3, 4, 5.0])
    y1 = np.array([1, -1, 2, np.nan, 3, 1.0])
    area = aq.fill_between(ax, x, y1, 0.5, **kwargs)._shapes[0]
    want = matplotlibs(ax.fill_between(x, y1, 0.5, **kwargs))
    assert same_area(area, want)
    # A missing value leaves a gap.
    assert len(shapely.get_parts(area)) >= 2
    sideways = aq.fill_betweenx(ax, x, y1, 0.5, **kwargs)._shapes[0]
    assert same_area(sideways, matplotlibs(ax.fill_betweenx(x, y1, 0.5, **kwargs)))


def test_fill_between_keeps_the_order_given(ax):
    # A curve that doubles back, as Matplotlib fills it: not sorted by x.
    t = np.linspace(0, 2 * np.pi, 50)
    area = aq.fill_between(ax, np.cos(t), np.sin(t), 0)._shapes[0]
    want = matplotlibs(ax.fill_between(np.cos(t), np.sin(t), 0))
    assert same_area(area, want)
    with pytest.raises(ValueError, match="one value or 50"):
        aq.fill_between(ax, t, [1, 2])


@pytest.mark.parametrize("baseline", ["zero", "sym", "wiggle", "weighted_wiggle"])
def test_stackplot_is_matplotlibs(ax, baseline):
    x = np.arange(5.0)
    ys = np.array([[1, 2, 1, 2, 1], [1, 1, np.nan, 3, 2], [2, 0, 1, 1, 3.0]])
    areas = aq.stackplot(ax, x, *ys, baseline=baseline)
    want = ax.stackplot(x, *ys, baseline=baseline)
    for got, collection in zip(areas._shapes, want, strict=True):
        assert same_area(got, matplotlibs(collection))
    # A 2-D array is a series per row, as for Matplotlib.
    rows = aq.stackplot(ax, x, ys, baseline=baseline)
    assert all(
        same_area(a, b) for a, b in zip(rows._shapes, areas._shapes, strict=True)
    )


def test_stackplot_puts_the_first_area_at_the_bottom(ax):
    areas = aq.stackplot(
        ax, [0, 1, 2], [1, 1, 1], [2, 2, 2], labels=["a", "b"], seed=10
    )
    np.testing.assert_allclose(
        shapely.bounds(areas._shapes), [[0, 0, 2, 1], [0, 1, 2, 3]]
    )
    # One layer, with an entry per area, whose keys share its seed.
    assert areas.seed == 10
    legend = ax.legend()
    assert [t.get_text() for t in legend.get_texts()] == ["a", "b"]
    assert [k.seed for k in legend.legend_handles] == [10, 10]
    colours = [k._colours[0] for k in legend.legend_handles]
    assert colours == areas._colours
    render(ax.figure)


def test_stackplot_takes_one_colour_or_label(ax):
    areas = aq.stackplot(ax, [0, 1], [1, 2], [2, 1], colors="red", labels="one")
    assert areas._colours == ["#ff0000"] * 2
    assert [t.get_text() for t in ax.legend().get_texts()] == ["one"]
    with pytest.raises(ValueError, match="one per area"):
        aq.stackplot(ax, [0, 1], [1, 2], [2, 1], colors=["red"] * 3)
    with pytest.raises(ValueError, match="length of x"):
        aq.stackplot(ax, [0, 1], [1])
    with pytest.raises(ValueError, match="3 labels for 2 areas"):
        aq.stackplot(ax, [0, 1], [1, 2], [2, 1], labels=["a", "b", "c"])


RNG = np.random.default_rng(0)
# Two samples of different sizes and spreads.
HA = RNG.normal(size=120)
HB = RNG.normal(1, 2, size=80)


@pytest.mark.parametrize("several", [False, True])
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"bins": 5, "range": (-2, 6)},
        {"bins": [-6, -1, 0, 0.5, 2, 9]},
        {"bins": "auto", "density": True},
        {"weights": True},
        {"cumulative": True},
        {"cumulative": -1, "density": True},
        {"histtype": "barstacked"},
        {"histtype": "step"},
        {"histtype": "stepfilled", "align": "left"},
        {"histtype": "step", "stacked": True, "density": True},
        {"histtype": "stepfilled", "bins": 6, "range": (-8, 8), "bottom": 1},
        {"align": "right", "rwidth": 0.5},
        {"orientation": "horizontal"},
        {"orientation": "horizontal", "histtype": "stepfilled", "log": True},
        {"log": True},
        {"bottom": 2},
        {"stacked": True},
        {"stacked": True, "bins": 8, "range": (-10, 10), "log": True},
    ],
)
def test_hist_is_matplotlibs(ax, kwargs, several):
    x = [HA, HB] if several else HA
    if kwargs.get("weights"):
        kwargs = {**kwargs, "weights": [w / 3 for w in x] if several else x / 3 + 2}
    n, bins, painted = aq.hist(ax, x, seed=1, **kwargs)
    other = plt.subplots(figsize=(3, 2.5), dpi=60)[1]
    want_n, want_bins, patches = other.hist(x, **kwargs)
    np.testing.assert_allclose(n, want_n, rtol=1e-12)
    np.testing.assert_allclose(bins, want_bins, rtol=1e-12)
    # The limits are Matplotlib's: on the axis, margins and log scales.
    np.testing.assert_allclose(ax.get_xlim(), other.get_xlim(), rtol=1e-12)
    np.testing.assert_allclose(ax.get_ylim(), other.get_ylim(), rtol=1e-12)
    assert (ax.get_xscale(), ax.get_yscale()) == (
        other.get_xscale(),
        other.get_yscale(),
    )
    layers = painted if several else [painted]
    containers = patches if several else [patches]
    assert len(layers) == len(containers)
    histtype = kwargs.get("histtype", "bar")
    for layer, container in zip(layers, containers, strict=True):
        if histtype.startswith("bar"):
            assert isinstance(layer, aq.Paint)
            # Negative weights make bars that run down.
            ends = bounds_of(container).reshape(-1, 2, 2)
            want = np.hstack([ends.min(axis=1), ends.max(axis=1)])
            np.testing.assert_allclose(shapely.bounds(layer._shapes), want, atol=1e-12)
        elif histtype == "step":
            assert isinstance(layer, aq.Brush)
            (outline,) = container
            np.testing.assert_allclose(
                shapely.get_coordinates(layer._shapes[0]), outline.get_xy()
            )
        else:
            (outline,) = container
            want = shapely.make_valid(shapely.Polygon(outline.get_xy()))
            assert same_area(layer._shapes[0], want)
    render(ax.figure)


def test_hist_sits_on_the_axis(ax):
    _, _, (low, high) = aq.hist(ax, [HA, HB], stacked=True)
    assert low.sticky_edges.y == [0]
    # Bars stacked on others are not sticky, as Matplotlib's.
    assert not high.sticky_edges.y
    assert ax.get_ylim()[0] == 0
    _, _, bars = aq.hist(ax, HA, orientation="horizontal", bottom=1)
    assert bars.sticky_edges.x == [1]
    _, _, steps = aq.hist(ax, [HA, HB], histtype="stepfilled", bottom=1)
    assert [s.sticky_edges.y for s in steps] == [[0], [0]]


def test_hist_takes_the_axes_next_colours_as_matplotlib(ax):
    _, _, (first, second) = aq.hist(ax, [HA, HB])
    ax.hist(HA)
    _, _, fourth = aq.hist(ax, HA, histtype="step")
    assert [first._colours[0], second._colours[0], fourth._colours[0]] == [
        to_hex(c) for c in ("C0", "C1", "C3")
    ]
    # One colour, or one per dataset.
    _, _, layers = aq.hist(ax, [HA, HB], color="red")
    assert [p._colours[0] for p in layers] == ["#ff0000"] * 2
    _, _, layers = aq.hist(ax, [HA, HB], color=["red", (0, 0, 1)])
    assert [p._colours[0] for p in layers] == ["#ff0000", "#0000ff"]


@pytest.mark.parametrize("histtype", ["bar", "step", "stepfilled"])
def test_hist_labels_are_matplotlibs(ax, histtype):
    aq.hist(ax, [HA, HB, HA], histtype=histtype, label=["a", "b"], seed=3)
    other = plt.subplots()[1]
    other.hist([HA, HB, HA], histtype=histtype, label=["a", "b"])
    legend = ax.legend()
    # Steps are added from the last dataset, as Matplotlib's are.
    texts = [t.get_text() for t in legend.get_texts()]
    assert texts == [t.get_text() for t in other.legend().get_texts()]
    assert sorted(texts) == ["a", "b"]
    # A single label is the first dataset's.
    _, _, (first, second) = aq.hist(ax, [HA, HB], label="only")
    assert (first.get_label(), second.get_label()) == ("only", "")
    render(ax.figure)


def test_hist_paints_each_bar_with_its_own_seed(ax):
    _, bins, layers = aq.hist(ax, [HA, HB, HA], bins=12, seed=7)
    assert len(bins) == 13
    assert [p.seed for p in layers] == [7, 19, 31]
    with pytest.raises(ValueError, match="seed must be"):
        aq.hist(ax, HA, seed=0.5)


def test_hist_takes_columns_of_data(ax):
    pd = pytest.importorskip("pandas")
    data = pd.DataFrame({"x": HA, "w": np.abs(HA)})
    n, _, bars = aq.hist(ax, "x", data=data, weights="w", seed=1)
    np.testing.assert_allclose(n, np.histogram(HA, weights=np.abs(HA))[0])
    same = aq.hist(ax, HA, weights=np.abs(HA), seed=1)[2]
    assert shapely.equals_exact(bars._shapes, same._shapes).all()
    n, _, _ = aq.hist(ax, "x", data={"x": HA})
    np.testing.assert_allclose(n, np.histogram(HA)[0])
    with pytest.raises(KeyError, match="no column 'z'"):
        aq.hist(ax, "z", data=data)


def test_hist_takes_dates_and_a_dataset_per_column(ax):
    days = np.arange("2024-01-01", "2024-03-01", dtype="datetime64[D]")[::3]
    start, end = np.datetime64("2024-01-01"), np.datetime64("2024-03-01")
    n, bins, _ = aq.hist(ax, days, bins=4, range=(start, end))
    want_n, want_bins, _ = plt.subplots()[1].hist(days, bins=4, range=(start, end))
    np.testing.assert_allclose(n, want_n)
    np.testing.assert_allclose(bins, want_bins)
    assert "Date" in type(ax.xaxis.get_major_locator()).__name__
    # A 2-D array is a dataset per column, as for Matplotlib.
    n, _, layers = aq.hist(plt.subplots()[1], np.column_stack([HA, -HA]))
    assert n.shape == (2, 10)
    assert len(layers) == 2


@pytest.mark.parametrize(
    "x",
    [
        [np.arange(3.0), np.arange(5.0)],
        [[1, 2], [3, 4, 5]],
        [1, [2, 3]],
        np.array([np.arange(2.0), np.arange(3.0)], dtype=object),
    ],
    ids=["arrays", "lists", "mixed", "object array"],
)
def test_hist_splits_datasets_as_matplotlib(x):
    n, bins, _ = aq.hist(plt.subplots()[1], x, bins=3)
    want_n, want_bins, _ = plt.subplots()[1].hist(x, bins=3)
    np.testing.assert_allclose(n, want_n)
    np.testing.assert_allclose(bins, want_bins)


def test_hist_splits_frames_and_series_as_matplotlib():
    pd = pytest.importorskip("pandas")
    for x in (
        pd.DataFrame({"a": [1.0, 2, 4], "b": [3.0, 4, 6]}),
        [pd.Series([1.0, 2]), pd.Series([2.0, 3, 5])],
    ):
        n, _, _ = aq.hist(plt.subplots()[1], x, bins=3)
        np.testing.assert_allclose(n, plt.subplots()[1].hist(x, bins=3)[0])


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"histtype": "line"}, ValueError, "histtype must be"),
        ({"align": "center"}, ValueError, "align must be"),
        ({"orientation": "up"}, ValueError, "orientation must be"),
        ({"color": ["red"] * 3}, ValueError, "one per dataset"),
        ({"opacity": [0.5] * 3}, ValueError, "one per dataset"),
        ({"label": ["a", "b", "c"]}, ValueError, "3 labels for 2 datasets"),
        ({"weights": [np.ones(3), np.ones(3)]}, ValueError, "same shape as x"),
        # What paint has no use for, as for the other charts.
        ({"hatch": "//"}, AttributeError, "hatch"),
        ({"histtype": "step", "pooling": 0.5}, AttributeError, "pooling"),
    ],
)
def test_hist_refuses_bad_input(ax, kwargs, error, match):
    with pytest.raises(error, match=match):
        aq.hist(ax, [HA, HB], **kwargs)


@pytest.mark.filterwarnings("error")
def test_hist_draws_without_warnings(ax):
    aq.hist(ax, [HA, HB], histtype="stepfilled", log=True, seed=1)
    aq.hist(ax, [HA, HB], histtype="step", stacked=True, seed=2)
    aq.hist(ax, [HA, HB], bins=[-9, -1, 0, 1, 9], cumulative=-1, seed=3)
    aq.hist(ax, [], seed=4)
    assert render(ax.figure)[..., :3].min() < 0.9


@pytest.mark.parametrize(("stat", "total"), [("density", 1), ("count", 200)])
def test_density_areas_integrate_to_their_stat(ax, stat, total):
    x = np.random.default_rng(0).normal(size=200)
    area = aq.density(ax, x, stat=stat, gridsize=2048)
    # Three bandwidths past the values hold nearly all of the density.
    assert area._shapes[0].area == pytest.approx(total, rel=1e-3)


def test_density_is_scipys_as_seaborn_takes_it(ax):
    from scipy import stats  # noqa: PLC0415 (only here)

    x = np.random.default_rng(2).normal(size=50)
    area = aq.density(ax, x, bw_adjust=0.5, gridsize=64)._shapes[0]
    estimate = stats.gaussian_kde(x)
    estimate.set_bandwidth(estimate.factor * 0.5)
    bw = np.sqrt(estimate.covariance[0, 0])
    grid = np.linspace(x.min() - 3 * bw, x.max() + 3 * bw, 64)
    top = shapely.get_coordinates(area)[: len(grid)]
    np.testing.assert_allclose(top, np.column_stack([grid, estimate(grid)]))
    # Clipped, it runs no further than asked.
    area = aq.density(ax, x, clip=(0, None), cut=0)._shapes[0]
    assert area.bounds[0] >= 0


def test_scaled_density_peaks_at_one(ax):
    x = np.random.default_rng(1).gamma(2, size=100)
    area = aq.density(ax, x, stat="scaled", orientation="horizontal", cut=0)
    x0, y0, x1, y1 = area._shapes[0].bounds
    assert (x0, x1) == (0, pytest.approx(1))
    assert (y0, y1) == pytest.approx((x.min(), x.max()))
    assert 0 in area.sticky_edges.x


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"x": [1.0]}, ValueError, "two different values"),
        ({"x": [2.0, 2.0]}, ValueError, "two different values"),
        ({"x": X, "gridsize": 10.0}, TypeError, "whole number"),
        ({"x": X, "gridsize": 1}, ValueError, "at least 2"),
        ({"x": X, "weights": [1, 1, 1, 1, 1, np.nan]}, ValueError, "finite"),
        ({"x": X, "weights": [1, 1, 1, 1, 1, -1]}, ValueError, "negative"),
        ({"x": X, "weights": np.zeros(6)}, ValueError, "all be zero"),
        ({"x": X, "stat": "area"}, ValueError, "stat must be"),
        ({"x": X, "bw_method": "sj"}, ValueError, "bw_method must be"),
        ({"x": X, "bw_adjust": 0}, ValueError, "positive"),
        ({"x": X, "cut": -1}, ValueError, "at least 0"),
        ({"x": X, "weights": [1, 2]}, ValueError, "length of x"),
        ({"x": X, "orientation": "up"}, ValueError, "orientation"),
    ],
)
def test_density_refuses_bad_input(ax, kwargs, error, match):
    with pytest.raises(error, match=match):
        aq.density(ax, **kwargs)


def test_density_drops_missing_values_with_their_weights(ax):
    w = np.array([1, np.nan, 2, 1.0])
    area = aq.density(ax, [1, np.nan, 2, 3.0], weights=w, seed=1)
    want = aq.density(ax, [1, 2, 3.0], weights=[1, 2, 1.0], seed=1)
    assert shapely.equals_exact(area._shapes[0], want._shapes[0])


def test_line_runs_in_the_order_given_and_breaks_at_gaps(ax):
    stroke = aq.line(ax, [3, 1, 2, np.nan, 4, 5, np.nan, 6], [0, 1, 2, 5, 1, 1, 0, 0])
    parts = [shapely.get_coordinates(p) for p in stroke._shapes]
    # As ax.plot(): a lone point between gaps draws nothing.
    np.testing.assert_array_equal(parts[0], [[3, 0], [1, 1], [2, 2]])
    np.testing.assert_array_equal(parts[1], [[4, 1], [5, 1]])
    assert len(parts) == 2


def test_dates_go_through_matplotlibs_units(ax):
    days = np.arange("2025-01-01", "2025-01-06", dtype="datetime64[D]")
    aq.line(ax, days, np.arange(5), seed=1)
    assert "Date" in type(ax.xaxis.get_major_locator()).__name__
    render(ax.figure)


def test_scatter_takes_sizes_and_colours_from_columns(ax):
    pd = pytest.importorskip("pandas")
    data = pd.DataFrame({"x": X, "y": Y, "s": np.arange(1.0, 7), "c": ["red"] * 6})
    dots = aq.scatter(ax, "x", "y", data=data, size="s", color="c")
    np.testing.assert_allclose(dots._radii, np.arange(1, 7) / 2)
    assert dots._colours == ["#ff0000"] * 6
    dots = aq.scatter(ax, [1, np.nan, 3], [1, 2, 3], size=[1, 2, 3])
    np.testing.assert_allclose(dots._radii, [0.5, 1.5])


def test_smooth_lm_band_holds_the_line(ax):
    smooth = aq.smooth(ax, X, Y, method="linear", ci=90)
    band, stroke = smooth._shapes
    assert band.covers(stroke)
    assert not aq.smooth(ax, X, Y, method="linear", ci=None)._has_band


def test_smooth_is_evaluated_at_n_points_on_any_x(ax):
    smooth = aq.smooth(ax, np.array([1, 2, 2, 4, 7]), [1, 2, 3, 3, 5])
    line = shapely.get_coordinates(smooth._shapes[1])
    np.testing.assert_allclose(line[:, 0], np.linspace(1, 7, 100))


def test_smooth_of_one_distinct_x_is_refused(ax):
    with pytest.raises(ValueError, match="two different x"):
        aq.smooth(ax, [2.0, 2.0, 2.0], [1, 2, 3])
    with pytest.raises(ValueError, match="two different x"):
        aq.smooth(ax, [1.0], [1.0])


def test_lm_of_x_that_barely_varies_is_the_mean(ax):
    # R's pivoting drops the slope.
    smooth = aq.smooth(ax, np.full(6, 3.0) + np.arange(6) * 1e-12, Y, method="linear")
    line = shapely.get_coordinates(smooth._shapes[-1])
    np.testing.assert_allclose(line[:, 1], Y.mean())


def test_smooth_key_shows_the_band_it_was_asked_for(ax):
    # Two points: a line with no band, but a ci, so the key has one.
    smooth = aq.smooth(ax, [1.0, 2.0], [1.0, 2.0], method="linear", label="fit")
    assert not smooth._has_band
    key = smooth._legend_key(10, 5)
    assert key._has_band
    assert (
        not aq.smooth(ax, X, Y, method="linear", ci=None)._legend_key(10, 5)._has_band
    )


def test_loess_without_scikit_misc_says_what_to_do(ax, monkeypatch):
    monkeypatch.setitem(sys.modules, "skmisc.loess", None)
    with pytest.raises(ImportError, match=r"aquarelle\[smooth\]"):
        aq.smooth(ax, X, Y, method="loess")


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"method": "gam"}, ValueError, "method"),
        ({"ci": 100}, ValueError, "between 0 and 100"),
        ({"ci": 0}, ValueError, "between 0 and 100"),
        ({"ci": True}, ValueError, "between 0 and 100"),
        ({"n": 0}, ValueError, "at least 1"),
        ({"n": 2.5}, TypeError, "whole number"),
    ],
)
def test_smooth_refuses_bad_input(ax, kwargs, error, match):
    with pytest.raises(error, match=match):
        aq.smooth(ax, X, Y, **{"method": "linear", **kwargs})


def test_loess_refuses_a_span_too_small_to_fit(ax):
    pytest.importorskip("skmisc")
    with pytest.raises(ValueError, match="span is too small for 6 points"):
        aq.smooth(ax, X, Y, method="loess", span=0.1)


def test_loess_warns_and_leaves_out_a_band_it_cannot_estimate(ax):
    pytest.importorskip("skmisc")
    x = np.array([1.0, 1, 1, 2, 2, 2, 3, 3, 3, 4])
    y = np.sin(x) + np.arange(10) / 10
    with pytest.warns(aq.LoessWarning):
        smooth = aq.smooth(ax, x, y, method="loess")
    assert len(smooth._shapes) == 1


def test_legends_find_labelled_paint(ax):
    aq.bar(ax, [1, 2], [1, 2], label="bars", seed=1)
    aq.scatter(ax, X, Y, label="dots", seed=2)
    aq.smooth(ax, X, Y, method="linear", label="fit", seed=3)
    aq.line(ax, X, Y, label="line", seed=4)
    aq.wash(ax, [shapely.box(0, 0, 1, 1)], label="wash", seed=5)
    aq.fill(ax, [shapely.box(0, 0, 1, 1)], seed=6)
    removed = aq.fill(ax, [shapely.box(0, 0, 1, 1)], label="gone")
    removed.remove()
    legend = ax.legend()
    assert [t.get_text() for t in legend.get_texts()] == [
        "bars",
        "dots",
        "fit",
        "line",
        "wash",
    ]
    keys = legend.legend_handles
    assert [type(k).__name__ for k in keys] == [
        "Paint",
        "Dots",
        "Smooth",
        "Brush",
        "Rectangle",
    ]
    # The keys are painted with the layers' seeds.
    assert [k.seed for k in keys[:4]] == [1, 2, 3, 4]
    image = render(ax.figure)
    assert image[..., :3].min() < 0.9


def test_legend_takes_artists_as_handles(ax):
    painted = aq.Paint([shapely.box(0, 0, 1, 1)], seed=1)
    empty = aq.Paint([shapely.Polygon()])
    legend = ax.legend(handles=[painted, empty], labels=["a", "b"])
    keys = legend.legend_handles
    assert isinstance(keys[0], aq.Paint)
    assert isinstance(keys[1], Rectangle) and not keys[1].get_visible()
    render(ax.figure)


def test_data_may_be_a_dict(ax):
    dots = aq.scatter(ax, "x", "y", data={"x": X, "y": Y}, seed=1)
    assert len(dots._shapes) == len(X)
    with pytest.raises(KeyError, match="no column 'z'"):
        aq.scatter(ax, "x", "z", data={"x": X, "y": Y})
    with pytest.raises(ValueError, match="no data"):
        aq.scatter(ax, X, Y, size="s")


@pytest.mark.parametrize(
    "scale", [{"value": "log", "nonpositive": "mask"}, {"value": "logit"}]
)
def test_paint_off_the_scale_is_dropped(ax, scale):
    aq.bar(ax, [1, 2, 3], [0.0, 0.5, 0.9], seed=1)
    aq.fill_between(ax, [0.1, 0.5, 0.9], [0.2, 0.6, 0.8], 0, seed=1)
    aq.scatter(ax, [1, 2], [0, 0.5], seed=1)
    aq.smooth(ax, X / 10, Y / 10, method="linear", seed=1)
    ax.set_yscale(**scale)
    render(ax.figure)


def test_paint_follows_any_change_of_transform():
    fig = plt.figure(dpi=60)
    ax = fig.add_subplot(projection="polar")
    bars = aq.bar(ax, [0.0], [3.0], width=0.5, seed=1)
    render(fig)
    key = bars._cache[0]
    ax.set_theta_offset(np.pi / 2)
    render(fig)
    assert bars._cache[0] != key


def test_figures_with_paint_pickle(ax):
    aq.bar(ax, [1, 2], [1, 2], label="bars", seed=1)
    aq.stackplot(ax, [1, 2], [1, 2], [2, 1], labels=["a", "b"], seed=2)
    copy = pickle.loads(pickle.dumps(ax.figure))  # noqa: S301 (our own figure)
    legend = copy.axes[0].legend()
    assert [t.get_text() for t in legend.get_texts()] == ["bars", "a", "b"]
    render(copy)


def test_paint_moved_to_other_axes_leaves_the_legend(ax):
    bars = aq.bar(ax, [1, 2], [1, 2], label="bars", seed=1)
    bars.remove()
    other = ax.figure.add_subplot(2, 1, 2)
    other.add_artist(bars)
    with pytest.warns(UserWarning, match="No artists with labels"):
        assert not ax.legend().get_texts()


def test_strokes_far_off_the_panel_are_cut_away(ax):
    # A stroke 10 000 panels long, zoomed into: painted on a grid the size
    # of the panel, not of the stroke.
    stroke = aq.line(ax, [0.0, 1.0], [0.0, 1.0], seed=1)
    ax.set_xlim(0.5 - 5e-5, 0.5 + 5e-5)
    ax.set_ylim(0.5 - 5e-5, 0.5 + 5e-5)
    image = render(ax.figure)
    ((_, frame),) = stroke._cache[1]
    assert frame.xmax - frame.xmin < 200
    assert image[..., :3].min() < 0.9


def test_charts_are_placed_by_their_transform(ax):
    double = Affine2D().scale(2) + ax.transData
    dots = aq.scatter(ax, X, Y, seed=1, transform=double)
    aq.smooth(ax, X, Y, method="linear", seed=1, transform=double)
    assert ax.dataLim.x0 == pytest.approx(2 * X.min())
    assert ax.dataLim.y1 >= 2 * Y.max()
    assert dots.get_datalim(ax.transData).bounds == pytest.approx(
        (2 * X.min(), 2 * Y.min(), 2 * np.ptp(X), 2 * np.ptp(Y))
    )
    render(ax.figure)


def test_charts_in_axes_coordinates_leave_the_limits(ax):
    ax.set(xlim=(0, 10), ylim=(0, 10))
    aq.bar(ax, [0.5], [0.5], width=0.2, seed=1, transform=ax.transAxes)
    aq.line(ax, [0.1, 0.9], [0.9, 0.1], seed=1, transform=ax.transAxes)
    assert not np.isfinite(ax.dataLim.bounds).any()
    ax.autoscale_view()
    assert ax.get_xlim() == (0, 10)
    assert render(ax.figure)[..., :3].min() < 0.9


GX = np.linspace(-3, 3, 31)
GY = np.linspace(-2, 2, 21)
# Two hills and a hollow: bands with holes, and in several pieces.
GZ = (
    np.exp(-(GX[None] ** 2) - GY[:, None] ** 2)
    + 0.8 * np.exp(-4 * ((GX[None] + 2) ** 2 + (GY[:, None] + 1) ** 2))
    - np.exp(-((GX[None] - 1.5) ** 2) - 4 * (GY[:, None] - 0.5) ** 2)
)


def signed_area(rings):
    """Return the area Matplotlib fills inside rings wound as its contours
    are: outer rings anticlockwise, holes clockwise."""
    return sum(
        shapely.Polygon(r).area * (1 if shapely.is_ccw(shapely.LinearRing(r)) else -1)
        for r in rings
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"levels": 5, "extend": "both"},
        {"levels": [-0.5, 0, 0.25, 0.5], "extend": "max", "corner_mask": False},
        {"levels": [0.01, 0.1, 1], "norm": "log", "extend": "min"},
    ],
)
def test_contourf_is_matplotlibs(ax, kwargs):
    z = np.ma.masked_array(GZ, np.zeros_like(GZ, dtype=bool))
    z[8:12, 12:16] = np.ma.masked
    z[2, 20] = np.nan
    if kwargs.get("norm") == "log":
        z = np.ma.masked_less_equal(z, 0)
    bands = aq.contourf(ax, GX, GY, z, seed=1, **kwargs)
    want = ax.contourf(GX, GY, z, **kwargs)
    assert list(bands.levels) == list(want.levels)
    assert bands.extend == want.extend
    paths = want.get_paths()
    assert len(bands._keys) == len(paths)
    painted = iter(bands._shapes)
    for path in paths:
        rings = [r for r in path.to_polygons(closed_only=False) if len(r) >= 4]
        area = signed_area(rings)
        if area > 0:
            band = next(painted)
            assert band.is_valid
            assert band.area == pytest.approx(area, rel=1e-9)
    # A band with a hole, and one in pieces.
    assert any(
        part.interiors for band in bands._shapes for part in shapely.get_parts(band)
    )
    assert max(len(shapely.get_parts(band)) for band in bands._shapes) > 1
    render(ax.figure)


def test_contourf_takes_matplotlibs_colours(ax):
    cs = aq.contourf(ax, GZ, [-1, 0, 1], colors=["red", "blue"], seed=1)
    assert cs._colours == ["#ff0000", "#0000ff"]
    cs = aq.contourf(ax, GZ, levels=4, cmap="RdBu", vmin=-2, vmax=2, seed=1)
    want = ax.contourf(GZ, levels=4, cmap="RdBu", vmin=-2, vmax=2)
    np.testing.assert_allclose(
        to_rgba_array([c for c, _ in cs._keys]), want.get_facecolor(), atol=0.5 / 255
    )
    # Filled contours take no colour from the axes' cycle, as Matplotlib's.
    assert to_hex(ax._get_patches_for_fill.get_next_color()) == to_hex("C0")


def test_contourf_fades_bands_by_their_colours_opacity(ax):
    # A colormap that fades in from clear, as a heat map's does.
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "fade", [(0, 0, 1, 0), (0, 0, 1, 1)]
    )
    cs = aq.contourf(ax, GZ, [-1, -0.5, 0, 0.5, 1], cmap=cmap, opacity=0.8, seed=1)
    want = to_rgba_array(
        ax.contourf(GZ, [-1, -0.5, 0, 0.5, 1], cmap=cmap).get_facecolor()
    )
    np.testing.assert_allclose(cs.get_opacity(), 0.8 * want[:, 3])
    np.testing.assert_allclose(
        to_rgba_array(cs.cmap.colors)[:, 3], 0.8 * want[:, 3], atol=1e-12
    )
    # Colours with no opacity of their own leave it as given.
    cs = aq.contourf(ax, GZ, [-1, 0, 1], cmap="viridis", opacity=[0.3, 0.6], seed=1)
    assert cs.get_opacity() == [0.3, 0.6]


@pytest.mark.parametrize("extend", ["neither", "min", "max", "both"])
def test_a_colorbar_of_painted_contours_is_matplotlibs(extend):
    fig, (left, right) = plt.subplots(1, 2, figsize=(4, 2), dpi=60)
    levels = [-0.5, 0, 0.25, 0.5]
    cs = aq.contourf(left, GX, GY, GZ, levels, extend=extend, cmap="RdBu", opacity=0.7)
    want = right.contourf(GX, GY, GZ, levels, extend=extend, cmap="RdBu", alpha=0.7)
    painted, matplotlibs = fig.colorbar(cs), fig.colorbar(want)
    fig.canvas.draw()
    assert painted.extend == matplotlibs.extend == extend
    assert list(painted.get_ticks()) == list(matplotlibs.get_ticks()) == levels
    for got, expected in [
        (painted.solids, matplotlibs.solids),
        *zip(painted._extend_patches, matplotlibs._extend_patches, strict=True),
    ]:
        # Paint's colours are bytes.
        np.testing.assert_allclose(
            got.get_facecolor(), expected.get_facecolor(), atol=0.5 / 255
        )
    painted.remove()
    assert cs.colorbar is None


def test_contourf_takes_levels_once(ax):
    assert list(aq.contourf(ax, GZ, [0, 0.5, 1]).levels) == [0, 0.5, 1]
    assert list(aq.contourf(ax, GX, GY, GZ, levels=[0, 1]).levels) == [0, 1]
    with pytest.raises(TypeError, match="levels given twice"):
        aq.contourf(ax, GZ, [0, 1], levels=[0, 1])
    with pytest.raises(TypeError, match="not 5 arguments"):
        aq.contourf(ax, GX, GY, GZ, [0, 1], "extra")
    with pytest.raises(TypeError, match="Elevation"):
        aq.contourf(ax, GZ, crs="EPSG:4326")


def test_contourf_refuses_what_paint_has_no_use_for(ax):
    # As the other charts, through Paint.
    with pytest.raises(AttributeError, match="hatches"):
        aq.contourf(ax, GZ, hatches=["//"])


@pytest.mark.parametrize(
    ("levels", "extend", "error"),
    [([1], "neither", "two or more"), ([1, 0], "neither", "increasing")],
)
def test_contour_paint_refuses_bad_levels(levels, extend, error):
    with pytest.raises(ValueError, match=error):
        aq.ContourPaint([shapely.Polygon()], "red", levels=levels, extend=extend)
    with pytest.raises(ValueError, match="bound 3 bands, not 1"):
        aq.ContourPaint([shapely.Polygon()], "red", levels=[0, 1], extend="both")
    with pytest.raises(ValueError, match="extend"):
        aq.ContourPaint([shapely.Polygon()], "red", levels=[0, 1], extend="all")


def test_missing_values_are_left_unpainted(ax):
    z = GZ.copy()
    z[:, :10] = np.nan
    z = np.ma.masked_array(z, np.zeros_like(z, dtype=bool))
    z[:, 20:] = np.ma.masked
    bands = aq.contourf(ax, GX, GY, z, levels=[-2, 0, 2], corner_mask=False)
    # Painted between the 11th and 20th columns, and nowhere else.
    x0, _, x1, _ = shapely.total_bounds(bands._shapes)
    assert (x0, x1) == pytest.approx((GX[10], GX[19]))
    covered = shapely.union_all(bands._shapes).area
    assert covered == pytest.approx((GX[19] - GX[10]) * 4)
    # The limits are the grid's, as Matplotlib's.
    want = plt.subplots()[1]
    want.contourf(GX, GY, z, levels=[-2, 0, 2])
    assert ax.get_xlim() == want.get_xlim() == (-3, 3)
    assert ax.get_ylim() == want.get_ylim() == (-2, 2)


def test_contourf_takes_items_of_data(ax):
    data = {"x": GX, "y": GY, "z": GZ}
    a = aq.contourf(ax, "x", "y", "z", data=data, levels=[0, 0.5, 1])
    b = aq.contourf(ax, GX, GY, GZ, levels=[0, 0.5, 1])
    assert shapely.equals_exact(a._shapes, b._shapes).all()
    with pytest.raises(KeyError, match="no column 'w'"):
        aq.contourf(ax, "x", "y", "w", data=data)


def test_contour_bands_have_legend_keys(ax):
    cs = aq.contourf(ax, GZ, [-1, 0, 0.5], extend="max", label="all", seed=4)
    keys, labels = cs.legend_elements("z")
    assert labels == [r"$-1.0 < z \leq 0.0$", r"$0.0 < z \leq 0.5$", r"$z > 0.5$"]
    legend = ax.legend(keys, labels)
    assert [k.seed for k in legend.legend_handles] == [4, 4, 4]
    assert [k._colours[0] for k in legend.legend_handles] == [c for c, _ in cs._keys]
    # One entry for the layer, as for other charts.
    assert [t.get_text() for t in ax.legend().get_texts()] == ["all"]
    render(ax.figure)


def test_monochrome_contours_have_a_grey_colorbar(ax):
    cs = aq.contourf(ax, GZ, levels=4, monochrome=True)
    rgb = cs.cmap(np.arange(cs.cmap.N))[:, :3]
    np.testing.assert_allclose(rgb, rgb[:, :1].repeat(3, axis=1))


def test_figures_with_painted_contours_pickle(ax):
    cs = aq.contourf(ax, GZ, levels=4, seed=1)
    ax.figure.colorbar(cs)
    copy = pickle.loads(pickle.dumps(ax.figure))  # noqa: S301 (our own figure)
    render(copy)


def test_contours_are_placed_by_their_transform(ax):
    double = Affine2D().scale(2) + ax.transData
    aq.contourf(ax, GX, GY, GZ, transform=double)
    assert ax.get_xlim() == (-6, 6)
    assert ax.get_ylim() == (-4, 4)
    other = plt.subplots()[1]
    other.set(xlim=(0, 10), ylim=(0, 10))
    aq.contourf(other, GZ, extent=(0, 1, 0, 1), transform=other.transAxes)
    assert not np.isfinite(other.dataLim.bounds).any()
    assert render(other.figure)[..., :3].min() < 0.9


def wedge_angles(shapes) -> np.ndarray:
    """Return the angle of each shape's centroid from the origin, in degrees
    from 0 to 360."""
    c = shapely.centroid(np.asarray(shapes, dtype=object))
    return np.degrees(np.arctan2(shapely.get_y(c), shapely.get_x(c))) % 360


def test_pie_wedges_take_their_share_of_the_circle(ax):
    painted = aq.pie(ax, [1, 2, 3, 6], seed=1)
    areas = shapely.area(painted._shapes)
    # Matplotlib draws the arcs as curves, which become lines.
    np.testing.assert_allclose(
        areas / areas.sum(), [1 / 12, 2 / 12, 3 / 12, 6 / 12], rtol=1e-3
    )
    assert areas.sum() == pytest.approx(np.pi, rel=1e-3)
    np.testing.assert_allclose(wedge_angles(painted._shapes), [15, 60, 135, 270])


@pytest.mark.parametrize(
    ("kwargs", "angles"),
    [
        ({"startangle": 90}, [105, 150, 225, 0]),
        ({"counterclock": False}, [345, 300, 225, 90]),
        ({"counterclock": False, "startangle": 90}, [75, 30, 315, 180]),
    ],
)
def test_pie_wedges_go_round_as_matplotlibs(ax, kwargs, angles):
    painted = aq.pie(ax, [1, 2, 3, 6], seed=1, **kwargs)
    turn = (wedge_angles(painted._shapes) - angles + 180) % 360 - 180
    np.testing.assert_allclose(turn, 0, atol=1e-6)


def test_a_pie_with_a_width_is_a_ring(ax):
    painted = aq.pie(ax, [1, 1], width=0.25, radius=2, center=(3, 4), seed=1)
    area = np.pi * (2**2 - 1.75**2)
    assert shapely.area(painted._shapes).sum() == pytest.approx(area, rel=1e-3)
    ring = shapely.union_all(painted._shapes)
    assert not ring.contains(shapely.Point(3, 4))
    assert ring.contains(shapely.Point(3, 4 + 1.9))


def test_exploded_wedges_move_out(ax):
    painted = aq.pie(ax, [1, 1, 1, 1], explode=[0, 0.5, 0, 0], seed=1)
    distance = shapely.distance(shapely.centroid(painted._shapes), shapely.Point(0, 0))
    assert distance[1] == pytest.approx(distance[0] + 0.5)


def test_an_unnormalised_pie_leaves_a_gap(ax):
    painted = aq.pie(ax, [0.25, 0.25], normalize=False, seed=1)
    assert shapely.area(painted._shapes).sum() == pytest.approx(np.pi / 2, rel=1e-3)


def test_a_pie_sets_the_axes_as_matplotlibs(ax):
    _, theirs = plt.subplots()
    theirs.pie([1, 2, 3], center=(1, 2))
    aq.pie(ax, [1, 2, 3], center=(1, 2), seed=1)
    assert ax.get_xlim() == theirs.get_xlim()
    assert ax.get_ylim() == theirs.get_ylim()
    assert ax.get_aspect() == theirs.get_aspect() == 1
    assert not ax.get_frame_on()
    assert list(ax.get_xticks()) == list(ax.get_yticks()) == []


def test_a_pie_in_a_frame_fits_the_limits(ax):
    aq.pie(ax, [1, 2, 3], radius=3, frame=True, seed=1)
    assert ax.get_frame_on()
    x0, x1 = ax.get_xlim()
    assert x0 <= -3 and x1 >= 3


def test_pie_wedges_take_the_axes_next_colours_as_matplotlib(ax):
    _, theirs = plt.subplots()
    wedges = theirs.pie([1, 2, 3]).wedges
    painted = aq.pie(ax, [1, 2, 3], seed=1)
    assert painted._colours == [to_hex(w.get_facecolor()) for w in wedges]


@pytest.mark.parametrize(
    ("colors", "want"),
    [
        ("red", ["#ff0000"] * 3),
        ((0, 0, 1), ["#0000ff"] * 3),
        (["red", "blue"], ["#ff0000", "#0000ff", "#ff0000"]),
    ],
)
def test_pie_wedges_take_the_colours_in_turn(ax, colors, want):
    assert aq.pie(ax, [1, 2, 3], colors=colors, seed=1)._colours == want


def test_pie_edges_stray_a_quarter_as_far_as_a_fills(ax):
    painted = aq.pie(ax, [1, 2], seed=1)
    assert painted._settings["wobble"] == 0.1
    assert painted._settings["wobble_size"] == 0.625
    given = aq.pie(ax, [1, 2], wobble=0.3, wobble_size=2, seed=1)
    assert given._settings["wobble"] == 0.3
    assert given._settings["wobble_size"] == 2


def test_pie_labels_name_the_wedges_in_a_legend(ax):
    aq.pie(ax, [1, 2, 3], labels=["a", "b", "c"], colors=["red", "green", "blue"])
    handles, labels = ax.get_legend_handles_labels()
    assert labels == ["a", "b", "c"]
    assert [h._shape for h in handles] == [0, 1, 2]
    with pytest.raises(ValueError, match="4 labels for 3 wedges"):
        aq.pie(ax, [1, 2, 3], labels=["a", "b", "c", "d"])


def test_pie_takes_columns_of_data(ax):
    frame = {"share": [1, 3], "out": [0, 0.2]}
    painted = aq.pie(ax, "share", explode="out", data=frame, seed=1)
    areas = shapely.area(painted._shapes)
    assert areas[1] == pytest.approx(3 * areas[0], rel=1e-3)


def test_a_gap_parts_neighbouring_wedges(ax):
    painted = aq.pie(ax, [1, 2, 3, 6], width=0.4, gap=0.05, seed=1)
    shapes = painted._shapes
    neighbours = shapely.distance(shapes, np.roll(shapes, -1))
    np.testing.assert_allclose(neighbours, 0.05, rtol=1e-6)
    # Each of the four borders takes a strip as wide as the gap across the ring.
    ring = np.pi * (1 - 0.6**2)
    assert shapely.area(shapes).sum() == pytest.approx(ring - 4 * 0.05 * 0.4, rel=1e-3)


def test_a_gap_parts_exploded_wedges_too(ax):
    painted = aq.pie(ax, [1, 1, 1], explode=[0.2, 0, 0], gap=0.05, seed=1)
    shapes = painted._shapes
    assert shapely.distance(shapes[1], shapes[2]) == pytest.approx(0.05)
    assert shapely.distance(shapes[0], shapes[1]) > 0.05


def test_a_negative_gap_is_refused(ax):
    with pytest.raises(ValueError, match="gap"):
        aq.pie(ax, [1, 2], gap=-0.1)
