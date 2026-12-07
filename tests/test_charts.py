"""Behaviour of the chart functions and legend keys."""

import io
import pickle
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely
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


@pytest.mark.parametrize(("scale", "total"), [("density", 1), ("count", 200)])
def test_density_areas_integrate_to_their_scale(ax, scale, total):
    x = np.random.default_rng(0).normal(size=200)
    area = aq.density(ax, x, scale=scale, gridsize=2048)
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
    area = aq.density(ax, x, scale="scaled", orientation="horizontal", cut=0)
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
        ({"x": X, "scale": "area"}, ValueError, "scale must be"),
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
    smooth = aq.smooth(ax, X, Y, method="lm", level=0.9)
    band, stroke = smooth._shapes
    assert band.covers(stroke)
    assert not aq.smooth(ax, X, Y, method="lm", se=False)._has_band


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
    smooth = aq.smooth(ax, np.full(6, 3.0) + np.arange(6) * 1e-12, Y, method="lm")
    line = shapely.get_coordinates(smooth._shapes[-1])
    np.testing.assert_allclose(line[:, 1], Y.mean())


def test_smooth_key_shows_the_band_it_was_asked_for(ax):
    # Two points: an lm line with no band, but se = True, so the key has one.
    smooth = aq.smooth(ax, [1.0, 2.0], [1.0, 2.0], method="lm", label="fit")
    assert not smooth._has_band
    key = smooth._legend_key(10, 5)
    assert key._has_band
    assert not aq.smooth(ax, X, Y, method="lm", se=False)._legend_key(10, 5)._has_band


def test_loess_without_scikit_misc_says_what_to_do(ax, monkeypatch):
    monkeypatch.setitem(sys.modules, "skmisc.loess", None)
    with pytest.raises(ImportError, match=r"aquarelle\[smooth\]"):
        aq.smooth(ax, X, Y, method="loess")


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"method": "gam"}, ValueError, "method"),
        ({"level": 1.0}, ValueError, "between 0 and 1"),
        ({"level": 0}, ValueError, "between 0 and 1"),
        ({"n": 0}, ValueError, "at least 1"),
        ({"n": 2.5}, TypeError, "whole number"),
    ],
)
def test_smooth_refuses_bad_input(ax, kwargs, error, match):
    with pytest.raises(error, match=match):
        aq.smooth(ax, X, Y, **{"method": "lm", **kwargs})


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
    aq.smooth(ax, X, Y, method="lm", label="fit", seed=3)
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
    aq.smooth(ax, X / 10, Y / 10, method="lm", seed=1)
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
    aq.smooth(ax, X, Y, method="lm", seed=1, transform=double)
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
