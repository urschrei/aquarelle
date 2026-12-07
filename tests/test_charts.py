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


def test_bars_count_categories(ax):
    bars = aq.bar(ax, ["b", "a", "b", "c", "b"])
    heights = {round(b[0]): b[3] for b in shapely.bounds(bars._shapes)}
    # Categories are numbered in order of appearance, as by ax.bar().
    assert heights == {0: 3, 1: 1, 2: 1}
    assert ax.get_ylim()[0] == 0


def test_bars_are_nine_tenths_of_the_gap_wide(ax):
    bars = aq.bar(ax, [0.0, 0.5, 2.0], [1, 2, 3])
    widths = np.diff(shapely.bounds(bars._shapes)[:, [0, 2]]).ravel()
    np.testing.assert_allclose(widths, 0.45)
    bars = aq.bar(ax, [0.0, 0.5], [1, 2], width=[0.1, 0.2], bottom=1)
    np.testing.assert_allclose(
        shapely.bounds(bars._shapes)[:, [1, 3]], [[1, 2], [1, 3]]
    )


def test_counted_bars_count_zero_among_the_gaps(ax):
    # As geom_bar(): positions 2 and 3, with 0, are 1 apart at least.
    bars = aq.bar(ax, [2.0, 3.0, 3.0])
    widths = np.diff(shapely.bounds(bars._shapes)[:, [0, 2]]).ravel()
    np.testing.assert_allclose(widths, 0.9)
    bars = aq.bar(ax, [0.25, 3.0, 3.0])
    widths = np.diff(shapely.bounds(bars._shapes)[:, [0, 2]]).ravel()
    np.testing.assert_allclose(widths, 0.225)


def test_bars_on_categories_are_nine_tenths_wide(ax):
    aq.bar(ax, ["a", "b", "c"], [1, 2, 3])
    bars = aq.bar(ax, ["a", "c"], [1, 2])
    widths = np.diff(shapely.bounds(bars._shapes)[:, [0, 2]]).ravel()
    np.testing.assert_allclose(widths, 0.9)


def test_bars_at_one_position_stack(ax):
    bars = aq.bar(ax, [1, 1, 2, 1, 1], [2, -1, 3, 1, -2])
    np.testing.assert_allclose(
        shapely.bounds(bars._shapes)[:, [1, 3]],
        [[0, 2], [-1, 0], [0, 3], [2, 3], [-3, -1]],
    )
    # Unless told where they start, as by Matplotlib.
    bars = aq.bar(ax, [1, 1], [2, 1], bottom=0)
    np.testing.assert_allclose(
        shapely.bounds(bars._shapes)[:, [1, 3]], [[0, 2], [0, 1]]
    )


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
        shapely.bounds(bars._shapes), [[0, 0.55, 3, 1.45], [-1, 1.55, 0, 2.45]]
    )
    assert 0 in bars.sticky_edges.x


def test_bars_with_missing_values_are_not_painted(ax):
    bars = aq.bar(ax, [1, 2, 3], [1, np.nan, 2])
    assert len(bars._shapes) == 2


def test_fill_between_takes_single_values_and_drops_gaps(ax):
    x = np.array([3, 1, 2, np.nan, 4.0])
    area = aq.fill_between(ax, x, [1, 2, 3, 4, np.nan], 0)
    # Sorted by x, with incomplete rows dropped.
    assert area._shapes[0].area == pytest.approx(0.5 * (2 + 3) + 0.5 * (3 + 1))
    with pytest.raises(ValueError, match="one value or 5"):
        aq.fill_between(ax, x, [1, 2])


def outline(area):
    """Return an area's upper and lower edges, each sorted by x."""
    ring = shapely.get_coordinates(area)[:-1]
    half = len(ring) // 2
    return ring[:half], ring[half:][::-1]


def test_stackplot_stacks_as_ggplot2(ax):
    x = np.arange(4.0)
    a, b = np.array([1, 2, 1, 2.0]), np.array([1, 1, np.nan, 3.0])
    areas = aq.stackplot(ax, x, a, b, labels=["a", "b"], seed=10)
    first, second = areas._shapes
    # The first area is on top; the gap in b is interpolated across.
    b_filled = np.array([1, 1, 2, 3.0])
    top, bottom = outline(first)
    np.testing.assert_allclose(np.interp(x, *top.T), a + b_filled)
    np.testing.assert_allclose(np.interp(x, *bottom.T), b_filled)
    top, bottom = outline(second)
    np.testing.assert_allclose(np.interp(x, *top.T), b_filled)
    np.testing.assert_allclose(bottom[:, 1], 0)
    # One layer, with an entry per area, whose keys share its seed.
    assert areas.seed == 10
    legend = ax.legend()
    assert [t.get_text() for t in legend.get_texts()] == ["a", "b"]
    assert [k.seed for k in legend.legend_handles] == [10, 10]
    colours = [k._colours[0] for k in legend.legend_handles]
    assert colours == areas._colours
    render(ax.figure)


def test_stackplot_stacks_below_zero_downwards(ax):
    x = np.array([0.0, 1, 2])
    areas = aq.stackplot(ax, x, [1, -1, -2.0], [1, 1, 1.0], reverse=True)
    first, second = areas._shapes
    # Below 0, the first area hangs from 0, and the second does not rest on
    # it; above 0, with reverse, the first is innermost.
    assert first.bounds[1] == pytest.approx(-2) and second.bounds[1] >= 0
    assert outline(second)[1][0, 1] == pytest.approx(1)
    # The first crosses 0 at x = 0.5, where its outline meets 0.
    assert np.isclose(shapely.get_coordinates(first), [0.5, 0]).all(axis=1).any()


def test_stackplot_pads_areas_within_their_own_range(ax):
    areas = aq.stackplot(ax, [0.0, 1, 2, 3], [1, 1, np.nan, np.nan], [1, 1, 1, 1.0])
    short, long = areas._shapes
    assert short.bounds[2] == pytest.approx(1, abs=0.01)
    assert long.bounds[0] == pytest.approx(0, abs=0.01)
    assert long.bounds[2] == pytest.approx(3, abs=0.01)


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
    area = aq.density(ax, x, scale=scale, n=2048)
    # The range of the sample holds nearly all of the density.
    assert area._shapes[0].area == pytest.approx(total, rel=0.03)


def test_scaled_density_peaks_at_one(ax):
    x = np.random.default_rng(1).gamma(2, size=100)
    area = aq.density(ax, x, scale="scaled", orientation="horizontal")
    x0, y0, x1, y1 = area._shapes[0].bounds
    assert (x0, x1) == (0, pytest.approx(1))
    assert (y0, y1) == pytest.approx((x.min(), x.max()))
    assert 0 in area.sticky_edges.x


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"x": [1.0]}, ValueError, "at least 2"),
        ({"x": X, "n": 10.0}, TypeError, "whole number"),
        ({"x": X, "n": 0}, ValueError, "at least 1"),
        ({"x": X, "weights": [1, 1, 1, 1, 1, np.nan]}, ValueError, "finite"),
        ({"x": X, "weights": [1, 1, 1, 1, 1, -1]}, ValueError, "negative"),
        ({"x": X, "weights": np.zeros(6)}, ValueError, "all be zero"),
        ({"x": X, "scale": "area"}, ValueError, "scale must be"),
        ({"x": X, "bw": "silverman"}, ValueError, "bw must be"),
        ({"x": X, "bw": -1}, ValueError, "positive"),
        ({"x": X, "bw": 1e-200, "adjust": 1e-200}, ValueError, "too small"),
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


def test_line_runs_in_order_of_x(ax):
    stroke = aq.line(ax, [3, 1, np.nan, 2], [0, 1, 5, 2])
    np.testing.assert_array_equal(
        shapely.get_coordinates(stroke._shapes[0]), [[1, 1], [2, 2], [3, 0]]
    )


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
    # Positions reach ggplot2's statistics as doubles, integers too.
    smooth = aq.smooth(ax, np.array([1, 2, 2, 4, 7]), [1, 2, 3, 3, 5], method="lm")
    line = shapely.get_coordinates(smooth._shapes[1])
    np.testing.assert_allclose(line[:, 0], np.linspace(1, 7, 80))


def test_smooth_of_one_distinct_x_paints_nothing(ax):
    assert len(aq.smooth(ax, [2.0, 2.0, 2.0], [1, 2, 3], method="lm")._shapes) == 0
    assert len(aq.smooth(ax, [1.0], [1.0], method="lm")._shapes) == 0


def test_lm_of_x_that_barely_varies_is_the_mean(ax):
    # R's pivoting drops the slope.
    smooth = aq.smooth(ax, np.full(6, 3.0) + np.arange(6) * 1e-12, Y, method="lm")
    line = shapely.get_coordinates(smooth._shapes[-1])
    np.testing.assert_allclose(line[:, 1], Y.mean())


def test_smooth_key_shows_the_band_it_was_asked_for(ax):
    # Two points: an lm line with no band, but se = True, as ggplot2's key.
    smooth = aq.smooth(ax, [1.0, 2.0], [1.0, 2.0], method="lm", label="fit")
    assert not smooth._has_band
    key = smooth._legend_key(10, 5)
    assert key._has_band
    assert not aq.smooth(ax, X, Y, method="lm", se=False)._legend_key(10, 5)._has_band


def test_loess_without_scikit_misc_says_what_to_do(ax, monkeypatch):
    monkeypatch.setitem(sys.modules, "skmisc.loess", None)
    with pytest.raises(ImportError, match=r"aquarelle\[smooth\]"):
        aq.smooth(ax, X, Y)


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
        aq.smooth(ax, X, Y, span=0.1)


def test_loess_warns_and_leaves_out_a_band_it_cannot_estimate(ax):
    pytest.importorskip("skmisc")
    x = np.array([1.0, 1, 1, 2, 2, 2, 3, 3, 3, 4])
    y = np.sin(x) + np.arange(10) / 10
    with pytest.warns(aq.LoessWarning):
        smooth = aq.smooth(ax, x, y)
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
