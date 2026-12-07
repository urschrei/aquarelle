"""Behaviour of the chart functions and legend keys."""

import io
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely
from matplotlib.patches import Rectangle

import aquarelle as aq
from aquarelle._r import unit_seed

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


def test_stackplot_stacks_and_seeds_each_area(ax):
    x = np.arange(4.0)
    a, b = np.array([1, 2, 1, 2.0]), np.array([1, 1, np.nan, 3.0])
    areas = aq.stackplot(ax, x, a, b, labels=["a", "b"], seed=10)
    lower, upper = (shapely.get_coordinates(p._shapes[0]) for p in areas)
    assert lower[:, 1].max() == 2
    np.testing.assert_allclose(upper[:4, 1], a + np.nan_to_num(b))
    assert [p.seed for p in areas] == [unit_seed(10, 1), unit_seed(10, 2)]
    assert [p.get_label() for p in areas] == ["a", "b"]
    with pytest.raises(ValueError, match="one colour per area"):
        aq.stackplot(ax, x, a, b, colors=["red"])
    with pytest.raises(ValueError, match="length of x"):
        aq.stackplot(ax, x, a[:3])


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


def test_smooth_of_integers_is_evaluated_at_each(ax):
    smooth = aq.smooth(ax, np.array([1, 2, 2, 4, 7]), [1, 2, 3, 3, 5], method="lm")
    np.testing.assert_array_equal(
        shapely.get_coordinates(smooth._shapes[1])[:, 0], [1, 2, 4, 7]
    )


def test_loess_without_scikit_misc_says_what_to_do(ax, monkeypatch):
    monkeypatch.setitem(sys.modules, "skmisc.loess", None)
    with pytest.raises(ImportError, match=r"aquarelle\[smooth\]"):
        aq.smooth(ax, X, Y)


def test_smooth_refuses_bad_input(ax):
    with pytest.raises(ValueError, match="method"):
        aq.smooth(ax, X, Y, method="gam")
    with pytest.raises(ValueError, match="at least 2"):
        aq.smooth(ax, [1.0], [1.0], method="lm")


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
