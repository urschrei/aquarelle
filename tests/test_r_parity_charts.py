"""Charts: discs, strokes, legend keys and statistics are close to R's.

The images come from ggwatercolor's ``makeContent()``; the statistics from
base R, called as ggplot2's ``stat_density()`` and ``stat_smooth()`` call it.
"""

import numpy as np
import pytest
import shapely

from aquarelle import _stats
from aquarelle._artist import Brush, Paint, paint_images, paint_settings
from aquarelle._marks import QUAD_SEGS, SMALL_PAINT, Dots, Smooth
from aquarelle._r import unit_seed


def rgba(r, name):
    a = r(name)
    return a.reshape(a.shape[0], -1, 4).astype(np.uint8)


def over_white(image):
    image = np.asarray(image, dtype=np.float64) / 255
    image[..., :3] = 1 - image[..., 3:] * (1 - image[..., :3])
    return image


def assert_images_match(images, names, r, meta, opacity_close):
    assert len(images) == len(names)
    for (image, frame), name in zip(images, names, strict=True):
        assert meta[name]["children"] == 1
        opacity_close(over_white(image), over_white(rgba(r, f"{name}_1")))
        want = meta[name]["frames"][0]
        assert frame.xmin == pytest.approx(want["x"], abs=1e-9)
        assert frame.ymin == pytest.approx(want["y"], abs=1e-9)
        assert frame.xmax - frame.xmin == pytest.approx(want["width"], abs=1e-9)
        assert frame.ymax - frame.ymin == pytest.approx(want["height"], abs=1e-9)


def painted(artist, panel):
    """Return the images ``artist`` paints in a box the size of ``panel``."""
    artist.in_box((0, 0, *panel))
    return artist._images(panel, artist._to_mm(artist._shapes, panel), None)


def test_discs_match_r(r, meta, opacity_close):
    k = meta["discs"]["args"]
    panel = tuple(meta["panel_mm"])
    dots = Dots(
        np.array(k["x"]) * panel[0],
        np.array(k["y"]) * panel[1],
        k["fill"],
        k["alpha"],
        size=np.array(k["size"]) * 0.75,
        seed=k["seed"],
        dpi=k["dpi"],
    )
    images = painted(dots, panel)
    assert len(images) == meta["discs"]["children"]
    for i, (image, frame) in enumerate(images):
        want = meta["discs"]["frames"][i]
        opacity_close(over_white(image), over_white(rgba(r, f"discs_{i + 1}")))
        assert (frame.xmin, frame.ymin) == pytest.approx((want["x"], want["y"]))
        assert frame.xmax - frame.xmin == pytest.approx(want["width"])


def test_strokes_match_r(r, meta, opacity_close):
    k = meta["strokes"]["args"]
    panel = np.array(meta["panel_mm"])
    lines = [shapely.linestrings(np.array(p) * panel) for p in k["paths"]]
    shapes = shapely.buffer(
        lines,
        np.array(k["width"]) / 2,
        quad_segs=QUAD_SEGS,
        cap_style="round",
        join_style="round",
    )
    settings = paint_settings(
        by="feature",
        blend="over",
        pooling=0.25,
        pooling_size=12,
        rim=0.1,
        rim_width=0.5,
        wobble=0.25,
        wobble_size=2.5,
        granulation=0.35,
        grain_size=0.25,
    )
    images = paint_images(
        tuple(panel),
        shapes,
        k["fill"],
        k["alpha"],
        {**settings, **SMALL_PAINT},
        by="feature",
        blend="over",
        seed=unit_seed(k["seed"], 1000),
        dpi=k["dpi"],
        max_cells=1e8,
    )
    assert len(images) == meta["strokes"]["children"]
    for i, (image, frame) in enumerate(images):
        want = meta["strokes"]["frames"][i]
        opacity_close(over_white(image), over_white(rgba(r, f"strokes_{i + 1}")))
        assert (frame.xmin, frame.ymin) == pytest.approx((want["x"], want["y"]))


def test_fill_key_matches_r(r, meta, opacity_close):
    key_mm = tuple(meta["key_mm"])
    layer = Paint([shapely.box(0, 0, 1, 1)], "#6A8F4E", 0.6, seed=5, dpi=300)
    images = painted(layer._legend_key(*key_mm), key_mm)
    assert_images_match(images, ["key_fill"], r, meta, opacity_close)


def test_line_key_matches_r(r, meta, opacity_close):
    key_mm = tuple(meta["key_mm"])
    layer = Brush([[0, 0], [1, 1]], "#4E9DB5", 0.7, width=1.2, seed=8, dpi=300)
    images = painted(layer._legend_key(*key_mm), key_mm)
    assert_images_match(images, ["key_line"], r, meta, opacity_close)


def test_smooth_stroke_matches_r(r, meta, opacity_close):
    # A smooth's line, painted as the first of the strokes R painted.
    k = meta["strokes"]["args"]
    panel = np.array(meta["panel_mm"])
    smooth = Smooth(
        np.array(k["paths"][0]) * panel,
        None,
        k["fill"][0],
        stroke_alpha=k["alpha"][0],
        width=k["width"][0],
        seed=k["seed"],
        dpi=k["dpi"],
    )
    ((image, frame),) = painted(smooth, tuple(panel))
    opacity_close(over_white(image), over_white(rgba(r, "strokes_1")))
    want = meta["strokes"]["frames"][0]
    assert (frame.xmin, frame.ymin) == pytest.approx((want["x"], want["y"]))


def test_point_key_matches_r(r, meta, opacity_close):
    key_mm = tuple(meta["key_mm"])
    layer = Dots([0], [0], "#B9794F", 0.55, size=5 * 0.75, seed=6, dpi=300)
    images = painted(layer._legend_key(*key_mm), key_mm)
    assert_images_match(images, ["key_point"], r, meta, opacity_close)


def test_smooth_key_matches_r(r, meta, opacity_close):
    key_mm = tuple(meta["key_mm"])
    layer = Smooth(
        [[0, 0], [1, 1]], shapely.box(0, 0, 1, 1), "#4E9DB5", 0.3, seed=7, dpi=300
    )
    images = painted(layer._legend_key(*key_mm), key_mm)
    assert_images_match(
        images, ["key_smooth_1", "key_smooth_2"], r, meta, opacity_close
    )


@pytest.fixture
def sample(meta):
    return {
        k: np.array(v) if isinstance(v, list) else v for k, v in meta["stats"].items()
    }


def test_bandwidths_match_r(sample):
    assert _stats.bw_nrd0(sample["x"]) == pytest.approx(sample["bw_nrd0"], rel=1e-14)
    assert _stats.bw_nrd(sample["x"]) == pytest.approx(sample["bw_nrd"], rel=1e-14)
    assert _stats.bw_nrd0(sample["ties"]) == pytest.approx(sample["bw_ties"], rel=1e-14)


# R's density() from 4.4 spreads the kernel over a grid a little wider than
# R 4.3's, which made the fixtures: with R 4.3's grid the estimates agree to
# rounding, and with 4.4's to about a thousandth of the peak.
DENSITY_RTOL = 2e-3


@pytest.mark.parametrize(
    ("name", "weighted", "bw", "adjust"),
    [("density", False, "nrd0", 1), ("density_weighted", True, "nrd", 0.5)],
)
def test_densities_match_r(sample, name, weighted, bw, adjust):
    w = sample["w"] if weighted else None
    want = sample[name]
    grid, d = _stats.kde(sample["x"], w, bw=bw, adjust=adjust, old_coords=True)
    np.testing.assert_allclose(grid[[0, -1]], [sample["x"].min(), sample["x"].max()])
    np.testing.assert_allclose(d, want, rtol=0, atol=1e-13 * want.max())
    _, d = _stats.kde(sample["x"], w, bw=bw, adjust=adjust)
    assert np.max(np.abs(d - want)) <= DENSITY_RTOL * want.max()


def test_lm_band_matches_r(sample):
    k = sample["lm"]
    fit = _stats.fit_lm(sample["x"], sample["y"], sample["at"], level=k["level"])
    np.testing.assert_allclose(fit.y, k["fit"], rtol=1e-12)
    np.testing.assert_allclose(fit.ymin, k["lwr"], rtol=1e-12)
    np.testing.assert_allclose(fit.ymax, k["upr"], rtol=1e-12)


def test_loess_band_matches_r(sample):
    pytest.importorskip("skmisc")
    k = sample["loess"]
    fit = _stats.fit_loess(
        sample["x"], sample["y"], sample["at"], level=k["level"], span=k["span"]
    )
    np.testing.assert_allclose(fit.y, k["fit"], rtol=1e-10)
    np.testing.assert_allclose(fit.ymin, k["lwr"], rtol=1e-10)
    np.testing.assert_allclose(fit.ymax, k["upr"], rtol=1e-10)


def test_loess_past_500_points_matches_r(sample):
    pytest.importorskip("skmisc")
    k = {key: np.asarray(v) for key, v in sample["loess_big"].items()}
    fit = _stats.fit_loess(k["x"], k["y"], k["at"])
    np.testing.assert_allclose(fit.y, k["fit"], rtol=1e-10)
    np.testing.assert_allclose(fit.ymin, k["lwr"], rtol=1e-10)
    np.testing.assert_allclose(fit.ymax, k["upr"], rtol=1e-10)


def test_loess_on_ties_draws_rs_line(sample):
    pytest.importorskip("skmisc")
    k = {key: np.asarray(v) for key, v in sample["loess_ties"].items()}
    with pytest.warns(_stats.LoessWarning):
        fit = _stats.fit_loess(k["x"], k["y"], k["at"])
    np.testing.assert_allclose(fit.y, k["fit"], rtol=1e-10)


@pytest.mark.parametrize("reverse", [False, True])
def test_areas_stack_as_ggplot2(meta, reverse):
    series = [(np.array(g["x"], float), np.array(g["y"], float)) for g in meta["areas"]]
    if reverse:
        # Reversed, the last area is outermost: as ggplot2 with the groups
        # in the other order.
        series.reverse()
    got = _stats.stack_areas(_stats.align_areas(series), reverse=reverse)
    if reverse:
        got.reverse()
    for (x, lo, hi), want in zip(got, meta["areas"], strict=True):
        np.testing.assert_allclose(x, want["at"], rtol=1e-12)
        # Below 0, ggplot2 keeps ymin at the end nearer 0: the same span.
        ends = np.array([want["ymin"], want["ymax"]])
        np.testing.assert_allclose(lo, ends.min(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(hi, ends.max(axis=0), rtol=1e-12, atol=1e-12)


def test_bars_stack_and_count_as_ggplot2(meta):
    import matplotlib.pyplot as plt  # noqa: PLC0415 (only here)

    import aquarelle as aq  # noqa: PLC0415 (only here)

    k = meta["bars"]
    fig, ax = plt.subplots()
    try:
        bounds = shapely.bounds(aq.bar(ax, k["x"], k["y"])._shapes)
        np.testing.assert_allclose(
            bounds, np.column_stack([k[v] for v in ("xmin", "ymin", "xmax", "ymax")])
        )
        c = k["counted"]
        bounds = shapely.bounds(aq.bar(ax, c["x"])._shapes)
        np.testing.assert_allclose(
            bounds[:, [0, 2]], np.column_stack([c["xmin"], c["xmax"]])
        )
        np.testing.assert_allclose(bounds[:, 3], c["count"])
    finally:
        plt.close(fig)
