"""Hachure artist: each stage of drawing a panel against ggwatercolor's grob.

The fixtures come from R's ``makeContent()`` for an 80 x 60 mm panel over
synthetic hills in Irish Transverse Mercator.
"""

import matplotlib as mpl
import numpy as np
import pytest
import shapely

from aquarelle._relief import (
    Elevation,
    Hachure,
    covered_cells,
    ground_scale,
    hachure_strokes,
    sample_heights,
)
from aquarelle._hachure import smooth_heights

mpl.use("Agg")
import matplotlib.pyplot as plt

PANEL_MM = (80, 60)
CELL = 0.25


@pytest.fixture
def grob(meta):
    return meta["hachure_grob"]


@pytest.fixture
def elevation(grob, r):
    x0, x1, y0, y1 = grob["hills_extent"]
    # R's NA is a signalling NaN; arithmetic on it warns.
    return Elevation(
        np.where(np.isnan(r("hachure_hills")), np.nan, r("hachure_hills")),
        (x0, y0, x1, y1),
        "EPSG:2157",
    )


def r_heights(r, name):
    z = r(name)
    return np.where(np.isnan(z), np.nan, z)


def centres(x_range, y_range, shape):
    rows, cols = shape
    x = x_range[0] + (np.arange(cols) + 0.5) * (x_range[1] - x_range[0]) / cols
    y = y_range[1] - (np.arange(rows) + 0.5) * (y_range[1] - y_range[0]) / rows
    return np.meshgrid(x, y)


@pytest.mark.parametrize(
    ("name", "x_range", "y_range", "shape"),
    [
        ("hachure_grob_panel", None, None, (240, 320)),
        # Over unknown cells and past the edge, with cells taller than the
        # elevation's, where GDAL widens the kernel.
        ("hachure_grob_edge", (487300, 491100), (703900, 708700), (37, 53)),
    ],
)
def test_panel_heights_match_terra(name, x_range, y_range, shape, grob, elevation, r):
    x, y = centres(x_range or grob["x_range"], y_range or grob["y_range"], shape)
    got, want = sample_heights(elevation, x, y), r_heights(r, name)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    # terra returns single-precision heights.
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-5)


def test_map_scale_is_close_to_r(grob):
    pytest.importorskip("pyproj")
    x0, x1 = grob["x_range"]
    span = (x1 - x0) / 100
    middle = (x0 + x1) / 2
    got = ground_scale(
        "EPSG:2157",
        (middle - span / 2, middle + span / 2),
        np.mean(grob["y_range"]),
        PANEL_MM[0] / 100,
    )
    # sf measures on a sphere (s2); here on the WGS 84 ellipsoid, which is
    # 0.33% longer across a parallel at 53 degrees north.
    assert got == pytest.approx(grob["map_scale"] * 1.00326, rel=1e-4)


def test_masked_and_smoothed_heights_match_r(grob, r):
    z = r_heights(r, "hachure_grob_panel")
    mask = np.atleast_1d(shapely.from_wkt(grob["mask_wkt"]))
    clip = np.atleast_1d(shapely.from_wkt(grob["clip_wkt"]))
    z[covered_cells(z.shape, mask)] = np.nan
    z[~covered_cells(z.shape, clip)] = np.nan
    got = smooth_heights(z, grob["settings"]["smoothing"] / CELL)
    want = r_heights(r, "hachure_grob_heights")
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)


#: mm per ggplot2 line-width unit: R draws ``linewidth * .pt`` in units of
#: 1/96 inch, where ``.pt`` is 72.27 / 25.4.
MM_PER_GGPLOT2_LINEWIDTH = 72.27 / 96


def settings(grob):
    s = dict(grob["settings"])
    for key in ("colour", "alpha", "monochrome"):
        s.pop(key)
    s["linewidth"] = tuple(w * MM_PER_GGPLOT2_LINEWIDTH for w in s["linewidth"])
    return s


def test_strokes_from_r_heights_match_r(grob, r):
    strokes = hachure_strokes(
        r_heights(r, "hachure_grob_heights"), CELL, grob["map_scale"], settings(grob)
    )
    want = r("hachure_grob_segments")
    got = strokes.segments.reshape(-1, 4)
    np.testing.assert_allclose(got, want[:, :4], rtol=0, atol=1e-12)
    # R's widths are in units of 1/96 inch; Matplotlib's in points.
    np.testing.assert_allclose(strokes.widths * 96 / 72, want[:, 4], rtol=1e-12)


def test_artist_draws_the_lines_r_draws(grob, elevation, r):
    # The map scale is measured on the ellipsoid of the panel's CRS.
    pytest.importorskip("pyproj")
    (x0, x1), (y0, y1) = grob["x_range"], grob["y_range"]

    def to_data(geom):
        return shapely.transform(
            shapely.from_wkt(geom),
            lambda p: np.column_stack(
                [x0 + p[:, 0] * (x1 - x0), y0 + p[:, 1] * (y1 - y0)]
            ),
        )

    s = grob["settings"]
    fig = plt.figure(figsize=(PANEL_MM[0] / 25.4, PANEL_MM[1] / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    artist = Hachure(
        elevation,
        s["colour"],
        s["alpha"],
        crs="EPSG:2157",
        mask=to_data(grob["mask_wkt"]),
        clip=to_data(grob["clip_wkt"]),
        **settings(grob),
    )
    ax.add_artist(artist)
    ax.set(xlim=(x0, x1), ylim=(y0, y1))
    renderer = fig.canvas.get_renderer()
    strokes = artist._strokes(renderer, *artist._grid(renderer))
    plt.close(fig)
    want = r("hachure_grob_segments")
    # The same lines; terra's single-precision heights move them slightly.
    assert len(strokes.widths) == len(want)
    np.testing.assert_allclose(
        strokes.segments.reshape(-1, 4), want[:, :4], rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(strokes.widths * 96 / 72, want[:, 4], rtol=1e-5)
    assert artist._rgba == pytest.approx(
        (0x7A / 255, 0x4A / 255, 0x2A / 255, s["alpha"])
    )
    assert grob["col"] == "#7A4A2AD9"
    assert grob["lineend"] == "round"
