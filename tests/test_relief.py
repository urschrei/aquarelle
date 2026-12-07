"""The Hachure artist: inputs, drawing and coordinate systems."""

import io
import sys

import matplotlib as mpl
import numpy as np
import pytest
import shapely
from matplotlib.transforms import Affine2D

import aquarelle
import aquarelle.datasets
from aquarelle import Elevation, Hachure
from aquarelle import _relief as relief

mpl.use("Agg")
import matplotlib.pyplot as plt


def hills(n=60):
    """Return a hill on a slope, on a 100 m grid 6 km wide; the corner is sea."""
    x = np.linspace(0, 6000, n)
    y = np.linspace(6000, 0, n)
    xx, yy = np.meshgrid(x, y)
    z = 300 * np.exp(-((xx - 2500) ** 2 + (yy - 3200) ** 2) / 2e6) + 0.02 * xx
    z[:8, :8] = np.nan
    return Elevation(z, (0, 0, 6000, 6000))


def draw(artist, size=(60, 60), limits=None):
    fig = plt.figure(figsize=(size[0] / 25.4, size[1] / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.add_artist(artist)
    if limits is None:
        limits = artist.get_datalim().bounds
        limits = (limits[0], limits[0] + limits[2], limits[1], limits[1] + limits[3])
    ax.set(xlim=limits[:2], ylim=limits[2:])
    fig.canvas.draw()
    plt.close(fig)
    return artist._cache[1]


def test_hachures_are_drawn_and_cached(monkeypatch):
    artist = Hachure(hills(), seed=1)
    strokes = draw(artist)
    assert len(strokes.segments) > 100
    assert np.all((strokes.segments >= 0) & (strokes.segments <= 1))
    lightest, heaviest = (w * 72.27 / 25.4 * 72 / 96 for w in (0.12, 0.6))
    assert np.all(
        (strokes.widths >= lightest - 1e-12) & (strokes.widths <= heaviest + 1e-12)
    )
    # A redraw at the same size reuses the lines.
    calls = []
    monkeypatch.setattr(artist, "_strokes", calls.append)
    artist.figure.canvas.draw()
    assert calls == []


def test_hachures_follow_a_swapped_function_scale():
    # Same limits, same scale name, different functions: new lines.
    def lines(functions):
        fig = plt.figure(figsize=(60 / 25.4, 60 / 25.4))
        ax = fig.add_axes((0, 0, 1, 1))
        artist = Hachure(hills(), seed=1)
        ax.add_artist(artist)
        for f in functions:
            ax.set_yscale("function", functions=f)
            ax.set(xlim=(0, 6000), ylim=(1, 6000))
            fig.canvas.draw()
        plt.close(fig)
        return artist._cache[1].segments

    root = (lambda v: np.sqrt(np.clip(v, 0, None)), np.square)
    cube = (np.cbrt, lambda v: v**3)
    swapped, fresh = lines([root, cube]), lines([cube])
    assert swapped.shape == fresh.shape
    np.testing.assert_array_equal(swapped, fresh)


def test_same_seed_same_lines():
    a = draw(Hachure(hills(), seed=7))
    b = draw(Hachure(hills(), seed=7))
    np.testing.assert_array_equal(a.segments, b.segments)
    assert not np.array_equal(a.segments, draw(Hachure(hills(), seed=8)).segments)


def test_lines_keep_out_of_the_sea_mask_and_clip():
    elevation = hills()
    whole = draw(Hachure(elevation, seed=3))
    # The sea corner, at the top left, gets none.
    top_left = (whole.segments[:, :, 0] < 7 / 60) & (whole.segments[:, :, 1] > 53 / 60)
    assert not top_left.any()
    assert len(draw(Hachure(elevation, clip=[], seed=3)).segments) == 0
    everything = shapely.box(-1, -1, 6001, 6001)
    assert len(draw(Hachure(elevation, mask=everything, seed=3)).segments) == 0
    half = shapely.box(-1, -1, 3000, 6001)
    right = draw(Hachure(elevation, clip=half, seed=3)).segments
    assert len(right) and np.all(right[:, :, 0] <= 0.5 + 1 / 120)


def test_light_and_exaggeration_change_the_weights():
    base = draw(Hachure(hills(), seed=2))
    lit = draw(Hachure(hills(), light=315, seed=2))
    np.testing.assert_array_equal(base.segments, lit.segments)
    assert not np.array_equal(base.widths, lit.widths)
    steep = draw(Hachure(hills(), exaggeration=3, seed=2))
    assert len(steep.segments) != len(base.segments) or not np.array_equal(
        steep.widths, base.widths
    )
    assert len(draw(Hachure(hills(), exaggeration="auto", seed=2)).segments)


def test_monochrome_draws_in_grey():
    artist = Hachure(hills(), "#7A4A2A", 0.5, monochrome=True)
    r, g, b, a = artist._rgba
    assert r == g == b and a == 0.5


def test_elevation_in_another_crs_is_reprojected():
    pytest.importorskip("pyproj")
    # A hill near Inis Mór, in Irish Transverse Mercator; the axes in
    # longitude and latitude.
    x = np.linspace(480000, 490000, 80)
    y = np.linspace(708000, 700000, 64)
    xx, yy = np.meshgrid(x, y)
    z = 200 * np.exp(-((xx - 485000) ** 2 + (yy - 704000) ** 2) / 4e6)
    elevation = Elevation(z, (480000, 700000, 490000, 708000), "EPSG:2157")
    artist = Hachure(elevation, crs="EPSG:4326", seed=5)
    x0, y0, w, h = artist.get_datalim().bounds
    assert -9.9 < x0 < x0 + w < -9.6
    assert 53.0 < y0 < y0 + h < 53.2
    strokes = draw(artist)
    assert len(strokes.segments) > 50


def test_auto_limits_from_helper():
    fig, ax = plt.subplots()
    artist = aquarelle.hachure(ax, hills(), seed=1)
    assert artist in ax.get_children()
    assert ax.get_xlim() == pytest.approx((0, 6000), abs=400)
    plt.close(fig)


@pytest.mark.parametrize("crs", [None, "EPSG:4326"])
def test_crs_needs_pyproj(monkeypatch, crs):
    # Refused when the layer is made, not when the figure is drawn.
    monkeypatch.setitem(sys.modules, "pyproj", None)
    z = np.zeros((3, 3))
    with pytest.raises(ImportError, match=r"aquarelle\[geo\]"):
        Hachure(Elevation(z, (0, 0, 3, 3), "EPSG:2157"), crs=crs)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"linewidth": (1,)}, "linewidth"),
        ({"linewidth": (-1, 2)}, "linewidth"),
        ({"separation": 0}, "separation"),
        ({"steep_slope": 0}, "steep_slope"),
        ({"min_slope": 91}, "min_slope"),
        ({"exaggeration": "high"}, "exaggeration"),
        ({"exaggeration": -1}, "exaggeration"),
        ({"light_strength": 2}, "light_strength"),
        ({"light": np.nan}, "light"),
        ({"alpha": 1.5}, "alpha"),
        ({"seed": 2.5}, "seed"),
    ],
)
def test_bad_settings_are_refused(kwargs, error):
    with pytest.raises(ValueError, match=error):
        Hachure(hills(), **kwargs)


@pytest.mark.parametrize(
    ("heights", "bounds"),
    [
        (np.zeros(4), (0, 0, 1, 1)),
        (np.full((2, 2), np.inf), (0, 0, 1, 1)),
        (np.zeros((2, 2)), (0, 0, 1)),
        (np.zeros((2, 2)), (1, 0, 0, 1)),
        (np.zeros((2, 2)), (0, 0, np.nan, 1)),
    ],
)
def test_bad_elevations_are_refused(heights, bounds):
    with pytest.raises(ValueError):
        Elevation(heights, bounds)


def test_elevation_must_be_an_elevation():
    with pytest.raises(TypeError, match="Elevation"):
        Hachure(np.zeros((3, 3)))


def test_the_artist_samples_its_grid_whole(monkeypatch):
    # The kernel widens from the grid's steps, so the grid must arrive 2-D.
    seen = []
    sample = relief.sample_heights

    def spy(elevation, x, y):
        seen.append((x.shape, relief._kernel_scale(x)))
        return sample(elevation, x, y)

    monkeypatch.setattr(relief, "sample_heights", spy)
    # 600 cells over 60 mm: 2.5 to each 0.25 mm cell of the grid.
    z = np.random.default_rng(1).normal(size=(600, 600))
    draw(Hachure(Elevation(z, (0, 0, 600, 600)), seed=1), limits=(0, 600, 0, 600))
    ((shape, scale),) = seen
    assert shape == (240, 240)
    assert scale == pytest.approx(0.4)


@pytest.mark.parametrize(
    "position", [(0.1, 0.1, 0, 0), (0.1, 0.1, 0.5, 0), (0.5, 0.5, -0.2, -0.2)]
)
def test_axes_without_area_draw_nothing(position):
    fig, ax = plt.subplots()
    artist = aquarelle.hachure(ax, hills(), seed=1)
    ax.set_position(position)
    fig.savefig(io.BytesIO())
    assert not artist.stale
    plt.close(fig)


def test_heavy_smoothing_is_quick():
    # Sigma of 40 cells once needed a dense kernel of 241 by 241.
    strokes = draw(Hachure(hills(), smoothing=10, seed=1), size=(100, 75))
    assert np.all(np.isfinite(strokes.segments))


def test_overflowing_exaggeration_is_refused():
    with pytest.raises(ValueError, match="too large"):
        draw(Hachure(hills(), exaggeration=1e308, seed=1))


def test_aran_elevation_loads():
    elevation = aquarelle.datasets.aran_elevation()
    z = elevation.heights
    assert z.shape == (313, 569)
    assert elevation.crs == "EPSG:4326"
    x0, y0, x1, y1 = elevation.bounds
    # Cells of 4.5 by 3 seconds of arc.
    assert (x1 - x0) / z.shape[1] == pytest.approx(4.5 / 3600)
    assert (y1 - y0) / z.shape[0] == pytest.approx(3 / 3600)
    land = ~np.isnan(z)
    assert 0.1 < land.mean() < 0.4
    # Whole metres, from the shore to the top of the Burren.
    assert np.all(z[land] == np.round(z[land]))
    assert -5 <= np.nanmin(z) and 300 < np.nanmax(z) < 400


def test_aran_elevation_lies_on_its_land():
    # Heights are kept in every cell that touches the land, as terra's mask
    # does, so the coastal cliffs keep theirs.
    gpd = pytest.importorskip("geopandas")
    elevation = aquarelle.datasets.aran_elevation()
    land = gpd.read_file(aquarelle.datasets.aran_islands()).union_all()
    rows, cols = elevation.heights.shape
    x0, y0, x1, y1 = elevation.bounds
    dx, dy = (x1 - x0) / cols, (y1 - y0) / rows
    xx, yy = np.meshgrid(x0 + np.arange(cols) * dx, y1 - np.arange(rows) * dy)
    shapely.prepare(land)
    touched = shapely.intersects(land, shapely.box(xx, yy - dy, xx + dx, yy))
    np.testing.assert_array_equal(~np.isnan(elevation.heights), touched)


def test_hachures_are_placed_by_their_transform():
    # The axes in km; the hills, and the mask, in metres, which the
    # transform takes: the same lines as on axes in metres.
    def lines(kilometres):
        fig = plt.figure(figsize=(60 / 25.4, 60 / 25.4))
        ax = fig.add_axes((0, 0, 1, 1))
        kwargs = {"mask": shapely.box(-1, -1, 3000, 2000), "seed": 4}
        if kilometres:
            kwargs["transform"] = Affine2D().scale(1 / 1000) + ax.transData
        artist = aquarelle.hachure(ax, hills(), **kwargs)
        limits = (ax.get_xlim(), ax.get_ylim())
        fig.canvas.draw()
        plt.close(fig)
        return limits, artist._cache[1]

    metres, kilometres = lines(False), lines(True)
    np.testing.assert_allclose(np.array(metres[0]) / 1000, kilometres[0])
    assert len(metres[1].segments) > 100
    np.testing.assert_allclose(metres[1].segments, kilometres[1].segments)
    np.testing.assert_allclose(metres[1].widths, kilometres[1].widths)


def test_hachures_in_axes_coordinates_leave_the_limits():
    fig, ax = plt.subplots()
    z = hills().heights
    artist = aquarelle.hachure(
        ax, Elevation(z, (0, 0, 1, 1)), seed=1, transform=ax.transAxes
    )
    assert ax.get_xlim() == (0, 1) and ax.get_ylim() == (0, 1)
    assert not np.isfinite(artist.get_datalim(ax.transData).bounds).all()
    fig.canvas.draw()
    assert len(artist._cache[1].segments) > 100
    plt.close(fig)


def hill_near_inis_mor():
    x = np.linspace(480000, 490000, 80)
    y = np.linspace(708000, 700000, 64)
    xx, yy = np.meshgrid(x, y)
    z = 200 * np.exp(-((xx - 485000) ** 2 + (yy - 704000) ** 2) / 4e6)
    return Elevation(z, (480000, 700000, 490000, 708000), "EPSG:2157")


def test_hachures_on_a_cartopy_map_take_its_projection():
    ccrs = pytest.importorskip("cartopy.crs")
    elevation = hill_near_inis_mor()
    found = []
    for projection, crs in [(ccrs.PlateCarree(), {}), (None, {"crs": "EPSG:4326"})]:
        fig = plt.figure(figsize=(60 / 25.4, 40 / 25.4))
        ax = fig.add_axes((0, 0, 1, 1), projection=projection)
        artist = aquarelle.hachure(ax, elevation, seed=5, **crs)
        ax.set_aspect("auto")
        ax.set(xlim=(-9.85, -9.65), ylim=(53.0, 53.15))
        fig.canvas.draw()
        plt.close(fig)
        found.append(artist._cache[1])
    assert len(found[0].segments) > 50
    np.testing.assert_allclose(found[0].segments, found[1].segments, atol=1e-9)


def test_hachures_on_a_cartopy_map_take_a_crs_as_transform():
    ccrs = pytest.importorskip("cartopy.crs")
    fig = plt.figure(figsize=(60 / 25.4, 40 / 25.4))
    ax = fig.add_axes((0, 0, 1, 1), projection=ccrs.Orthographic(-9.7, 53.1))
    artist = aquarelle.hachure(
        ax, hill_near_inis_mor(), seed=5, transform=ccrs.PlateCarree()
    )
    # Limits in the map's projection: metres from its centre.
    assert -60_000 < ax.get_xlim()[0] < ax.get_xlim()[1] < 60_000
    assert artist._data_crs() == ccrs.PlateCarree()
    fig.canvas.draw()
    assert len(artist._cache[1].segments) > 50
    plt.close(fig)
