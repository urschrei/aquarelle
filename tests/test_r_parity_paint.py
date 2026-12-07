"""Grids, paint, washes and colour, against R's outputs.

Grids and colours equal R's. Opacities are close to R's (see
``conftest.assert_opacity_close``): aquarelle measures exact distances where terra's
are approximate, and computes in NumPy.
"""

import numpy as np
import pytest
import shapely

from aquarelle._colour import grey_bytes, r_bytes, to_grey
from aquarelle._paint import Layer, multiply_layers, paint_alpha, paint_units
from aquarelle._raster import (
    Frame,
    capped_dpi,
    distance_field,
    rasterise,
    sub_frame,
    wash_frame,
    window_frame,
)
from aquarelle._wash import dry_cells, shape_wash_alpha


@pytest.fixture
def frame(meta):
    f = meta["frame"]
    return Frame(
        cell=f["cell"],
        rows=f["dims"][0],
        cols=f["dims"][1],
        xmin=f["xmin"],
        xmax=f["xmax"],
        ymin=f["ymin"],
        ymax=f["ymax"],
    )


@pytest.fixture
def shapes(meta):
    return shapely.from_wkt(meta["shapes_wkt"])


@pytest.fixture
def mask(r):
    return r("frame_mask").astype(bool)


def window(frame, w):
    """Return the frame window R describes with 1-based inclusive rows and columns."""
    return sub_frame(
        frame, (w["rows"][0] - 1, w["rows"][1]), (w["cols"][0] - 1, w["cols"][1])
    )


def test_wash_frame_matches_r(frame):
    got = wash_frame((40, 30), pad=1.4, dpi=150)
    assert got == frame


@pytest.mark.filterwarnings("ignore::aquarelle._raster.ResolutionWarning")
def test_capped_dpi_matches_r(meta):
    # R multiplies in a long double, so the last bit can differ.
    for k in meta["capped_dpi_cases"]:
        assert capped_dpi(tuple(k["size"]), k["dpi"]) == pytest.approx(
            k["capped"], rel=1e-15
        )


def test_window_frame_clamps_infinite_bounds_as_r_does(meta):
    k = meta["window_inf"]
    f = k["frame"]
    frame = Frame(
        cell=f["cell"],
        rows=f["dims"][0],
        cols=f["dims"][1],
        xmin=f["xmin"],
        xmax=f["xmax"],
        ymin=f["ymin"],
        ymax=f["ymax"],
    )
    for bounds, w in zip(k["bounds"], k["windows"], strict=True):
        got = window_frame(frame, tuple(map(float, bounds)), pad=0.7)
        if not w:
            assert got is None
        else:
            assert got == window(frame, w)


def test_paint_units_key_alpha_as_r_does(meta):
    k = meta["paint_units"]
    want = [np.atleast_1d(u).tolist() for u in k["units"]]
    assert paint_units(k["fill"], list(map(float, k["alpha"])), "fill") == want


@pytest.mark.parametrize("key", ["a", "b"])
def test_window_frame_matches_r(key, frame, meta):
    bounds = {"a": (4, 5, 24, 25), "b": (20, 3, 37, 18)}[key]
    w = meta["windows"][key]
    got = window_frame(frame, bounds, pad=1.4)
    assert got == window(frame, w)
    assert (got.xmin, got.xmax, got.ymin, got.ymax) == (
        w["xmin"],
        w["xmax"],
        w["ymin"],
        w["ymax"],
    )


def test_rasterise_matches_terra(frame, shapes, r):
    np.testing.assert_array_equal(
        rasterise(shapes, frame), r("frame_mask").astype(bool)
    )
    np.testing.assert_array_equal(
        rasterise(shapes[:1], frame), r("frame_mask_first").astype(bool)
    )


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_rasterise_refuses_nan_coordinates(frame):
    with pytest.raises(ValueError, match="finite"):
        rasterise(np.array([shapely.Polygon([(0, 0), (1, 0), (np.nan, 1)])]), frame)


def test_distance_is_exact_where_terra_approximates(mask, r):
    # GDAL's proximity is never below the exact distance, and here at most
    # 0.18 cells above it.
    for got, name in (
        (distance_field(mask), "distance_out"),
        (distance_field(~mask), "distance_in"),
    ):
        excess = r(name) - got
        # terra stores distances as 32-bit floats.
        assert np.all(excess >= -(2.0**-23) * got)
        assert excess.max() <= 0.3


@pytest.mark.parametrize("case", [1, 2])
def test_paint_alpha_matches_r(case, frame, mask, r, meta, opacity_close):
    k = meta[f"paint_alpha_{case}"]
    cell = frame.cell
    got = paint_alpha(
        mask,
        alpha=k["alpha"],
        pooling=k["pooling"],
        pooling_size=k["pooling_size"] / cell,
        rim=k["rim"],
        rim_width=k["rim_width"] / cell,
        wobble=k["wobble"] / cell,
        wobble_size=k["wobble_size"] / cell,
        granulation=k["granulation"],
        grain_size=k["grain_size"] / cell,
        seed=k["seed"],
    )
    opacity_close(got, r(f"paint_alpha_{case}"))


def test_dry_cells_match_r(frame, meta, r):
    land = shapely.from_wkt([meta["land_wkt"]])
    dry = dry_cells(land, frame, tolerance=0.5)
    want = r("dry_mask").astype(bool)
    # Only cells whose exact distance is within terra's error of the
    # tolerance can differ.
    distance = distance_field(rasterise(land, frame))
    differ = dry != want
    assert np.all(np.abs(distance[differ] - 0.5 / frame.cell) <= 0.3)


@pytest.mark.parametrize("direction", ["out", "in", "both"])
def test_shape_wash_alpha_matches_r(direction, frame, mask, r, opacity_close):
    dry = r("dry_mask").astype(bool)
    cell = frame.cell
    got = shape_wash_alpha(
        r("frame_mask_first").astype(bool),
        blocked=mask | dry,
        dry=dry,
        direction=direction,
        width=4 / cell,
        alpha=0.75,
        fade=1.6,
        roughness=0.6,
        reach_size=1.75 * 4 / cell,
        granulation=0.5,
        grain_size=0.25 / cell,
        seed=1929,
    )
    opacity_close(got, r(f"wash_{direction}"))


def test_multiply_layers_matches_r(frame, shapes, meta, r, opacity_close):
    a, b = window(frame, meta["windows"]["a"]), window(frame, meta["windows"]["b"])
    alpha_a = paint_alpha(rasterise(shapes[:1], a), alpha=0.6, seed=1)
    alpha_b = paint_alpha(rasterise(shapes[1:2], b), alpha=0.5, seed=2)
    opacity_close(alpha_a, r("multiply_layer_a"))
    opacity_close(alpha_b, r("multiply_layer_b"))

    blend = multiply_layers(
        [Layer(alpha_a, "#B9794F", a), Layer(alpha_b, "#4E9DB5", b)]
    )
    rows, cols = meta["multiply"]["rows"], meta["multiply"]["cols"]
    assert blend.rows == (rows[0] - 1, rows[1])
    assert blend.cols == (cols[0] - 1, cols[1])
    # Compare the blend as it shows over white: where a cell is nearly
    # clear, its colour is divided by a tiny opacity and means little.
    got = r_bytes(blend.rgba) / 255
    want = np.stack([r(f"multiply_rgba_{c + 1}") for c in range(4)], axis=-1) / 255
    for image in (got, want):
        image[..., :3] = 1 - image[..., 3:] * (1 - image[..., :3])
    opacity_close(got, want)


@pytest.mark.parametrize("bad", [np.nan, -0.01, 1.01, np.inf])
def test_r_bytes_refuses_what_rgb_refuses(bad):
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        r_bytes(np.array([0.5, bad]))


def test_to_grey_matches_r(meta):
    assert to_grey(meta["to_grey"]["input"]) == meta["to_grey"]["output"]


def test_grey_bytes_match_r_across_colours(r):
    np.testing.assert_array_equal(grey_bytes(r("to_grey_in")), r("to_grey_out"))
