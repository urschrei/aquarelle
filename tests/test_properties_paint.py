"""Properties of grids, paint, washes and colour (Hypothesis)."""

import math
from fractions import Fraction

import numpy as np
import pytest
import shapely
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from scipy.ndimage import distance_transform_edt

from aquarelle._colour import grey_bytes, to_grey
from aquarelle._rstats import long_double_product as _long_double_product
from aquarelle._paint import Layer, multiply_layers, paint_alpha, paint_units
from aquarelle._r import INTEGER_MAX
from aquarelle._raster import (
    Frame,
    distance_field,
    rasterise,
    sub_frame,
    window_frame,
)
from aquarelle._wash import shape_wash_alpha, wash_alpha

r_int = st.integers(-INTEGER_MAX, INTEGER_MAX)
shapes_2d = st.tuples(st.integers(1, 16), st.integers(1, 16))
masks = arrays(bool, shapes_2d)
mask_pairs = shapes_2d.flatmap(lambda s: st.tuples(arrays(bool, s), arrays(bool, s)))
unit = st.floats(0, 1)


@st.composite
def frames(draw):
    cell = draw(st.floats(0.05, 2))
    rows, cols = draw(st.integers(1, 20)), draw(st.integers(1, 20))
    xmin, ymin = draw(st.floats(-50, 50)), draw(st.floats(-50, 50))
    return Frame(
        cell=cell,
        rows=rows,
        cols=cols,
        xmin=xmin,
        xmax=xmin + cols * cell,
        ymin=ymin,
        ymax=ymin + rows * cell,
    )


@st.composite
def star_polygons(draw, frame):
    """Draw a simple polygon: points at increasing angles around a centre."""
    n = draw(st.integers(3, 12))
    angles = sorted(
        draw(
            st.lists(
                st.floats(0, 2 * math.pi, exclude_max=True),
                min_size=n,
                max_size=n,
                unique=True,
            )
        )
    )
    cx = draw(st.floats(frame.xmin, frame.xmax))
    cy = draw(st.floats(frame.ymin, frame.ymax))
    radii = draw(st.lists(st.floats(0.1, 1.5), min_size=n, max_size=n))
    size = max(frame.xmax - frame.xmin, frame.ymax - frame.ymin)
    ring = [
        (cx + r * size * math.cos(a), cy + r * size * math.sin(a))
        for r, a in zip(radii, angles, strict=True)
    ]
    polygon = shapely.Polygon(ring)
    assume(polygon.is_valid and polygon.area > 0)
    return polygon


def centres(frame):
    cols = frame.xmin + (np.arange(frame.cols) + 0.5) * frame.cell
    rows = frame.ymax - (np.arange(frame.rows) + 0.5) * frame.cell
    return np.meshgrid(cols, rows)


@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
@given(st.data())
def test_rasterise_marks_cells_whose_centres_are_inside(data):
    frame = data.draw(frames())
    polygon = data.draw(star_polygons(frame))
    x, y = centres(frame)
    # Away from the boundary, where rounding cannot decide the answer.
    near = shapely.distance(shapely.points(x, y), polygon.boundary) < 1e-9 * (
        1 + frame.cell
    )
    want = shapely.contains_xy(polygon, x, y)
    got = rasterise(np.array([polygon]), frame)
    np.testing.assert_array_equal(got[~near], want[~near])


@given(masks)
def test_distance_is_zero_on_shape_and_never_below_exact(mask):
    d = distance_field(mask)
    if not mask.any():
        assert np.all(np.isinf(d))
        return
    assert np.all(d[mask] == 0)
    assert np.all(d[~mask] >= 1)
    exact = distance_transform_edt(~mask).astype(np.float32).astype(np.float64)
    assert np.all(d >= exact)


@given(masks, r_int)
def test_paint_alpha_is_an_opacity_and_seeded(mask, seed):
    a = paint_alpha(
        mask, wobble=1.5, wobble_size=3, pooling_size=4, grain_size=0.5, seed=seed
    )
    assert a.shape == mask.shape
    assert np.all((a >= 0) & (a <= 1))
    np.testing.assert_array_equal(
        a,
        paint_alpha(
            mask, wobble=1.5, wobble_size=3, pooling_size=4, grain_size=0.5, seed=seed
        ),
    )


@given(st.tuples(st.integers(1, 16), st.integers(1, 16)), r_int)
def test_empty_mask_takes_no_paint(dims, seed):
    a = paint_alpha(np.zeros(dims, bool), wobble=0, seed=seed)
    assert np.all(a == 0)


@given(mask_pairs, r_int, st.sampled_from(["out", "in", "both"]))
def test_shape_wash_respects_its_bounds(pair, seed, direction):
    mask, other = pair
    kwargs = {"width": 4, "grain_size": 0.5, "seed": seed}
    blocked = mask | other
    a = shape_wash_alpha(
        mask, blocked=blocked, dry=other, direction=direction, **kwargs
    )
    assert np.all((a >= 0) & (a <= 1))
    if direction == "out":
        assert np.all(a[blocked] == 0)
    elif direction == "in":
        assert np.all(a[~mask] == 0)
    else:
        out = shape_wash_alpha(
            mask, blocked=blocked, dry=other, direction="out", **kwargs
        )
        inner = shape_wash_alpha(
            mask, blocked=blocked, dry=other, direction="in", **kwargs
        )
        np.testing.assert_array_equal(a, np.maximum(out, inner))


@given(
    arrays(
        float,
        st.tuples(st.integers(1, 12), st.integers(1, 12)),
        elements=st.floats(0, 1e6),
    ),
    r_int,
)
def test_wash_never_darkens_with_distance(distance, seed):
    # The same noise for both: only the distances differ.
    near = wash_alpha(distance, 5, grain_size=0.5, seed=seed)
    far = wash_alpha(distance + 1, 5, grain_size=0.5, seed=seed)
    assert np.all(far <= near)


@st.composite
def layers(draw):
    frame = Frame(cell=1, rows=12, cols=12, xmin=0, xmax=12, ymin=0, ymax=12)
    out = []
    for _ in range(draw(st.integers(1, 4))):
        r0, c0 = draw(st.integers(0, 11)), draw(st.integers(0, 11))
        r1, c1 = draw(st.integers(r0 + 1, 12)), draw(st.integers(c0 + 1, 12))
        window = sub_frame(frame, (r0, r1), (c0, c1))
        alpha = draw(arrays(float, window.shape, elements=unit))
        colour = draw(
            st.tuples(st.integers(0, 255), st.integers(0, 255), st.integers(0, 255))
        )
        out.append(Layer(alpha, "#{:02X}{:02X}{:02X}".format(*colour), window))
    return out


@given(layers())
def test_blend_over_white_is_product_of_layers(stack):
    blend = multiply_layers(stack)
    (r0, r1), (c0, c1) = blend.rows, blend.cols
    want = np.ones((r1 - r0, c1 - c0, 3))
    for layer in stack:
        w = layer.window
        rgb = np.array([int(layer.colour[i : i + 2], 16) for i in (1, 3, 5)]) / 255
        block = want[
            w.row_start - r0 : w.row_start - r0 + w.rows,
            w.col_start - c0 : w.col_start - c0 + w.cols,
        ]
        block *= 1 - layer.alpha[..., None] * (1 - rgb)
    rgba = blend.rgba
    assert np.all((rgba >= 0) & (rgba <= 1))
    over_white = rgba[..., :3] * rgba[..., 3:] + (1 - rgba[..., 3:])
    np.testing.assert_allclose(over_white, want, atol=1e-12)


@given(
    st.lists(
        st.tuples(st.integers(0, 255), st.integers(0, 255), st.integers(0, 255)),
        min_size=1,
        max_size=50,
    )
)
def test_to_grey_gives_greys_that_are_fixed(colours):
    grey = grey_bytes(np.array(colours))
    assert np.all(grey[:, 0] == grey[:, 1]) and np.all(grey[:, 1] == grey[:, 2])
    np.testing.assert_array_equal(grey_bytes(grey), grey)


def test_to_grey_of_nothing_is_empty():
    assert to_grey([]) == []


@given(
    st.lists(
        st.tuples(st.sampled_from("abc"), st.sampled_from([0.5, 1.0])), max_size=30
    )
)
def test_paint_units_partition_shapes_in_order(keys):
    fill = [k[0] for k in keys]
    alpha = [k[1] for k in keys]
    assert paint_units(fill, alpha, "feature") == [[i] for i in range(len(keys))]
    units = paint_units(fill, alpha, "fill")
    assert sorted(i for u in units for i in u) == list(range(len(keys)))
    assert [u[0] for u in units] == sorted(u[0] for u in units)
    for u in units:
        assert len({keys[i] for i in u}) == 1


@given(st.data())
def test_window_lies_in_frame_and_covers_bounds(data):
    frame = data.draw(frames())
    x0, x1 = sorted(
        data.draw(
            st.tuples(
                st.floats(frame.xmin, frame.xmax), st.floats(frame.xmin, frame.xmax)
            )
        )
    )
    y0, y1 = sorted(
        data.draw(
            st.tuples(
                st.floats(frame.ymin, frame.ymax), st.floats(frame.ymin, frame.ymax)
            )
        )
    )
    pad = data.draw(st.floats(0, 3))
    w = window_frame(frame, (x0, y0, x1, y1), pad)
    assume(w is not None)
    assert 0 <= w.row_start and w.row_start + w.rows <= frame.rows
    assert 0 <= w.col_start and w.col_start + w.cols <= frame.cols
    tol = 1e-9 * (
        1 + abs(frame.xmin) + abs(frame.ymin) + frame.cell * (frame.rows + frame.cols)
    )
    assert w.xmin <= max(x0 - pad, frame.xmin) + tol
    assert w.xmax >= min(x1 + pad, frame.xmax) - tol
    assert w.ymin <= max(y0 - pad, frame.ymin) + tol
    assert w.ymax >= min(y1 + pad, frame.ymax) - tol


@given(st.floats(1e-150, 1e150), st.floats(1e-150, 1e150))
def test_long_double_product_is_within_an_ulp(a, b):
    # Rounding through 64 bits, then 53, moves the result at most one ulp
    # from the correctly rounded product, and only at a near tie.
    got = _long_double_product(a, b)
    assert abs(got - a * b) <= math.ulp(a * b)
    if got != a * b:
        exact = Fraction(a) * Fraction(b)
        lo, hi = sorted([got, a * b])
        mid = (Fraction(lo) + Fraction(hi)) / 2
        assert abs(exact - mid) <= Fraction(math.ulp(a * b)) / 2**11


@pytest.mark.parametrize("bad", [-0.1, 1.1, math.nan, math.inf])
def test_paint_alpha_refuses_bad_alpha(bad):
    with pytest.raises(ValueError, match="alpha"):
        paint_alpha(np.ones((2, 2), bool), alpha=bad, seed=1)
