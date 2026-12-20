"""Properties of grids, paint, washes and colour (Hypothesis)."""

import math

import numpy as np
import pytest
import shapely
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from scipy.ndimage import distance_transform_edt

from aquarelle._artist import (
    colour_raster,
    composite,
    paint_images,
    paint_settings,
)
from aquarelle._colour import colour_bytes, grey_bytes, to_grey
from aquarelle._core import composite_images, distance_grids
from aquarelle._paint import (
    Layer,
    multiply_layers,
    paint_alpha,
    paint_alphas,
    paint_units,
    shared_edges,
)
from aquarelle import _raster
from aquarelle._r import INTEGER_MAX
from aquarelle._raster import (
    Frame,
    distance_field,
    downsample,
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


@given(st.data())
def test_rasterise_marks_cells_whose_centres_are_inside(data):
    frame = data.draw(st.one_of(frames(), far_frames()))
    polygons = data.draw(st.lists(star_polygons(frame), min_size=1, max_size=3))
    x, y = centres(frame)
    want = np.logical_or.reduce([shapely.contains_xy(p, x, y) for p in polygons])
    np.testing.assert_array_equal(rasterise(np.array(polygons), frame), want)


@st.composite
def snapped_polygons(draw, frame):
    """Draw polygons, some with a hole, whose vertices lie on half-cell steps.

    Many cell centres then lie exactly on an edge, a vertex or a horizontal
    edge, where the scanline leaves the decision to GEOS.
    """
    step = frame.cell / 2
    ix = st.integers(-2, 2 * frame.cols + 2)
    iy = st.integers(-2, 2 * frame.rows + 2)

    def ring(size):
        # Sorted by angle about their mean, the points make a simple ring.
        points = np.array(
            draw(st.lists(st.tuples(ix, iy), min_size=3, max_size=size, unique=True)),
            dtype=float,
        )
        centre = points.mean(axis=0)
        points = points[np.argsort(np.arctan2(*(points - centre).T[::-1]))]
        return shapely.Polygon(
            np.column_stack(
                [frame.xmin + points[:, 0] * step, frame.ymin + points[:, 1] * step]
            )
        )

    polygon = ring(10)
    assume(polygon.is_valid and polygon.area > 0)
    if draw(st.booleans()):
        hole = ring(6)
        if hole.is_valid and hole.area > 0:
            polygon = polygon.difference(hole)
    assume(not polygon.is_empty and polygon.geom_type in ("Polygon", "MultiPolygon"))
    return polygon


@st.composite
def far_frames(draw):
    """Frames far from the origin, as in projected coordinates."""
    frame = draw(frames())
    dx, dy = draw(st.floats(-1e7, 1e7)), draw(st.floats(-1e7, 1e7))
    return Frame(
        cell=frame.cell,
        rows=frame.rows,
        cols=frame.cols,
        xmin=frame.xmin + dx,
        xmax=frame.xmin + dx + frame.cols * frame.cell,
        ymin=frame.ymin + dy,
        ymax=frame.ymin + dy + frame.rows * frame.cell,
    )


@given(st.data())
def test_rasterise_decides_centres_on_the_boundary_as_geos(data):
    frame = data.draw(st.one_of(frames(), far_frames()))
    polygons = data.draw(st.lists(snapped_polygons(frame), min_size=1, max_size=3))
    x, y = centres(frame)
    want = np.logical_or.reduce([shapely.contains_xy(p, x, y) for p in polygons])
    np.testing.assert_array_equal(rasterise(np.array(polygons), frame), want)


@given(st.data(), st.integers(1, 40))
def test_rasterise_counts_crossings_in_batches(data, batch):
    # A few crossings at a time, as jagged outlines over many rows are.
    frame = data.draw(st.one_of(frames(), far_frames()))
    polygons = data.draw(st.lists(snapped_polygons(frame), min_size=1, max_size=3))
    x, y = centres(frame)
    want = np.logical_or.reduce([shapely.contains_xy(p, x, y) for p in polygons])
    whole = _raster._CROSSINGS
    _raster._CROSSINGS = batch
    try:
        got = rasterise(np.array(polygons), frame)
    finally:
        _raster._CROSSINGS = whole
    np.testing.assert_array_equal(got, want)


@pytest.mark.filterwarnings("ignore:.*encountered in contains_xy:RuntimeWarning")
def test_rasterise_leaves_huge_coordinates_to_geos():
    # Crossings computed from coordinates this large could overflow; GEOS's
    # own arithmetic overflows too, but the answer is still GEOS's.
    frame = Frame(
        cell=1e300, rows=4, cols=4, xmin=-2e300, xmax=2e300, ymin=-2e300, ymax=2e300
    )
    polygon = shapely.Polygon([(-1.5e300, -1.5e300), (1.7e300, -1e300), (0, 1.9e300)])
    x, y = centres(frame)
    np.testing.assert_array_equal(
        rasterise(np.array([polygon]), frame), shapely.contains_xy(polygon, x, y)
    )


@given(masks)
def test_distance_is_to_the_nearest_shape_cell(mask):
    d = distance_field(mask)
    if not mask.any():
        assert np.all(np.isinf(d))
        return
    rows, cols = np.indices(mask.shape)
    tr, tc = np.nonzero(mask)
    exact = np.hypot(rows[..., None] - tr, cols[..., None] - tc).min(axis=-1)
    np.testing.assert_allclose(d, exact, rtol=1e-12)


@given(
    st.lists(
        arrays(bool, st.tuples(st.integers(1, 40), st.integers(1, 40))),
        max_size=5,
    ),
    st.integers(1, 6),
)
def test_distances_are_scipys_to_the_bit(masks, threads):
    for mask, got in zip(masks, distance_grids(masks, threads), strict=True):
        if mask.any():
            np.testing.assert_array_equal(got, distance_transform_edt(~mask))
        else:
            assert np.all(np.isinf(got))


def test_large_distances_are_scipys_to_the_bit():
    rng = np.random.default_rng(1)
    mask = rng.random((700, 450)) < 0.0005
    mask[300:320, 100:400] = True
    for threads in (1, 4):
        (got,) = distance_grids([mask], threads)
        np.testing.assert_array_equal(got, distance_transform_edt(~mask))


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


@given(mask_pairs, r_int, st.floats(0.5, 6))
def test_a_tucked_wash_runs_only_under_its_own_shape(pair, seed, tuck):
    mask, other = pair
    other &= ~mask
    blocked = mask | other
    kwargs = {"blocked": blocked, "width": 4, "grain_size": 0.5, "seed": seed}
    a = shape_wash_alpha(mask, tuck=tuck, **kwargs)
    edge = shape_wash_alpha(mask, **kwargs)
    # Outside the shapes the wash is unchanged; under the other shape and
    # deep under its own, there is none.
    np.testing.assert_array_equal(a[~blocked], edge[~blocked])
    assert np.all(a[other] == 0)
    assert np.all(a[mask & (distance_field(~blocked) >= tuck)] == 0)
    assert np.all((a >= 0) & (a <= 1))


def test_a_tucked_wash_fills_the_edge_of_its_shape():
    mask = np.zeros((12, 12), dtype=bool)
    mask[3:9, 3:9] = True
    kwargs = {"width": 4, "roughness": 0, "granulation": 0, "seed": 1}
    a = shape_wash_alpha(mask, tuck=2.5, **kwargs)
    # The edge cells and the ones beside them, but not the middle.
    assert np.all(a[3, 3:9] > 0)
    assert np.all(a[4, 4:8] > 0)
    assert np.all(a[5:7, 5:7] == 0)
    assert a[4, 5] < a[3, 5]
    np.testing.assert_array_equal(shape_wash_alpha(mask, tuck=0, **kwargs)[mask], 0)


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


@given(st.lists(st.tuples(masks, unit, r_int), max_size=6), st.integers(1, 40))
def test_fills_painted_together_are_each_fill(fills, batch):
    # Fills computed in batches, with their noise and distances together on
    # several threads, are the fills painted one by one.
    settings = {
        "pooling": 0.3,
        "pooling_size": 4,
        "rim": 0.2,
        "rim_width": 1.5,
        "wobble": 1.5,
        "wobble_size": 3,
        "granulation": 0.4,
        "grain_size": 0.7 if batch % 2 else 2.5,
    }
    grids, alphas, seeds = zip(*fills, strict=True) if fills else ((), (), ())
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("aquarelle._paint.BATCH_CELLS", batch)
        together = list(paint_alphas(grids, alphas, seeds, **settings))
    for (mask, alpha, seed), got in zip(fills, together, strict=True):
        want = paint_alpha(mask, alpha=alpha, seed=seed, **settings)
        np.testing.assert_array_equal(got, want)


#: Paint settings with no wobble, for fills whose edges are given.
_FLAT_EDGE = {
    "pooling": 0.3,
    "pooling_size": 4,
    "rim": 0.2,
    "rim_width": 1.5,
    "wobble": 0,
    "wobble_size": 3,
    "granulation": 0.4,
    "grain_size": 2.5,
}


@given(masks, unit, r_int)
def test_given_edges_replace_only_the_edge_noise(mask, alpha, seed):
    # A flat edge field paints as no wobble does: the pooling and grain
    # are drawn as they are when the fill draws its own edge.
    (got,) = paint_alphas(
        [mask],
        [alpha],
        [seed],
        **{**_FLAT_EDGE, "wobble": 2},
        edges=[np.zeros(mask.shape)],
    )
    (want,) = paint_alphas([mask], [alpha], [seed], **_FLAT_EDGE)
    np.testing.assert_array_equal(got, want)


@given(masks, st.floats(0, 4), r_int, r_int, st.integers(0, 2**32 - 1))
def test_neighbours_with_opposite_edges_cover_each_cell_once(
    mask, wobble, seed_a, seed_b, noise
):
    # Two fills that share a boundary, one with the edge field and one with
    # its negative, move the boundary together: with no pooling, rim or
    # grain, their opacities add up to 1 in every cell.
    assume(mask.any() and not mask.all())
    edge = np.random.default_rng(noise).uniform(-1, 1, mask.shape)
    plain = {**_FLAT_EDGE, "pooling": 0, "rim": 0, "granulation": 0, "wobble": wobble}
    a, b = paint_alphas(
        [mask, ~mask], [1, 1], [seed_a, seed_b], **plain, edges=[edge, -edge]
    )
    np.testing.assert_allclose(a + b, 1, atol=1e-12)


def test_paint_alphas_refuses_edges_that_do_not_fit():
    mask = np.ones((2, 3), bool)
    with pytest.raises(ValueError, match="more fields than there are masks"):
        list(paint_alphas([mask], [0.5], [1], **_FLAT_EDGE, edges=[mask, mask]))
    with pytest.raises(ValueError, match="fewer fields than there are masks"):
        list(paint_alphas([mask, mask], [0.5] * 2, [1, 2], **_FLAT_EDGE, edges=[mask]))
    with pytest.raises(ValueError, match="edge field has shape"):
        list(paint_alphas([mask], [0.5], [1], **_FLAT_EDGE, edges=[np.zeros((3, 2))]))


def _plain_paint(wobble: float) -> dict:
    """Paint settings with no pooling, rim or grain: a fill's opacity at
    full strength is how much of each cell it covers."""
    return paint_settings(
        merge=False,
        blend="over",
        pooling=0,
        pooling_size=4,
        rim=0,
        rim_width=0.5,
        wobble=wobble,
        wobble_size=2.5,
        granulation=0,
        grain_size=0.25,
    )


def _covered(
    shapes,
    panel: tuple[float, float],
    wobble: float,
    seed: int,
    edges: str,
    parity=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paint ``shapes`` at full opacity with :func:`_plain_paint`, and return
    the sum of their opacities, as bytes, over the frame, with the x and y
    of the cells' centres in mm."""
    images = paint_images(
        panel,
        shapes,
        ["#B9794F"] * len(shapes),
        [1] * len(shapes),
        _plain_paint(wobble),
        by="feature",
        blend="over",
        seed=seed,
        dpi=150,
        max_cells=1e6,
        edges=edges,
        parity=parity,
    )
    assert len(images) == len(shapes)
    w = images[0][1]
    rows = max(w.row_start + w.rows for _, w in images)
    cols = max(w.col_start + w.cols for _, w in images)
    total = np.zeros((rows, cols))
    for image, w in images:
        total[
            w.row_start : w.row_start + w.rows, w.col_start : w.col_start + w.cols
        ] += image[..., 3]
    w = images[0][1]
    x = w.xmin - w.col_start * w.cell + (np.arange(cols) + 0.5) * w.cell
    y = w.ymax + w.row_start * w.cell - (np.arange(rows) + 0.5) * w.cell
    return total, x, y


@given(r_int, st.floats(0.2, 2))
def test_contour_bands_meet_without_gaps(seed, wobble):
    # Three bands side by side, as contour bands lie: at full opacity, with
    # no pooling, rim or grain, their opacities add up to 1 inside them,
    # where their edges stray as they do at the paper.
    bands = shapely.box(np.array([0, 10, 20]), 0, np.array([10, 20, 30]), 20)
    total, x, y = _covered(bands, (30, 20), wobble, seed, "alternate")
    # Cells far enough from the paper that only the bands' own edges reach them.
    margin = wobble + 2
    inside = np.outer(
        (y > margin) & (y < 20 - margin), (x > margin) & (x < 30 - margin)
    )
    np.testing.assert_allclose(total[inside], 255, atol=1)


@given(r_int, st.floats(0.2, 1.5), st.permutations(range(9)))
def test_checkerboard_cells_meet_without_gaps(seed, wobble, order):
    # A grid of squares in any order, each with the parity of its square
    # on a checkerboard: at full opacity, with no pooling, rim or grain, no
    # paper shows between them, the corners where four meet included, and
    # their opacities add up to 1 away from the corners. Near a corner, the
    # two squares of one parity can both stray into a square of the other.
    size = 8
    col = np.array([k % 3 for k in order])
    row = np.array([k // 3 for k in order])
    left, bottom = size * col.astype(float), size * row.astype(float)
    squares = shapely.box(left, bottom, left + size, bottom + size)
    total, x, y = _covered(
        squares, (3 * size, 3 * size), wobble, seed, "alternate", parity=row + col
    )
    margin = wobble + 2
    inside = np.outer(
        (y > margin) & (y < 3 * size - margin), (x > margin) & (x < 3 * size - margin)
    )
    assert total[inside].min() >= 254
    # An overlap lies within the strays and the two cells over which an edge
    # softens of both squares of one parity: so within sqrt(2) times as far
    # of the corner.
    reach = np.sqrt(2) * (wobble + 2 * 25.4 / 150)
    near = np.zeros_like(inside)
    for cx in (size, 2 * size):
        for cy in (size, 2 * size):
            near |= np.hypot(*np.meshgrid(x - cx, y - cy)) < reach
    np.testing.assert_allclose(total[inside & ~near], 255, atol=1)


@given(r_int, st.floats(0.2, 1.5), st.permutations(range(9)))
def test_shapes_that_share_edges_meet_without_gaps(seed, wobble, order):
    # A grid of squares, four meeting at each inner corner, in any order: at
    # full opacity, with no pooling, rim or grain, their opacities add up to
    # 1 along every border, away from the corners and the paper.
    size = 8
    left = np.array([size * (k % 3) for k in order], dtype=float)
    bottom = np.array([size * (k // 3) for k in order], dtype=float)
    squares = shapely.box(left, bottom, left + size, bottom + size)
    total, x, y = _covered(squares, (3 * size, 3 * size), wobble, seed, "shared")
    margin = wobble + 2
    inside = np.outer(
        (y > margin) & (y < 3 * size - margin), (x > margin) & (x < 3 * size - margin)
    )
    # The borders move together from about wobble, the distance the field
    # turns over, away from a corner.
    corners = np.array(
        [(size, size), (size, 2 * size), (2 * size, size), (2 * size, 2 * size)]
    )
    near = np.zeros_like(inside)
    for cx, cy in corners:
        near |= np.hypot(*np.meshgrid(x - cx, y - cy)) < 3 * wobble + 1
    np.testing.assert_allclose(total[inside & ~near], 255, atol=1)


@given(masks, r_int)
def test_two_shapes_take_opposite_edges(mask, seed):
    # With two shapes, each cell of the first's window takes the field, and
    # each cell of the second's its negative.
    assume(mask.any() and not mask.all())
    window = Frame(
        cell=1, rows=mask.shape[0], cols=mask.shape[1], xmin=0, xmax=1, ymin=0, ymax=1
    )
    first, second = shared_edges([window, window], [mask, ~mask], seed, 3, 2)
    np.testing.assert_array_equal(first, -second)


@given(r_int, st.floats(0.2, 1.5))
def test_shapes_apart_keep_their_own_edges(seed, wobble):
    # Shapes with no other shape in their window paint as each with its own
    # noise, as ggwatercolor paints them.
    squares = shapely.box(np.array([0.0, 20]), 0, np.array([8.0, 28]), 8)
    shared, *_ = _covered(squares, (28, 8), wobble, seed, "shared")
    own, *_ = _covered(squares, (28, 8), wobble, seed, "own")
    np.testing.assert_array_equal(shared, own)


@given(r_int)
def test_shapes_that_share_edges_stray_at_the_paper(seed):
    # The edges of shapes that share borders still stray where they meet
    # the paper: the outer edge is not straight.
    squares = shapely.box(np.array([0.0, 8]), 0, np.array([8.0, 16]), 8)
    total, x, _ = _covered(squares, (16, 8), 1, seed, "shared")
    middle = (x > 3) & (x < 13)
    # The cells of each column that the paint covers, between its top and
    # bottom edges.
    reach = (total[:, middle] > 127).sum(axis=0)
    assert np.ptp(reach) > 1


def _centred(rows: int, cols: int) -> np.ndarray:
    """Return each cell's squared distance from the middle of a block of
    cells, in its height and width."""
    dy = (np.arange(rows) + 0.5) / rows - 0.5
    dx = (np.arange(cols) + 0.5) / cols - 0.5
    return np.add.outer(dy * dy, dx * dx)


def _over(images: list, rows: int, cols: int) -> np.ndarray:
    """Lay straight RGBA bytes over one another in float64, as a reference.
    A clear cell has the colour of the image covering it whose middle is
    nearest; one no image covers is black."""
    out = np.zeros((rows, cols, 4))
    clear = np.zeros((rows, cols, 3))
    near = np.full((rows, cols), np.inf)
    for rgba, r, c in images:
        src = rgba / 255
        a = src[..., 3:]
        cells = np.s_[r : r + rgba.shape[0], c : c + rgba.shape[1]]
        dst = out[cells]
        dst[..., :3] = src[..., :3] * a + dst[..., :3] * (1 - a)
        dst[..., 3:] = a + dst[..., 3:] * (1 - a)
        distance = _centred(*rgba.shape[:2])
        nearer = distance <= near[cells]
        near[cells][nearer] = distance[nearer]
        clear[cells][nearer] = src[..., :3][nearer]
    colour = np.divide(out[..., :3], out[..., 3:], out=clear, where=out[..., 3:] > 0)
    return np.concatenate([colour, out[..., 3:]], axis=-1)


@st.composite
def placed_images(draw):
    rows, cols = draw(st.integers(1, 12)), draw(st.integers(1, 12))
    images = []
    for _ in range(draw(st.integers(0, 5))):
        h, w = draw(st.integers(1, rows)), draw(st.integers(1, cols))
        r, c = draw(st.integers(0, rows - h)), draw(st.integers(0, cols - w))
        rgba = draw(arrays(np.uint8, (h, w, 4)))
        images.append((rgba, r, c))
    return images, rows, cols


@given(placed_images(), st.integers(1, 5))
def test_images_laid_over_one_another_round_once(placed, threads):
    images, rows, cols = placed
    got = composite_images(images, rows, cols, threads)
    want = _over(images, rows, cols)
    # Rounded to bytes once, from double precision.
    np.testing.assert_array_equal(got[..., 3], np.floor(255 * want[..., 3] + 0.5))
    painted = got[..., 3] > 0
    assert (
        np.abs(got[..., :3][painted] - 255 * want[..., :3][painted]).max(initial=0)
        <= 0.5 + 1e-9
    )
    # Clear cells have the colour of an image covering them, or are black.
    clear = want[..., 3] == 0
    np.testing.assert_array_equal(got[..., :3][clear], 255 * want[..., :3][clear])


@given(layers(), st.booleans())
def test_composite_keeps_each_layer_in_its_cells(stack, cut):
    # Layers on one grid become one image covering them all; laid over a
    # background, it is the layers laid over it one by one, to a level.
    images = [
        (colour_raster(layer.alpha, layer.colour), layer.window) for layer in stack
    ]
    if cut:
        images = images[:1]
    (rgba, frame), *rest = composite(images)
    assert not rest
    grid = images[0][1]
    r0 = round((grid.ymax - frame.ymax) / grid.cell) + grid.row_start
    c0 = round((frame.xmin - grid.xmin) / grid.cell) + grid.col_start
    want = _over(
        [(im, w.row_start - r0, w.col_start - c0) for im, w in images],
        frame.rows,
        frame.cols,
    )
    over_white = rgba / 255
    over_white = over_white[..., :3] * over_white[..., 3:] + 1 - over_white[..., 3:]
    want_white = want[..., :3] * want[..., 3:] + 1 - want[..., 3:]
    np.testing.assert_allclose(over_white, want_white, atol=1 / 255)


def _covering(
    stack: list, shape: tuple[int, int], row: int, col: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return, for each cell of a block of ``shape`` from ``row`` and ``col``
    of the layers' frame, the lowest and highest byte of each channel among
    the colours of the layers whose windows cover it: 255 and 0 where none
    does."""
    low = np.full((*shape, 3), 255)
    high = np.zeros((*shape, 3), dtype=int)
    for layer in stack:
        w = layer.window
        cells = np.s_[
            w.row_start - row : w.row_start - row + w.rows,
            w.col_start - col : w.col_start - col + w.cols,
        ]
        rgb = colour_bytes([layer.colour])[0]
        low[cells] = np.minimum(low[cells], rgb)
        high[cells] = np.maximum(high[cells], rgb)
    return low, high


@given(layers(), st.booleans())
def test_composite_has_only_its_layers_colours(stack, one_colour):
    # Where a window covers it, even where clear, a cell's colour lies
    # between those of the layers covering it, so that a resampler which
    # does not weight colour by opacity mixes nothing darker into the edges
    # of paint. Paint in one colour is that
    # colour throughout.
    if one_colour:
        stack = [Layer(layer.alpha, stack[0].colour, layer.window) for layer in stack]
    images = [
        (colour_raster(layer.alpha, layer.colour), layer.window) for layer in stack
    ]
    (rgba, frame), *rest = composite(images)
    assert not rest
    grid = images[0][1]
    row = round((grid.ymax - frame.ymax) / grid.cell) + grid.row_start
    col = round((frame.xmin - grid.xmin) / grid.cell) + grid.col_start
    low, high = _covering(stack, frame.shape, row, col)
    covered = (low <= high).all(axis=-1)
    rgb = rgba[..., :3]
    assert np.all(low[covered] <= rgb[covered])
    assert np.all(rgb[covered] <= high[covered])
    assert not rgba[~covered].any()


@given(layers())
def test_blend_is_clear_in_the_colour_of_a_layer(stack):
    # A clear cell of a blend has the colour a layer covering it has alone.
    blend = multiply_layers(stack)
    r0, c0 = blend.rows[0], blend.cols[0]
    alone = []
    for layer in stack:
        rgb = colour_bytes([layer.colour])[0] / 255
        low = rgb.min()
        alone.append(None if low == 1 else (rgb - low) / (1 - low))
    clear = blend.rgba[..., 3] == 0
    for r, c in zip(*np.nonzero(clear), strict=True):
        colours = [
            colour
            for layer, colour in zip(stack, alone, strict=True)
            if colour is not None
            and 0 <= r + r0 - layer.window.row_start < layer.window.rows
            and 0 <= c + c0 - layer.window.col_start < layer.window.cols
        ]
        got = blend.rgba[r, c, :3]
        if colours:
            assert any(np.array_equal(got, colour) for colour in colours)
        else:
            assert not got.any()


@st.composite
def framed_images(draw):
    """RGBA bytes on a frame, and a cell size to average them onto."""
    rows, cols = draw(st.integers(1, 16)), draw(st.integers(1, 16))
    rgba = draw(arrays(np.uint8, (rows, cols, 4)))
    cell = draw(st.floats(0.05, 2))
    x0, y0 = draw(st.floats(-50, 50)), draw(st.floats(-50, 50))
    frame = Frame(
        cell=cell,
        rows=rows,
        cols=cols,
        xmin=x0,
        xmax=x0 + cols * cell,
        ymin=y0,
        ymax=y0 + rows * cell,
    )
    return rgba, frame, cell * draw(st.floats(1, 8))


@given(framed_images())
def test_downsampled_frame_covers_the_old(case):
    rgba, frame, cell = case
    out, new = downsample(rgba, frame, cell)
    assert out.shape == (new.rows, new.cols, 4)
    assert (new.xmin, new.ymax, new.cell) == (frame.xmin, frame.ymax, cell)
    # The fewest new cells that cover the old ones.
    for old_n, n in ((frame.cols, new.cols), (frame.rows, new.rows)):
        span = old_n * frame.cell
        assert n * cell >= span * (1 - 1e-9)
        assert (n - 1) * cell < span


@given(framed_images())
def test_downsampling_keeps_the_paint(case):
    # The opacity summed over the area is the same, to rounding in each new
    # cell, as each new cell is the area-weighted mean of the old.
    rgba, frame, cell = case
    out, _ = downsample(rgba, frame, cell)
    ratio = cell / frame.cell
    before = rgba[..., 3].astype(float).sum()
    after = out[..., 3].astype(float).sum() * ratio**2
    assert abs(after - before) <= out[..., 3].size * 0.5 * ratio**2 + 1e-3 * before


@given(framed_images(), st.floats(0, 1), st.floats(0, 1))
def test_downsampling_from_a_corner_pads_the_old_cells(case, down, right):
    # New cells that start before the frame, by up to one new cell, see
    # the old cells moved to the nearest whole cell, after clear ones.
    rgba, frame, cell = case
    corner = (frame.xmin - right * cell, frame.ymax + down * cell)
    out, new = downsample(rgba, frame, cell, corner)
    assert (new.xmin, new.ymax) == corner
    pad_rows = round((corner[1] - frame.ymax) / frame.cell)
    pad_cols = round((frame.xmin - corner[0]) / frame.cell)
    padded = np.zeros((frame.rows + pad_rows, frame.cols + pad_cols, 4), dtype=np.uint8)
    padded[pad_rows:, pad_cols:] = rgba
    grown = Frame(
        cell=frame.cell,
        rows=padded.shape[0],
        cols=padded.shape[1],
        xmin=frame.xmin - pad_cols * frame.cell,
        xmax=frame.xmax,
        ymin=frame.ymin,
        ymax=frame.ymax + pad_rows * frame.cell,
    )
    want, _ = downsample(padded, grown, cell)
    assert out.shape[0] in (want.shape[0], want.shape[0] + 1)
    assert out.shape[1] in (want.shape[1], want.shape[1] + 1)
    rows, cols = want.shape[:2]
    np.testing.assert_array_equal(out[:rows, :cols, 3], want[..., 3])
    assert not out[rows:, :, 3].any() and not out[:, cols:, 3].any()
    painted = want[..., 3] > 0
    np.testing.assert_array_equal(out[:rows, :cols][painted], want[painted])


@given(framed_images(), st.integers(1, 4))
def test_downsampling_by_whole_cells_takes_block_means(case, k):
    rgba, frame, _ = case
    rows, cols = frame.rows - frame.rows % k, frame.cols - frame.cols % k
    assume(rows and cols)
    rgba = rgba[:rows, :cols]
    frame = sub_frame(frame, (0, rows), (0, cols))
    out, _ = downsample(rgba, frame, frame.cell * k)

    def blocks(grid):
        return grid.reshape(rows // k, k, cols // k, k).sum(axis=(1, 3))

    alpha = rgba[..., 3].astype(float)
    weight = blocks(alpha)
    assert np.abs(out[..., 3] - weight / k**2).max() <= 0.5 + 1e-3
    # A block whose mean opacity rounds to 0 is clear, and takes the colour
    # under its centre, not the mean.
    painted = out[..., 3] > 0
    for c in range(3):
        colour = blocks(rgba[..., c] * alpha)[painted] / weight[painted]
        assert np.abs(out[..., c][painted] - colour).max(initial=0) <= 0.5 + 1e-3


def test_a_block_too_faint_to_round_to_paint_is_clear():
    # One cell of opacity 1 in a block of four has a mean of 0.25.
    rgba = np.zeros((2, 2, 4), dtype=np.uint8)
    rgba[0, 1] = (1, 0, 0, 1)
    frame = Frame(cell=1.0, rows=2, cols=2, xmin=0.0, xmax=2.0, ymin=0.0, ymax=2.0)
    out, _ = downsample(rgba, frame, 2.0)
    np.testing.assert_array_equal(out, rgba[1:, 1:])


@given(framed_images(), st.booleans())
def test_downsampled_clear_cells_take_the_colour_under_their_centre(case, one_colour):
    # Paint of one colour stays that colour; a clear cell has the colour of
    # the old cell under its centre, so no other colour mixes into the
    # edges of paint where Matplotlib resamples colour without opacity.
    rgba, frame, cell = case
    if one_colour:
        rgba = rgba.copy()
        rgba[..., :3] = rgba[0, 0, :3]
    out, _ = downsample(rgba, frame, cell)
    ratio = cell / frame.cell
    painted = out[..., 3] > 0
    if one_colour:
        assert (out[..., :3][painted] == rgba[0, 0, :3]).all()
    for r, c in zip(*np.nonzero(out[..., 3] == 0), strict=True):
        under = (
            min(int((r + 0.5) * ratio), frame.rows - 1),
            min(int((c + 0.5) * ratio), frame.cols - 1),
        )
        np.testing.assert_array_equal(out[r, c, :3], rgba[under][:3])


@pytest.mark.parametrize("bad", [-0.1, 1.1, math.nan, math.inf])
def test_paint_alpha_refuses_bad_alpha(bad):
    with pytest.raises(ValueError, match="alpha"):
        paint_alpha(np.ones((2, 2), bool), alpha=bad, seed=1)
