"""Properties of brush strokes (Hypothesis)."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from aquarelle._brush import brush_alpha, densify_path, stroke_field
from aquarelle._r import INTEGER_MAX

paths = arrays(
    np.float64,
    st.tuples(st.integers(2, 8), st.just(2)),
    elements=st.floats(-40, 40),
)
seeds = st.integers(-INTEGER_MAX, INTEGER_MAX)


@settings(max_examples=200)
@given(
    paths,
    seeds,
    st.floats(0.5, 8),
    st.floats(0, 1),
    st.floats(0, 1),
)
def test_stroke_is_an_opacity_covering_its_path(path, seed, width, pigment, dry):
    kwargs = {
        "pigment_variation": pigment,
        "dry_brush": dry,
        "variation_size": 20,
        "taper": 5,
        "wobble_size": 4,
        "seed": seed,
    }
    stroke = brush_alpha(path, width, **kwargs)
    line = densify_path(path, 0.5)
    if line is None:
        assert stroke is None
        return
    a = stroke.alpha
    assert np.all((a >= 0) & (a <= 1))
    # The grid covers every point of the line.
    rows, cols = a.shape
    assert np.all(line.x > stroke.xmin) and np.all(line.x < stroke.xmin + cols)
    assert np.all(line.y > stroke.ymin) and np.all(line.y < stroke.ymin + rows)
    np.testing.assert_array_equal(a, brush_alpha(path, width, **kwargs).alpha)


@given(paths)
def test_densified_points_are_evenly_spaced_unit_tangents(path):
    line = densify_path(path, 0.5)
    if line is None:
        return
    assert line.s[0] == 0
    assert np.all(np.diff(line.s) > 0)
    # Unit tangents, except where a step's square underflows to a subnormal or
    # 0: then R's sqrt() loses precision or divides by 1, as here.
    dx = np.append(np.diff(line.x), line.x[-1] - line.x[-2])
    dy = np.append(np.diff(line.y), line.y[-1] - line.y[-2])
    normal = dx * dx + dy * dy >= np.finfo(np.float64).tiny
    size = np.hypot(line.tx, line.ty)
    np.testing.assert_allclose(size[normal], 1, rtol=1e-12)
    # The line runs from the first point to the last.
    finite = path[~np.isnan(path).any(axis=1)]
    np.testing.assert_allclose([line.x[0], line.y[0]], finite[0], atol=1e-9)


@settings(max_examples=300)
@given(paths, st.floats(0.5, 6))
def test_stroke_field_finds_the_nearest_point_within_reach(path, reach):
    line = densify_path(path, 0.5)
    if line is None:
        return
    field = stroke_field(line, reach)
    rows, cols = field.d.shape
    ymax = field.ymin + rows
    cx = field.xmin + np.arange(cols)[None, :] + 0.5
    cy = ymax - np.arange(rows)[:, None] - 0.5
    distances = np.hypot(cx[..., None] - line.x, cy[..., None] - line.y)
    nearest = distances.min(axis=-1)
    reached = nearest <= reach
    np.testing.assert_array_equal(~np.isnan(field.d), reached)
    np.testing.assert_allclose(field.d[reached], nearest[reached], rtol=1e-12)
    # s and u come from a nearest point.
    k = np.flatnonzero(reached.ravel())
    is_nearest = np.isclose(
        distances.reshape(-1, len(line.s))[k],
        nearest.ravel()[k, None],
        rtol=1e-12,
        atol=0,
    )
    s_ok = (line.s == field.s.ravel()[k, None]) & is_nearest
    assert s_ok.any(axis=1).all()
