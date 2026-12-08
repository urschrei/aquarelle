"""Brush strokes along lines (ggwatercolor's ``brush.R``).

All lengths are in cells; positions have ``x`` to the right and ``y`` up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import KDTree

from aquarelle._noise import grain_field, reach_field
from aquarelle._paint import check_number, clamp, session
from aquarelle._r import RSession, gen_simplex
from aquarelle._rstats import approx, seq_by, spline


@dataclass(frozen=True)
class Line:
    """Points evenly spaced along a line, with the unit tangent at each."""

    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    tx: np.ndarray
    ty: np.ndarray


@dataclass(frozen=True)
class Stroke:
    """A stroke's opacity, row 0 at the top, and its grid's bottom left corner."""

    alpha: np.ndarray
    xmin: float
    ymin: float


def _step_lengths(path: np.ndarray) -> np.ndarray:
    d = np.diff(path, axis=0)
    return np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1])


def densify_path(path: np.ndarray, spacing: float) -> Line | None:
    """Resample a path to points ``spacing`` apart, as R's ``densify_path()``.

    Rows with NaN are dropped, and so are points that repeat the one before.
    Returns ``None`` if fewer than two distinct points remain.
    """
    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] != 2:
        msg = "path must be an array of shape (n, 2)"
        raise ValueError(msg)
    path = path[~np.isnan(path).any(axis=1)]
    if np.isinf(path).any():
        msg = "path must have finite coordinates"
        raise ValueError(msg)
    if len(path) < 2:
        return None
    steps = _step_lengths(path)
    path = path[np.concatenate([[True], steps > 0])]
    if len(path) < 2:
        return None

    along = np.concatenate([[0.0], np.cumsum(_step_lengths(path))])
    s = seq_by(0.0, along.max(), spacing)
    if len(s) < 2:
        s = np.array([0.0, along.max()])
    x = approx(along, path[:, 0], s)
    y = approx(along, path[:, 1], s)

    tx = np.append(np.diff(x), x[-1] - x[-2])
    ty = np.append(np.diff(y), y[-1] - y[-2])
    size = np.sqrt(tx * tx + ty * ty)
    size[size == 0] = 1.0
    return Line(s=s, x=x, y=y, tx=tx / size, ty=ty / size)


def wander(r: RSession, s: np.ndarray, size: float) -> np.ndarray:
    """Smooth random values in [-1, 1] along a line, changing over ``size``."""
    knots = seq_by(s.min() - size, s.max() + 2 * size, size)
    values = spline(knots, r.runif(len(knots), -1, 1), s)
    return clamp(values, -1.0, 1.0)


def end_taper(s: np.ndarray, taper: float) -> np.ndarray:
    """Proportions of the full width, from 0.35 at the ends to 1, over ``taper``."""
    if taper <= 0:
        return np.ones(len(s))
    from_end = np.minimum(s, s.max() - s)
    return 0.35 + 0.65 * np.minimum(from_end / taper, 1.0) ** 0.6


@dataclass(frozen=True)
class _Field:
    """Cells near a line: distance to the nearest point, its ``s``, the offset across."""

    d: np.ndarray
    s: np.ndarray
    u: np.ndarray
    xmin: float
    ymin: float


def stroke_field(line: Line, reach: float) -> _Field:
    """Find, for each cell within ``reach`` of the line, the line's nearest point.

    The grid covers the line with a margin of ``ceil(reach) + 1`` cells, on
    whole-cell boundaries; ``d``, ``s`` and ``u`` are NaN where no point is
    within reach. ``u`` is positive to the left of travel.
    """
    pad = np.ceil(reach) + 1
    xmin = np.floor(line.x.min()) - pad
    ymin = np.floor(line.y.min()) - pad
    cols = int(np.ceil(line.x.max()) - xmin + pad)
    rows = int(np.ceil(line.y.max()) - ymin + pad)
    ymax = ymin + rows
    # Only cells near the cells the line passes through can be within reach;
    # points are at most half a cell apart, so those cells are connected.
    far = np.ones((rows, cols), dtype=bool)
    far[(ymax - line.y).astype(np.intp), (line.x - xmin).astype(np.intp)] = False
    r, c = np.nonzero(distance_transform_edt(far) <= reach + 1)
    cx, cy = xmin + c + 0.5, ymax - r - 0.5
    # SciPy's bound is strict; a cell exactly at reach is reached, as in R.
    distance, k = KDTree(np.column_stack([line.x, line.y])).query(
        np.column_stack([cx, cy]), distance_upper_bound=np.nextafter(reach, np.inf)
    )
    near = np.isfinite(distance)
    r, c, k, cx, cy = r[near], c[near], k[near], cx[near], cy[near]
    d, s, u = (np.full((rows, cols), np.nan) for _ in range(3))
    d[r, c] = distance[near]
    s[r, c] = line.s[k]
    u[r, c] = line.tx[k] * (cy - line.y[k]) - line.ty[k] * (cx - line.x[k])
    return _Field(d=d, s=s, u=u, xmin=float(xmin), ymin=float(ymin))


def brush_alpha(
    path: np.ndarray,
    width: float,
    *,
    alpha: float = 0.7,
    width_variation: float = 0.35,
    variation_size: float = 200,
    taper: float = 50,
    pigment_variation: float = 0,
    dry_brush: float = 0,
    streak_length: float = 140,
    streak_width: float = 2,
    rim: float = 0.3,
    rim_width: float = 3.5,
    wobble: float = 1.8,
    wobble_size: float = 14,
    granulation: float = 0.35,
    grain_size: float = 3,
    seed: int | None = None,
) -> Stroke | None:
    """Paint a path as one stroke of a brush.

    The stroke's width varies along the path and narrows towards the ends;
    its pigment can thin out along it, and thin passages break into the
    streaks of a dry brush.

    :param path: positions along the line, of shape ``(n, 2)``
    :param width: typical width of the stroke
    :param alpha: typical opacity
    :param width_variation: how much the width changes, as a proportion of
        ``width``; 0 for a constant width
    :param variation_size: distance along the stroke over which the width
        and the pigment change
    :param taper: distance from each end over which the stroke narrows
    :param pigment_variation: how much the opacity changes along the
        stroke, as a proportion of ``alpha``
    :param dry_brush: strength of the streaks where pigment is thin, in
        [0, 1]; only with ``pigment_variation`` above 0
    :param streak_length: length of the streaks, along the stroke
    :param streak_width: width of the streaks, across the stroke
    :param rim: extra opacity at the edge
    :param rim_width: distance over which the rim fades
    :param wobble: how far the edge strays from a smooth outline
    :param wobble_size: feature size of the strays
    :param granulation: strength of the grain; 0 is none
    :param grain_size: feature size of the grain
    :param seed: an ``int`` that fixes the noise, between -(2**31 - 1) and
        2**31 - 1: the same seed paints the same layer, as it does in
        ggwatercolor; or ``None`` for a random one
    :returns: the stroke, or ``None`` if the path has no length
    """
    check_number("width", width, open_low=True)
    check_number("alpha", alpha, high=1)
    check_number("width_variation", width_variation, high=1)
    check_number("variation_size", variation_size, open_low=True)
    check_number("taper", taper)
    check_number("pigment_variation", pigment_variation, high=1)
    check_number("dry_brush", dry_brush, high=1)
    check_number("streak_length", streak_length, open_low=True)
    check_number("streak_width", streak_width, open_low=True)
    check_number("rim", rim)
    check_number("rim_width", rim_width, open_low=True)
    check_number("wobble", wobble)
    check_number("wobble_size", wobble_size, open_low=True)
    check_number("granulation", granulation)
    check_number("grain_size", grain_size, open_low=True)

    line = densify_path(path, spacing=0.5)
    if line is None:
        return None

    # The draws, in R's order.
    r = session(seed)
    width_at = (
        width
        * (1 + width_variation * wander(r, line.s, variation_size))
        * end_taper(line.s, taper)
    )
    load_at = 1 + pigment_variation * wander(r, line.s, 1.6 * variation_size)
    field = stroke_field(line, width_at.max() / 2 + wobble + 2)
    d, s, u = field.d, field.s, field.u
    near = ~np.isnan(d)
    edge = reach_field(r, d.shape, wobble_size)[near]
    grain = grain_field(r, d.shape, grain_size)[near]
    streak_seed = r.sample_seed()

    s_near = s[near]
    half_width = approx(line.s, width_at, s_near) / 2
    load = approx(line.s, load_at, s_near)
    gaps = np.zeros(len(s_near))
    if dry_brush > 0 and pigment_variation > 0:
        # Bristle streaks run along the stroke: long in s, narrow across it.
        streaks = gen_simplex(
            s_near / streak_length, u[near] / streak_width, seed=streak_seed
        )
        dryness = clamp((1 - load) / pigment_variation)
        gaps = dry_brush * dryness * clamp(0.5 + 1.6 * streaks)

    # The signed distance is negative inside the stroke.
    signed = d[near] - half_width + wobble * edge
    coverage = clamp(0.5 - signed / 2)
    rim_alpha = rim * np.exp(-np.maximum(-signed, 0) / rim_width)
    opacity = np.zeros(d.shape)
    opacity[near] = clamp(
        coverage * (alpha * load + rim_alpha) * (1 + granulation * grain) * (1 - gaps)
    )
    return Stroke(alpha=opacity, xmin=field.xmin, ymin=field.ymin)
