"""Hachure lines down the slopes of a surface (ggwatercolor's ``hachure.R``).

Positions are in cells of a height grid, from its bottom left corner, with
``x`` to the right and ``y`` up. The first row of a grid is the top.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import correlate1d

from aquarelle._core import hachure_trace
from aquarelle._paint import check_number, session
from aquarelle._rstats import seq_by


#: The most steps a line may take: R's largest integer.
_INT_MAX = 2**31 - 1


@dataclass(frozen=True)
class SlopeField:
    """Slope in degrees, and the unit vector ``(dx, dy)`` pointing downhill.

    All are NaN where the slope is unknown; the direction is NaN on level
    ground too.
    """

    slope: np.ndarray
    dx: np.ndarray
    dy: np.ndarray


@dataclass(frozen=True)
class Segments:
    """Line segments from ``(x, y)`` to ``(xend, yend)``, with the slope in
    degrees where each starts; ``line`` numbers the seed of each line from 1."""

    x: np.ndarray
    y: np.ndarray
    xend: np.ndarray
    yend: np.ndarray
    slope: np.ndarray
    line: np.ndarray

    def __len__(self) -> int:
        return len(self.x)


def check_heights(z) -> np.ndarray:
    """Return ``z`` as a 2-D float grid, or refuse it; NaN marks unknown heights."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.size == 0:
        msg = "heights must be a non-empty 2-D array"
        raise ValueError(msg)
    if np.isinf(z).any():
        msg = "heights must be finite or NaN"
        raise ValueError(msg)
    return z


def slope_field(z: np.ndarray, cell_size: float) -> SlopeField:
    """Return the slope field of heights ``z``, cells ``cell_size`` wide.

    Gradients are central differences, one-sided at the edges. A cell of
    unknown height has no slope, though its neighbours may give one.
    """
    z = check_heights(z)
    check_number("cell_size", cell_size, open_low=True)
    rows, cols = z.shape
    east = z[:, np.r_[1:cols, cols - 1]]
    west = z[:, np.r_[0, 0 : cols - 1]]
    north = z[np.r_[0, 0 : rows - 1], :]
    south = z[np.r_[1:rows, rows - 1], :]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        gx = (east - west) / (2 * cell_size)
        gy = (north - south) / (2 * cell_size)
        steep = np.sqrt(gx * gx + gy * gy)
        dx = -gx / steep
        dy = -gy / steep
    slope = np.degrees(np.arctan(steep))
    # ggwatercolor sets only level cells missing; an unknown cell between
    # known ones then gets a slope, and a line can cross a gap in a mask.
    none = (steep == 0) | np.isnan(z)
    for a in (slope, dx, dy):
        a[none] = np.nan
    return SlopeField(slope, dx, dy)


def hachure_seeds(
    z: np.ndarray, field: SlopeField, separation: float, rng
) -> tuple[np.ndarray, np.ndarray]:
    """Return a seed at a random place in each block of ``separation`` cells.

    Seeds on unknown or level ground are dropped; the highest come first.
    """
    rows, cols = z.shape
    if cols < separation or rows < separation:
        # R stops with "wrong sign in 'by'"; there is no room for a seed.
        return np.empty(0), np.empty(0)
    xs = seq_by(0, cols - separation, separation)
    ys = seq_by(0, rows - separation, separation)
    x = np.tile(xs, len(ys))
    y = np.repeat(ys, len(xs))
    x = x + rng.runif(len(x)) * separation
    y = y + rng.runif(len(y)) * separation
    row = rows - 1 - np.floor(y).astype(np.intp)
    col = np.floor(x).astype(np.intp)
    keep = ~np.isnan(field.slope[row, col])
    order = np.argsort(-z[row, col][keep], kind="stable")
    return x[keep][order], y[keep][order]


def hachure_lines(
    z: np.ndarray,
    cell_size: float,
    *,
    separation: float = 2,
    min_slope: float = 3,
    min_length: float = 3,
    step: float = 0.5,
    max_steps: int = 2000,
    seed: int | None = None,
) -> Segments:
    """Trace hachure lines down the slopes of heights ``z``.

    Lines start on the highest ground and run downhill. A line stops on
    ground flatter than ``min_slope`` degrees, at the edge of the grid, or
    within ``separation`` cells of a line already placed; lines shorter
    than ``min_length`` cells are dropped.
    """
    z = check_heights(z)
    check_number("separation", separation, open_low=True)
    check_number("min_slope", min_slope, high=90)
    check_number("min_length", min_length)
    check_number("step", step, open_low=True)
    if not (0 <= max_steps <= _INT_MAX and int(max_steps) == max_steps):
        msg = f"max_steps must be an integer from 0 to {_INT_MAX}"
        raise ValueError(msg)
    field = slope_field(z, cell_size)
    slope = field.slope.copy()
    slope[slope < min_slope] = np.nan
    field = SlopeField(slope, field.dx, field.dy)
    x, y = hachure_seeds(z, field, separation, session(seed))
    # No line takes more than max_steps steps.
    min_steps = int(min(max(1.0, np.ceil(min_length / step)), max_steps + 1))
    parts = hachure_trace(
        np.ascontiguousarray(field.slope),
        np.ascontiguousarray(field.dx),
        np.ascontiguousarray(field.dy),
        np.ascontiguousarray(x),
        np.ascontiguousarray(y),
        float(separation),
        float(step),
        int(max_steps),
        min_steps,
    )
    return Segments(*parts)


def auto_exaggeration(
    z: np.ndarray, cell_size: float, steep_slope: float, prob: float = 0.995
) -> float:
    """Return the vertical exaggeration that brings the ``prob`` quantile of
    the slopes to ``steep_slope`` degrees; 1 if the surface has no slopes."""
    slope = slope_field(z, cell_size).slope
    slope = slope[~np.isnan(slope)]
    if len(slope) == 0:
        return 1.0
    steep = float(np.quantile(np.tan(np.radians(slope)), prob))
    if steep <= 0:
        return 1.0
    return float(np.tan(np.radians(steep_slope)) / steep)


def light_weight(lines: Segments, bearing: float, strength: float) -> np.ndarray:
    """Return a weight multiplier per segment, below 1 where the slope faces
    a light from compass ``bearing`` (degrees) and above 1 where it faces away."""
    run_x = lines.xend - lines.x
    run_y = lines.yend - lines.y
    angle = np.radians(bearing)
    with np.errstate(invalid="ignore", divide="ignore"):
        facing = (run_x * np.sin(angle) + run_y * np.cos(angle)) / np.sqrt(
            run_x * run_x + run_y * run_y
        )
    facing[~np.isfinite(facing)] = 0
    return 1 - strength * facing


def smooth_heights(z: np.ndarray, sigma: float) -> np.ndarray:
    """Blur heights with a Gaussian of ``sigma`` cells, ignoring unknown
    heights, which stay unknown."""
    z = np.asarray(z, dtype=np.float64)
    known = ~np.isnan(z)
    if sigma <= 0 or not known.any():
        return z
    # The weights exp(-(u_i + u_j) / 2) are a product of a weight for the row
    # and one for the column, so the blur runs along each axis in turn.
    filled = np.where(known, z, 0.0)
    count = known.astype(np.float64)
    for axis in (0, 1):
        weights = _gaussian(sigma, z.shape[axis])
        filled = correlate1d(filled, weights, axis=axis, mode="constant")
        count = correlate1d(count, weights, axis=axis, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = filled / count
    out[~known] = np.nan
    return out


def _gaussian(sigma: float, n: int) -> np.ndarray:
    """Return Gaussian weights of ``sigma`` cells out to three sigma, or to
    the furthest of ``n`` cells, beyond which none can reach."""
    radius = max(0, min(int(np.ceil(3 * sigma)), n - 1))
    offsets = np.arange(-radius, radius + 1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # In R, 2 * sigma^2 underflows to 0 for a tiny sigma, and the blur is NaN.
        u = (offsets / sigma) ** 2
    u[radius] = 0
    return np.exp(-u / 2)
