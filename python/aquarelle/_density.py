"""The density of points on the page, painted, as heat maps of points show it.

The density follows MapLibre's heatmap layer: each point adds its weight
times a Gaussian of peak ``GAUSS_COEF``, which falls to ``exp(-4.5)`` at
``radius``. The radius is a length on the page, as MapLibre's is in screen
pixels, so the same points are denser in a smaller figure.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage

from aquarelle._noise import fields, grain_spec, reach_spec
from aquarelle._paint import check_number, clamp, session
from aquarelle._raster import Frame

#: The peak of a point of weight 1: MapLibre's, 1 / sqrt(2 pi).
GAUSS_COEF = 0.3989422804014327

#: The share of the density's greatest value above which cells count as
#: painted, for :func:`auto_vmax`.
_PAINTED = 0.01

#: The percentile of the painted cells' density that :func:`auto_vmax` takes.
_PERCENTILE = 99


def _kernel(radius: float) -> np.ndarray:
    """Return MapLibre's Gaussian along one axis, in cells: 1 at 0, and
    ``exp(-4.5)`` at ``radius``, where it is cut off."""
    # A cell's centre at the radius is in, whatever the rounding of the
    # radius in cells.
    reach = int(np.floor(radius + 1e-9))
    x = np.arange(-reach, reach + 1) / radius
    return np.exp(-4.5 * x * x)


def point_density(
    frame: Frame, xy: np.ndarray, weights: np.ndarray, radius: float
) -> np.ndarray:
    """Return the density of weighted points on the cells of ``frame``.

    Each point is counted in the cell it lies in, and adds its weight times
    ``GAUSS_COEF * exp(-4.5 * (d / radius) ** 2)`` at a distance ``d`` from
    that cell, out to ``radius`` along each axis.

    :param xy: the points, in mm, as ``(n, 2)``; those outside the frame,
        or with a coordinate that is not finite, add nothing
    :param weights: a weight for each point, 0 or more
    :param radius: radius of a point's influence, in mm
    """
    check_number("radius", radius, open_low=True)
    cell = frame.cell
    col = np.floor((xy[:, 0] - frame.xmin) / cell)
    row = np.floor((frame.ymax - xy[:, 1]) / cell)
    inside = (row >= 0) & (row < frame.rows) & (col >= 0) & (col < frame.cols)
    flat = row[inside].astype(np.int64) * frame.cols + col[inside].astype(np.int64)
    counts = np.bincount(
        flat, weights=weights[inside], minlength=frame.rows * frame.cols
    )
    counts = counts.reshape(frame.shape) * GAUSS_COEF
    kernel = _kernel(radius / cell)
    counts = ndimage.correlate1d(counts, kernel, axis=0, mode="constant")
    return ndimage.correlate1d(counts, kernel, axis=1, mode="constant")


def displaced(field: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Return ``field`` read at each cell moved by ``(dx, dy)`` cells, ``dy``
    down the rows, interpolated linearly; 0 past its edges."""
    rows, cols = np.indices(field.shape, dtype=np.float64)
    return ndimage.map_coordinates(
        field, [rows + dy, cols + dx], order=1, mode="constant", cval=0.0
    )


def auto_vmax(density: np.ndarray) -> float:
    """Return the density at the top of the colormap when none is given: the
    99th percentile of the painted cells, those above a hundredth of the
    greatest density; 1 if no cell has any."""
    peak = float(density.max(initial=0.0))
    if not peak > 0:
        return 1.0
    return float(np.percentile(density[density > _PAINTED * peak], _PERCENTILE))


def density_paint(
    density: np.ndarray,
    colours: Callable[[np.ndarray], np.ndarray],
    *,
    vmax: float,
    opacity: float,
    fade: float,
    pooling: float,
    pooling_size: float,
    wobble: float,
    wobble_size: float,
    granulation: float,
    grain_size: float,
    seed: int | None,
) -> np.ndarray:
    """Return the RGBA paint, in [0, 1], of a density on a grid of cells.

    Low-frequency noise moves the density before it is coloured, so that
    its contours stray as the edge of paint does, and empty cells stay
    empty. The density, as a share of ``vmax`` and at most 1, takes its
    colour from ``colours``; that colour's opacity, times ``opacity``,
    sets the paint's. Pigment pools, and grain settles, as in a fill.

    :param colours: maps shares of ``vmax``, from 0 to 1, to RGBA colours,
        as a colormap does
    :param vmax: the density at the top of the colours
    :param opacity: the paint's opacity where the colour is opaque
    :param fade: the share of ``vmax`` over which the paint fades in from
        clear, whatever the colours; 0 for none
    :param pooling: variation in opacity; 0 is flat
    :param pooling_size: feature size of that variation, in cells
    :param wobble: how far the contours stray, in cells
    :param wobble_size: feature size of the strays, in cells
    :param granulation: strength of the pigment grain; 0 is none
    :param grain_size: feature size of the grain, in cells
    :param seed: fixes the noise; ``None`` for a random one
    """
    check_number("vmax", vmax, open_low=True)
    check_number("opacity", opacity, high=1)
    check_number("fade", fade, high=1)
    check_number("pooling", pooling)
    check_number("pooling_size", pooling_size, open_low=True)
    check_number("wobble", wobble)
    check_number("wobble_size", wobble_size, open_low=True)
    check_number("granulation", granulation)
    check_number("grain_size", grain_size, open_low=True)
    r = session(seed)
    dx, dy, pool, grain = fields(
        [
            reach_spec(r, density.shape, wobble_size),
            reach_spec(r, density.shape, wobble_size),
            reach_spec(r, density.shape, pooling_size),
            grain_spec(r, density.shape, grain_size),
        ]
    )
    level = clamp(displaced(density, wobble * dx, wobble * dy) / vmax)
    rgba = np.asarray(colours(level), dtype=np.float64)
    alpha = opacity * rgba[..., 3] * (1 + pooling * pool)
    if fade > 0:
        alpha = alpha * clamp(level / fade)
    rgba[..., 3] = clamp(alpha * (1 + granulation * grain))
    return rgba
