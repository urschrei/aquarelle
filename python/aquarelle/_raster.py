"""Grids of cells on the page (ggwatercolor's ``wash-grob.R`` and ``paint-grob.R``).

Paint is computed on a grid of square cells whose size is set by ``dpi``.
Lengths are millimetres on the page; the origin is the bottom left of the
panel. Row 0 is the top row.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import shapely
from scipy import sparse

from aquarelle import _threads
from aquarelle._core import distance_grids

MM_PER_INCH = 25.4

#: The default largest number of cells in one grid, as ggwatercolor's
#: ``ggwatercolor.max_cells`` option.
MAX_CELLS = 2.5e7


class ResolutionWarning(UserWarning):
    """Paint was drawn at a lower resolution than requested."""


@dataclass(frozen=True)
class Frame:
    """A grid of cells covering ``[xmin, xmax] x [ymin, ymax]`` millimetres.

    ``row_start`` and ``col_start`` locate a window in the frame it was cut
    from; they are 0 for a whole frame.
    """

    cell: float
    rows: int
    cols: int
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    row_start: int = 0
    col_start: int = 0

    @property
    def shape(self) -> tuple[int, int]:
        """The grid's shape, as ``(rows, cols)``."""
        return (self.rows, self.cols)


def capped_dpi(
    size_mm: tuple[float, float], dpi: float, max_cells: float = MAX_CELLS
) -> float:
    """Return ``dpi``, lowered if a grid of ``size_mm`` would exceed ``max_cells``."""
    cells = (size_mm[0] / MM_PER_INCH * dpi) * (size_mm[1] / MM_PER_INCH * dpi)
    if cells <= max_cells:
        return dpi
    capped = dpi * np.sqrt(max_cells / cells)
    warnings.warn(
        f"Drawing at {round(capped)} dpi instead of {round(dpi)} dpi to keep the "
        "image to a manageable size. Lower dpi, or raise max_cells.",
        ResolutionWarning,
        stacklevel=3,
    )
    return float(capped)


def wash_frame(
    panel_mm: tuple[float, float], pad: float, dpi: float, max_cells: float = MAX_CELLS
) -> Frame:
    """Return the frame that covers a panel and a margin of ``pad`` mm around it."""
    padded = (panel_mm[0] + 2 * pad, panel_mm[1] + 2 * pad)
    cell = MM_PER_INCH / capped_dpi(padded, dpi, max_cells)
    cols = max(1, int(np.ceil(padded[0] / cell)))
    rows = max(1, int(np.ceil(padded[1] / cell)))
    return Frame(
        cell=cell,
        rows=rows,
        cols=cols,
        xmin=-pad,
        xmax=-pad + cols * cell,
        ymin=-pad,
        ymax=-pad + rows * cell,
    )


def sub_frame(frame: Frame, rows: tuple[int, int], cols: tuple[int, int]) -> Frame:
    """Return the part of ``frame`` covering rows and columns ``[start, stop)``."""
    cell = frame.cell
    return Frame(
        cell=cell,
        rows=rows[1] - rows[0],
        cols=cols[1] - cols[0],
        xmin=frame.xmin + cols[0] * cell,
        xmax=frame.xmin + cols[1] * cell,
        ymin=frame.ymax - rows[1] * cell,
        ymax=frame.ymax - rows[0] * cell,
        row_start=frame.row_start + rows[0],
        col_start=frame.col_start + cols[0],
    )


def _area_weights(n: int, ratio: float, offset: int) -> sparse.csr_array:
    """Return the weights that average ``n`` cells onto cells ``ratio``
    times as wide, the first of which starts ``offset`` old cells before
    the old: row ``i`` holds the part of new cell ``i`` that each old cell
    covers. Outside the old cells there is nothing, so a new cell that
    reaches past them has weights summing to less than 1."""
    new = math.ceil((n + offset) / ratio - 1e-9)
    taps = math.ceil(ratio) + 1
    i = np.arange(new)[:, None]
    start = i * ratio - offset
    j = np.floor(start).astype(np.int64) + np.arange(taps)
    covered = np.minimum(j + 1, start + ratio) - np.maximum(j, start)
    keep = (j >= 0) & (j < n) & (covered > 0)
    i, j = np.broadcast_to(i, j.shape)[keep], j[keep]
    weights = (covered[keep] / ratio).astype(np.float32)
    return sparse.csr_array((weights, (i, j)), shape=(new, n))


def downsample(
    rgba: np.ndarray,
    frame: Frame,
    cell: float,
    corner: tuple[float, float] | None = None,
) -> tuple[np.ndarray, Frame]:
    """Return RGBA bytes on ``frame`` averaged onto cells ``cell`` mm wide,
    larger than the frame's, and their frame.

    The new cells start at ``corner``, their top left ``(xmin, ymax)``, at
    or before the frame's own, which is the default. The old cells move by
    less than half a cell, so that the new start on an old cell's edge:
    old cells split between new ones would blur the grain. Each new cell is
    the mean of the cells it covers, weighted by the area of each that it
    covers; outside the old frame, the new cells are clear. Colour is
    weighted by opacity. A clear cell takes the colour of the old cell
    under its centre, so that a resampler which does not weight colour by
    opacity mixes no other colour into the edges of paint.
    """
    xmin, ymax = (frame.xmin, frame.ymax) if corner is None else corner
    ratio = cell / frame.cell
    offsets = (
        round((ymax - frame.ymax) / frame.cell),
        round((frame.xmin - xmin) / frame.cell),
    )
    rows, cols = (
        _area_weights(n, ratio, offset)
        for n, offset in zip(frame.shape, offsets, strict=True)
    )

    def mean(grid: np.ndarray) -> np.ndarray:
        return np.asarray(cols @ np.asarray(rows @ grid).T).T

    # Single precision, a channel at a time, as grids reach MAX_CELLS.
    alpha = rgba[..., 3].astype(np.float32)
    opacity = mean(alpha)
    centres = [
        np.clip(
            np.floor((np.arange(w.shape[0]) + 0.5) * ratio).astype(np.int64) - offset,
            0,
            n - 1,
        )
        for w, n, offset in zip((rows, cols), frame.shape, offsets, strict=True)
    ]
    # One axis at a time: indexing both at once with np.ix_ is several
    # times slower on large images.
    out = np.take(np.take(rgba, centres[0], axis=0), centres[1], axis=1)
    out[..., 3] = np.floor(np.clip(opacity, 0, 255) + 0.5)
    painted = out[..., 3] > 0
    for k in range(3):
        weighted = mean(rgba[..., k] * alpha)[painted] / opacity[painted]
        out[..., k][painted] = np.floor(np.clip(weighted, 0, 255) + 0.5)
    n_rows, n_cols = opacity.shape
    return out, Frame(
        cell=cell,
        rows=n_rows,
        cols=n_cols,
        xmin=xmin,
        xmax=xmin + n_cols * cell,
        ymin=ymax - n_rows * cell,
        ymax=ymax,
    )


def window_frame(
    frame: Frame, bounds: tuple[float, float, float, float], pad: float
) -> Frame | None:
    """Cut the cells around ``bounds`` (xmin, ymin, xmax, ymax), padded, out of ``frame``.

    Returns ``None`` when the padded bounds lie outside the frame.
    """
    xmin, ymin, xmax, ymax = bounds
    cell = frame.cell
    # In floats, as R computes them, so that infinite bounds are clamped to
    # the frame. R's 1-based first cell, less one, is the 0-based start.
    col_start = max(1.0, float(np.floor((xmin - pad - frame.xmin) / cell)) + 1.0) - 1
    col_stop = min(float(frame.cols), float(np.ceil((xmax + pad - frame.xmin) / cell)))
    row_start = max(1.0, float(np.floor((frame.ymax - ymax - pad) / cell)) + 1.0) - 1
    row_stop = min(float(frame.rows), float(np.ceil((frame.ymax - ymin + pad) / cell)))
    if col_start >= col_stop or row_start >= row_stop:
        return None
    return sub_frame(
        frame, (int(row_start), int(row_stop)), (int(col_start), int(col_stop))
    )


def _polygons(geoms) -> np.ndarray:
    """Return the non-empty polygons and multipolygons of ``geoms``, or refuse others."""
    geoms = np.asarray(geoms, dtype=object).ravel()
    faults = polygon_faults(geoms)
    check_faults(faults)
    return geoms[faults >= 0]


def polygon_faults(geoms: np.ndarray) -> np.ndarray:
    """Return, for each of ``geoms``, -1 if it is missing or empty, 0 for a
    polygon or multipolygon with finite coordinates, 1 for another kind of
    shape, and 2 for a polygon with coordinates that are not finite."""
    faults = np.zeros(len(geoms), dtype=np.int8)
    faults[shapely.is_missing(geoms) | shapely.is_empty(geoms)] = -1
    kinds = shapely.get_type_id(geoms)
    faults[(faults == 0) & ~np.isin(kinds, [3, 6])] = 1
    coords, owner = shapely.get_coordinates(geoms, return_index=True)
    infinite = np.zeros(len(geoms), dtype=bool)
    infinite[owner[~np.isfinite(coords).all(axis=1)]] = True
    faults[(faults == 0) & infinite] = 2
    return faults


def check_faults(faults: np.ndarray) -> None:
    """Refuse shapes with any of :func:`polygon_faults`."""
    if (faults == 1).any():
        msg = "shapes must be polygons or multipolygons"
        raise TypeError(msg)
    if (faults == 2).any():
        msg = "shapes must have finite coordinates"
        raise ValueError(msg)


def rasterise(geoms: np.ndarray, frame: Frame) -> np.ndarray:
    """Mark the cells of ``frame`` whose centres lie inside any of ``geoms``.

    A centre on a shape's boundary is outside it, as for
    :func:`shapely.contains_xy`, which decides every centre near an edge.
    """
    return cover(_polygons(geoms), frame)


def cover(polygons: np.ndarray, frame: Frame) -> np.ndarray:
    """Mark the cells of ``frame`` whose centres lie inside any of
    ``polygons``, as :func:`rasterise` does, for polygons it accepts."""
    out = np.zeros(frame.shape, dtype=bool)
    x = frame.xmin + (np.arange(frame.cols) + 0.5) * frame.cell
    y = frame.ymax - (np.arange(frame.rows) + 0.5) * frame.cell
    for geom in polygons:
        x0, y0, x1, y1 = geom.bounds
        cols = np.flatnonzero((x > x0) & (x < x1))
        rows = np.flatnonzero((y > y0) & (y < y1))
        if len(cols) == 0 or len(rows) == 0:
            continue
        block = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
        if len(rows) * len(cols) <= _SMALL_BLOCK:
            out[block] |= shapely.contains_xy(
                geom, x[None, block[1]], y[block[0], None]
            )
        else:
            out[block] |= _scanline(geom, x[block[1]], y[block[0]])
    return out


#: The most cells GEOS decides one by one: in blocks this small, as for a
#: dot, that is quicker than counting crossings, with the same result.
_SMALL_BLOCK = 4096


#: The most edge crossings of rows computed at once.
_CROSSINGS = 1 << 21


def _scanline(geom, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mark the centres ``(x[c], y[r])`` inside ``geom``; ``x`` rises evenly
    and ``y`` falls.

    Counts, for each row, the edges a ray to the right of each centre
    crosses, with the half-open rule: an edge crosses a row if one end lies
    above the centre and the other does not. The count is exact except where
    a centre lies on, or within rounding error of, the boundary; GEOS
    decides those centres.
    """
    coords, ring = shapely.get_coordinates(
        shapely.get_rings(shapely.get_parts(geom)), return_index=True
    )
    scale = max(np.abs(coords).max(), np.abs(x).max(), np.abs(y).max())
    if scale > 1e150:
        # The crossings could overflow: leave every centre to GEOS.
        xx, yy = np.meshgrid(x, y)
        return shapely.contains_xy(geom, xx, yy)
    same = ring[:-1] == ring[1:]
    a, b = coords[:-1][same], coords[1:][same]
    # Rows whose centre lies in [min(y0, y1), max(y0, y1)); -y rises.
    lo, hi = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
    start = np.searchsorted(-y, -hi, side="right")
    n = np.searchsorted(-y, -lo, side="right") - start
    rows, cols = len(y), len(x)
    flips = np.zeros(rows * (cols + 1), dtype=np.int64)
    # The error in a crossing is a few units in the last place of ``scale``.
    tol = scale * 2.0**-40
    step = x[1] - x[0] if cols > 1 else 1.0
    near = []
    # Crossings, a bounded number at a time: jagged outlines cross many
    # rows per edge.
    total = np.cumsum(n)
    cuts = (
        np.searchsorted(total, np.arange(_CROSSINGS, total[-1], _CROSSINGS))
        if len(n)
        else []
    )
    for e0, e1 in zip(np.r_[0, cuts], np.r_[cuts, len(n)], strict=True):
        m = n[e0:e1]
        edge = e0 + np.repeat(np.arange(len(m)), m)
        row = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m - start[e0:e1], m)
        (x0, y0), (x1, y1), yc = a[edge].T, b[edge].T, y[row]
        xs = x0 + (yc - y0) * (x1 - x0) / (y1 - y0)
        # The crossing lies right of centres [0, k). Centres are evenly
        # spaced: where rounding could put k one out, the crossing is within
        # ``tol`` of a centre, which GEOS then decides.
        at = (xs - x[0]) / step
        k = np.clip(np.ceil(at), 0, cols).astype(np.intp)
        flips += np.bincount(row * (cols + 1), minlength=len(flips))
        flips += np.bincount(row * (cols + 1) + k, minlength=len(flips))
        if 2 * tol < step:
            c = np.clip(np.rint(at), 0, cols - 1).astype(np.intp)
            close = np.abs(x[c] - xs) <= tol
            near.append(np.stack([row[close], c[close]]))
        else:
            near.append(_runs(row, xs - tol, xs + tol, x))
    flips = (flips & 1).astype(np.int8).reshape(rows, cols + 1)
    # Parity wraps safely in int8.
    inside = (np.cumsum(flips, axis=1, dtype=np.int8)[:, :cols] & 1).astype(bool)
    # Vertices and horizontal edges on a row of centres: the half-open rule
    # skips them, but a centre on them is on the boundary.
    on = np.searchsorted(-y, -coords[:, 1])
    hit = on < rows
    hit[hit] = y[on[hit]] == coords[hit, 1]
    near.append(_runs(on[hit], coords[hit, 0] - tol, coords[hit, 0] + tol, x))
    flat = (a[:, 1] == b[:, 1]) & np.isin(a[:, 1], y)
    xa, xb = np.minimum(a[flat, 0], b[flat, 0]), np.maximum(a[flat, 0], b[flat, 0])
    near.append(_runs(np.searchsorted(-y, -a[flat, 1]), xa - tol, xb + tol, x))
    r, c = np.unique(np.concatenate(near, axis=1), axis=1)
    inside[r, c] = shapely.contains_xy(geom, x[c], y[r])
    return inside


def _runs(rows: np.ndarray, x0: np.ndarray, x1: np.ndarray, x: np.ndarray):
    """Return the ``(row, col)`` pairs of centres with ``x0 <= x[col] <= x1`` in each row."""
    start = np.searchsorted(x, x0, side="left")
    n = np.searchsorted(x, x1, side="right") - start
    k = np.repeat(np.arange(len(rows)), n)
    return np.stack(
        [rows[k], np.arange(n.sum()) - np.repeat(np.cumsum(n) - n - start, n)]
    )


def distance_field(mask: np.ndarray) -> np.ndarray:
    """Return each cell's Euclidean distance, in cells, to the nearest cell of ``mask``.

    Distances are between cell centres: 0 inside the shape, and infinite
    everywhere when the shape is empty.
    """
    return distance_fields([mask])[0]


def distance_fields(masks: list[np.ndarray]) -> list[np.ndarray]:
    """Return :func:`distance_field` of each mask, computed together on
    several threads.

    The distances are exact, as SciPy's ``distance_transform_edt`` gives
    them, to the bit.
    """
    masks = [np.ascontiguousarray(m, dtype=bool) for m in masks]
    for m in masks:
        if m.ndim != 2:
            msg = "mask must be a 2-D boolean array"
            raise TypeError(msg)
    return distance_grids(masks, _threads.THREADS)
