"""Grids of cells on the page (ggwatercolor's ``wash-grob.R`` and ``paint-grob.R``).

Paint is computed on a grid of square cells whose size is set by ``dpi``.
Lengths are millimetres on the page; the origin is the bottom left of the
panel. Row 0 is the top row.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import shapely
from aquarelle._core import proximity, rasterise_rings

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
    cells = _long_double_product(
        size_mm[0] / MM_PER_INCH * dpi, size_mm[1] / MM_PER_INCH * dpi
    )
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


def _long_double_product(a: float, b: float) -> float:
    """Multiply as R's ``prod()`` does on x86-64.

    R accumulates in an 80-bit long double, with a 64-bit significand, and
    rounds the result to a double: two roundings, which now and then give a
    different double from ``a * b``.
    """
    if not (math.isfinite(a) and math.isfinite(b)) or a == 0 or b == 0:
        return a * b
    exact = Fraction(a) * Fraction(b)
    size = abs(exact)
    e = size.numerator.bit_length() - size.denominator.bit_length()
    if size >= Fraction(2) ** e:
        e += 1
    scale = Fraction(2) ** (64 - e)
    # round() on a Fraction rounds half to even, as the FPU does.
    return math.copysign(float(Fraction(round(size * scale)) / scale), exact)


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


def _rings(geoms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return every ring's coordinates, the ring offsets, and each ring's polygon."""
    geoms = np.asarray(geoms, dtype=object).ravel()
    kinds = shapely.get_type_id(geoms)
    polygonal = (
        np.isin(kinds, [3, 6]) | shapely.is_empty(geoms) | shapely.is_missing(geoms)
    )
    if not np.all(polygonal):
        msg = "shapes must be polygons or multipolygons"
        raise TypeError(msg)
    # GDAL fills each polygon of a multipolygon on its own.
    parts = shapely.get_parts(geoms)
    rings, ring_part = shapely.get_rings(parts, return_index=True)
    coords, point_ring = shapely.get_coordinates(rings, return_index=True)
    if not np.isfinite(coords).all():
        msg = "shapes must have finite coordinates"
        raise ValueError(msg)
    counts = np.bincount(point_ring, minlength=len(rings))
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return coords, offsets, ring_part.astype(np.int64)


def rasterise(geoms: np.ndarray, frame: Frame) -> np.ndarray:
    """Mark the cells of ``frame`` whose centres lie in any of ``geoms``.

    Each polygon, including each polygon of a multipolygon, is filled on
    its own, by the even-odd rule across its rings, as GDAL fills them for
    ``terra::rasterize()``. GDAL first turns every ring clockwise, and a
    ring's direction decides the cells along an edge that lies exactly on a
    row of cell centres.
    """
    coords, offsets, owners = _rings(geoms)
    if len(owners) == 0:
        return np.zeros(frame.shape, dtype=bool)
    xres = (frame.xmax - frame.xmin) / frame.cols
    yres = (frame.ymax - frame.ymin) / frame.rows
    return rasterise_rings(
        np.ascontiguousarray(coords),
        offsets,
        owners,
        frame.rows,
        frame.cols,
        (frame.xmin, frame.ymax),
        (xres, yres),
    )


def distance_field(mask: np.ndarray) -> np.ndarray:
    """Return each cell's distance, in cells, to the nearest cell of ``mask``.

    Distances are between cell centres: 0 inside the shape, and infinite
    everywhere when the shape is empty. They follow GDAL's proximity
    algorithm, as ``terra::distance()`` does, which offers each cell only
    the nearest shape cells found for its neighbours: a few cells come out
    a fraction of a cell further than the exact Euclidean distance.
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.full(mask.shape, np.inf)
    if mask.all():
        return np.zeros(mask.shape)
    return proximity(np.ascontiguousarray(mask))
