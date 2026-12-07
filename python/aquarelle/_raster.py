"""Grids of cells on the page (ggwatercolor's ``wash-grob.R`` and ``paint-grob.R``).

Paint is computed on a grid of square cells whose size is set by ``dpi``.
Lengths are millimetres on the page; the origin is the bottom left of the
panel. Row 0 is the top row.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.ndimage import distance_transform_edt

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
    missing = shapely.is_missing(geoms)
    geoms = geoms[~missing]
    geoms = geoms[~shapely.is_empty(geoms)]
    if not np.all(np.isin(shapely.get_type_id(geoms), [3, 6])):
        msg = "shapes must be polygons or multipolygons"
        raise TypeError(msg)
    if not np.isfinite(shapely.get_coordinates(geoms)).all():
        msg = "shapes must have finite coordinates"
        raise ValueError(msg)
    return geoms


def rasterise(geoms: np.ndarray, frame: Frame) -> np.ndarray:
    """Mark the cells of ``frame`` whose centres lie inside any of ``geoms``.

    A centre on a shape's boundary is outside it.
    """
    out = np.zeros(frame.shape, dtype=bool)
    x = frame.xmin + (np.arange(frame.cols) + 0.5) * frame.cell
    y = frame.ymax - (np.arange(frame.rows) + 0.5) * frame.cell
    for geom in _polygons(geoms):
        x0, y0, x1, y1 = geom.bounds
        cols = np.flatnonzero((x > x0) & (x < x1))
        rows = np.flatnonzero((y > y0) & (y < y1))
        if len(cols) == 0 or len(rows) == 0:
            continue
        shapely.prepare(geom)
        xx, yy = np.meshgrid(x[cols], y[rows])
        block = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
        out[block] |= shapely.contains_xy(geom, xx, yy)
    return out


def distance_field(mask: np.ndarray) -> np.ndarray:
    """Return each cell's Euclidean distance, in cells, to the nearest cell of ``mask``.

    Distances are between cell centres: 0 inside the shape, and infinite
    everywhere when the shape is empty.
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.full(mask.shape, np.inf)
    return distance_transform_edt(~mask)
