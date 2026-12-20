"""Polygons from Matplotlib paths."""

from __future__ import annotations

import numpy as np
import shapely
from matplotlib.path import Path
from matplotlib.transforms import Affine2D

#: The most edge and point pairs whose crossings are counted at once.
_PAIRS = 1 << 22

#: How far lines may stray from the curves they replace, as a share of the
#: diagonal of the path's bounds.
_TOLERANCE = 1e-4


def shape_from_path(path: Path) -> shapely.MultiPolygon:
    """Return the area that Matplotlib fills for ``path``, as polygons.

    Each run of the path, begun by a MOVETO, is a ring; a run that is not
    closed is closed, as Matplotlib closes it to fill it. Curves become
    lines, which stray from them by at most a ten-thousandth of the path's
    size. A vertex that is not finite ends its run, as it ends Matplotlib's
    line. A point is inside where the rings wind round it a number of
    times other than zero, as Matplotlib fills paths: rings may cross one
    another and themselves, as the outlines of some fonts' letters do.

    :param path: a Matplotlib path, such as a
        :class:`~matplotlib.textpath.TextPath`, a marker's path or a
        patch's ``get_path()``, in the coordinates of its vertices
    :return: the area, empty if the path fills none
    """
    rings = [r for r in _runs(path) if len(np.unique(r, axis=0)) >= 3]
    if not rings:
        return shapely.MultiPolygon()
    closed = [np.vstack([r, r[:1]]) if (r[0] != r[-1]).any() else r for r in rings]
    # The faces the rings divide the plane into, each with the same winding
    # number at every point.
    faces = shapely.get_parts(
        shapely.polygonize(
            shapely.get_parts(
                shapely.union_all([shapely.LineString(r) for r in closed])
            )
        )
    )
    if len(faces) == 0:
        return shapely.MultiPolygon()
    inside = shapely.get_coordinates(shapely.point_on_surface(faces))
    winding = np.zeros(len(faces), dtype=np.int64)
    for ring in closed:
        x0, y0 = ring.min(axis=0)
        x1, y1 = ring.max(axis=0)
        near = np.flatnonzero(
            (inside[:, 0] >= x0)
            & (inside[:, 0] <= x1)
            & (inside[:, 1] >= y0)
            & (inside[:, 1] <= y1)
        )
        winding[near] += _winding(ring, inside[near])
    area = shapely.union_all(faces[winding != 0])
    polygons = shapely.get_parts(area)
    polygons = polygons[shapely.get_type_id(polygons) == shapely.GeometryType.POLYGON]
    return shapely.MultiPolygon(list(polygons))


def _runs(path: Path) -> list[np.ndarray]:
    """Return the runs of ``path`` as ``(n, 2)`` arrays, with its curves as
    lines; a run is begun by a MOVETO, or by a vertex after one that is not
    finite."""
    vertices = np.asarray(path.vertices, dtype=np.float64)
    finite = vertices[np.isfinite(vertices).all(axis=1)]
    if len(finite) == 0:
        return []
    width, height = finite.max(axis=0) - finite.min(axis=0)
    size = float(np.hypot(width, height))
    # Matplotlib's lines stray from its curves by up to half a unit: scale
    # the path so that half a unit is the tolerance.
    scale = 0.5 / (_TOLERANCE * size) if size > 0 else 1.0
    runs = []
    for scaled in path.to_polygons(Affine2D().scale(scale), closed_only=False):
        xy = np.asarray(scaled, dtype=np.float64) / scale
        good = np.isfinite(xy).all(axis=1)
        for run, kept in zip(
            np.split(xy, np.flatnonzero(~good)),
            np.split(good, np.flatnonzero(~good)),
            strict=True,
        ):
            if kept.any():
                runs.append(run[kept])
    return runs


def _winding(ring: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Return how many times the closed ``ring`` winds round each point,
    anticlockwise positive. Points on the ring are not counted."""
    a, b = ring[:-1], ring[1:]
    out = np.zeros(len(points), dtype=np.int64)
    step = max(1, _PAIRS // max(len(a), 1))
    for start in range(0, len(points), step):
        px = points[start : start + step, 0][None, :]
        py = points[start : start + step, 1][None, :]
        ax, ay = a[:, :1], a[:, 1:]
        bx, by = b[:, :1], b[:, 1:]
        side = (bx - ax) * (py - ay) - (px - ax) * (by - ay)
        up = (ay <= py) & (by > py) & (side > 0)
        down = (ay > py) & (by <= py) & (side < 0)
        out[start : start + step] = up.sum(axis=0) - down.sum(axis=0)
    return out
