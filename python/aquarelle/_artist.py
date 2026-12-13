"""Matplotlib artists that paint when they are drawn.

Paint is computed at draw time, once the size of the axes on the page is
known, so that lengths such as ``wobble`` and ``width`` are millimetres on
the page, as in ggwatercolor. Results are cached until the axes' size,
limits or scales change.

Shapes are placed by the artist's transform, the axes' data transform by
default, as Matplotlib places its own artists.
"""

from __future__ import annotations

import functools
import warnings
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypeVar, cast, runtime_checkable

import numpy as np
import shapely
from matplotlib import rcParams
from matplotlib.artist import Artist, allow_rasterization
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Colormap, Normalize, to_hex
from matplotlib.container import Container
from matplotlib.image import BboxImage
from matplotlib.path import Path
from matplotlib.transforms import Bbox, IdentityTransform, Transform

from numpy.typing import ArrayLike
from aquarelle.typing import (
    Blend,
    Colormapping,
    Colors,
    Dpi,
    Lines,
    Norming,
    Opacities,
    Shapes,
    Values,
)
from aquarelle import _threads
from aquarelle._brush import brush_alpha
from aquarelle._colour import colour_bytes, faded_cmap, r_bytes, to_grey
from aquarelle._core import composite_images
from aquarelle._data import _is_missing, column
from aquarelle._paint import (
    Layer,
    alternate_edges,
    check_number,
    check_seed,
    clamp,
    multiply_layers,
    paint_alphas,
    paint_units,
    shared_edges,
)
from aquarelle._properties import Antialiased, Settable, arguments, drawn_dpi, kept
from aquarelle._r import unit_seed
from aquarelle._raster import (
    MAX_CELLS,
    MM_PER_INCH,
    Frame,
    capped_dpi,
    check_faults,
    cover,
    polygon_faults,
    rasterise,
    sub_frame,
    wash_frame,
    window_frame,
)
from aquarelle._wash import DIRECTIONS, dry_cells, shape_wash_alpha


def as_shapes(shapes) -> np.ndarray:
    """Return polygons as a 1-D array of shapely geometries.

    Takes a shapely geometry or array of them, a GeoSeries, or a
    GeoDataFrame (its active geometry).
    """
    shapes = getattr(shapes, "geometry", shapes)
    if isinstance(shapes, shapely.Geometry):
        shapes = [shapes]
    return np.asarray(shapes, dtype=object).ravel()


def _per_shape(values, n: int, name: str) -> list:
    """Repeat a single value for every shape, or check there is one per shape."""
    if isinstance(values, str) or np.ndim(values) == 0:
        return [values] * n
    values = list(values)
    if len(values) != n:
        msg = f"{name} needs one value per shape ({n}), or a single value, not {len(values)}"
        raise ValueError(msg)
    return values


def _colours(colour, n: int) -> list[str]:
    # A single colour may be an RGB(A) tuple; a list of them is one per shape.
    is_single = isinstance(colour, str) or (
        np.ndim(colour) == 1
        and len(colour) in (3, 4)
        and not isinstance(colour[0], str)
    )
    colours = [colour] * n if is_single else _per_shape(colour, n, "color")
    return [to_hex(c) for c in colours]


def painted_shapes(shapes: np.ndarray, shown=None) -> np.ndarray:
    """Return which of ``shapes`` are painted: those that are not missing
    or empty, and are ``shown`` (all if ``None``)."""
    keep = ~(shapely.is_missing(shapes) | shapely.is_empty(shapes))
    if shown is not None:
        keep &= shown
    return keep


def _page_state(args: dict, shapes, color, alpha, shown=None) -> dict:
    """Check the shapes an artist paints, their colours and opacities, and
    the arguments every painted artist takes; return the attributes they
    set. Shapes not ``shown`` are not painted, but keep their legend keys.
    The seed drawn for ``seed=None`` is put in ``args``."""
    shapes = as_shapes(shapes)
    keep = painted_shapes(shapes, shown)
    n = len(shapes)
    colours = _colours(color, n)
    alphas = _per_shape(alpha, n, "opacity")
    for a in alphas:
        check_number("opacity", a, high=1)
    dpi = args["dpi"]
    if isinstance(dpi, str):
        if dpi != "figure":
            msg = f"dpi must be a number or 'figure', not {dpi!r}"
            raise ValueError(msg)
    else:
        check_number("dpi", dpi, open_low=True)
        dpi = float(dpi)
    check_number("max_cells", args["max_cells"], low=1)
    args["seed"] = seed = check_seed(args["seed"])
    return {
        "_shapes": shapes[keep],
        "_colours": [c for c, k in zip(colours, keep, strict=True) if k],
        "_alphas": [float(a) for a, k in zip(alphas, keep, strict=True) if k],
        # Each shape's colour and opacity, painted or not, for legend keys.
        "_keys": [(c, float(a)) for c, a in zip(colours, alphas, strict=True)],
        "_monochrome": bool(args["monochrome"]),
        "_dpi": dpi,
        "_max_cells": float(args["max_cells"]),
        "_seed": seed,
    }


@functools.lru_cache(maxsize=256)
def _rgb(colour: str) -> np.ndarray:
    rgb = colour_bytes([colour])[0]
    rgb.flags.writeable = False
    return rgb


def colour_raster(alpha: np.ndarray, colour: str) -> np.ndarray:
    """Return ``(rows, cols, 4)`` RGBA bytes: one colour at varying opacity."""
    rgb = _rgb(colour)
    rgba = np.empty((*alpha.shape, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = r_bytes(clamp(alpha))
    return rgba


#: The most cells in one image of layers laid over one another: 32 MiB of
#: bytes, which Matplotlib turns into eight times as much while it draws.
COMPOSITE_CELLS = 1 << 23

#: What drawing an image costs Matplotlib beyond its cells, in cells.
_IMAGE_CELLS = 1 << 12


def _offset(frame: Frame, grid: Frame) -> tuple[int, int] | None:
    """Return the row and column of ``grid`` that ``frame`` starts at, or
    ``None`` if their cells don't line up."""
    if frame.cell != grid.cell:
        return None
    row = (grid.ymax - frame.ymax) / grid.cell
    col = (frame.xmin - grid.xmin) / grid.cell
    if abs(row - round(row)) > 1e-6 or abs(col - round(col)) > 1e-6:
        return None
    return round(row), round(col)


def composite(
    images: list[tuple[np.ndarray, Frame]],
) -> list[tuple[np.ndarray, Frame]]:
    """Return RGBA images, each to be drawn over those before it, as fewer
    images.

    A run of images whose cells line up becomes one image, laid "over" in
    order, cell by cell, where that is cheaper to draw: where the image
    would have no more cells than the run's images, with an allowance for
    each, and no more than :data:`COMPOSITE_CELLS`. A run that would not is
    halved, and each half tried in turn. Drawn, the result differs only in
    rounding to bytes, and in Matplotlib resampling one image rather than
    each. Its clear cells have the colour of a layer covering them, as each
    layer's do, for a resampler that does not weight colour by opacity.
    """
    out, run = [], []
    for rgba, frame in images:
        at = _offset(frame, run[0][1]) if run else None
        if at is None:
            out += _merged(run)
            run, at = [], (0, 0)
        run.append((rgba, frame, at))
    return out + _merged(run)


def _merged(
    run: list[tuple[np.ndarray, Frame, tuple[int, int]]],
) -> list[tuple[np.ndarray, Frame]]:
    """Lay a run of images that line up over one another, in as few images
    as are cheaper to draw; see :func:`composite`."""
    if not run:
        return []
    grid = run[0][1]
    top = np.array([at[0] for *_, at in run])
    left = np.array([at[1] for *_, at in run])
    bottom = top + [frame.rows for _, frame, _ in run]
    right = left + [frame.cols for _, frame, _ in run]
    cost = np.cumsum((bottom - top) * (right - left) + _IMAGE_CELLS)
    cost = np.r_[0, cost]

    def parts(i: int, j: int) -> list[tuple[np.ndarray, Frame]]:
        box = (
            int(top[i:j].min()),
            int(left[i:j].min()),
            int(bottom[i:j].max()),
            int(right[i:j].max()),
        )
        cells = (box[2] - box[0]) * (box[3] - box[1])
        if j - i == 1 or cells <= min(cost[j] - cost[i], COMPOSITE_CELLS):
            return [_flatten(run[i:j], box, grid)]
        middle = (i + j) // 2
        return parts(i, middle) + parts(middle, j)

    return parts(0, len(run))


def _flatten(
    run: list[tuple[np.ndarray, Frame, tuple[int, int]]],
    box: tuple[int, int, int, int],
    grid: Frame,
) -> tuple[np.ndarray, Frame]:
    """Lay images over one another, each at its row and column on ``grid``,
    in ``box`` (first row, first column, stops)."""
    if len(run) == 1:
        return run[0][:2]
    r0, c0, r1, c1 = box
    rgba = composite_images(
        [
            (np.ascontiguousarray(image), row - r0, col - c0)
            for image, _, (row, col) in run
        ],
        r1 - r0,
        c1 - c0,
        _threads.THREADS,
    )
    frame = Frame(
        cell=grid.cell,
        rows=r1 - r0,
        cols=c1 - c0,
        xmin=grid.xmin + c0 * grid.cell,
        xmax=grid.xmin + c1 * grid.cell,
        ymin=grid.ymax - r1 * grid.cell,
        ymax=grid.ymax - r0 * grid.cell,
    )
    return rgba, frame


def _finite_part(part, xy: np.ndarray):
    """Rebuild a point, line or polygon from its transformed coordinates
    ``xy``, without the vertices that are not finite; ``None`` if too few
    are left."""
    kind = shapely.get_type_id(part)
    if kind == 0:
        return shapely.Point(xy[0]) if np.isfinite(xy).all() else None
    if kind in (1, 2):
        xy = xy[np.isfinite(xy).all(axis=1)]
        return shapely.LineString(xy) if len(xy) >= 2 else None
    rings, at = [], 0
    for ring in shapely.get_rings(part):
        n = shapely.get_num_coordinates(ring)
        # The ring less its closing vertex, then its finite vertices.
        coords = xy[at : at + n - 1]
        at += n
        coords = coords[np.isfinite(coords).all(axis=1)]
        rings.append(coords if len(np.unique(coords, axis=0)) >= 3 else None)
    if not rings or rings[0] is None:
        return None
    return shapely.Polygon(rings[0], [r for r in rings[1:] if r is not None])


def with_coordinates(shapes: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Return shapes with their coordinates replaced by ``xy``, in the order
    :func:`shapely.get_coordinates` gives them. Vertices that are not finite
    are dropped, and parts left with too few are emptied."""
    shapes = np.array(shapes, dtype=object)
    finite = np.isfinite(xy).all(axis=1)
    if finite.all():
        return shapely.set_coordinates(shapes, xy)
    _, owner = shapely.get_coordinates(shapes, return_index=True)
    starts = np.r_[0, np.cumsum(shapely.get_num_coordinates(shapes))]
    good = ~np.isin(np.arange(len(shapes)), owner[~finite])
    shapes[good] = shapely.set_coordinates(
        shapes[good].copy(), xy[np.isin(owner, np.flatnonzero(good))]
    )
    for i in np.flatnonzero(~good):
        parts, at = [], starts[i]
        for part in shapely.get_parts(shapes[i]):
            n = shapely.get_num_coordinates(part)
            rebuilt = _finite_part(part, xy[at : at + n])
            at += n
            if rebuilt is not None:
                parts.append(rebuilt)
        kind = shapely.get_type_id(shapes[i])
        if not parts:
            shapes[i] = {0: shapely.Point(), 1: shapely.LineString()}.get(
                kind, shapely.Polygon()
            )
        elif kind in (4, 5, 6, 7):
            shapes[i] = (
                shapely.GeometryCollection(parts)
                if kind == 7
                else (
                    shapely.multipoints(parts)
                    if kind == 4
                    else shapely.multilinestrings(parts)
                    if kind == 5
                    else shapely.multipolygons(parts)
                )
            )
        else:
            shapes[i] = parts[0]
    return shapes


def _as_path(geoms: np.ndarray, *, rings: bool) -> Path:
    """Return lines, or rings, as one Matplotlib path: each starts with a
    MOVETO, and a ring ends with a CLOSEPOLY, as Matplotlib and Cartopy mark
    the edges of areas."""
    xy, owner = shapely.get_coordinates(geoms, return_index=True)
    if len(xy) == 0:
        return Path(np.empty((0, 2)))
    codes = np.full(len(xy), Path.LINETO, dtype=Path.code_type)
    starts = np.r_[0, np.flatnonzero(np.diff(owner)) + 1]
    codes[starts] = Path.MOVETO
    if rings:
        codes[np.r_[starts[1:], len(xy)] - 1] = Path.CLOSEPOLY
    return Path(xy, codes)


def _runs(path: Path) -> list[np.ndarray]:
    """Return the runs of a path, each begun by a MOVETO, as ``(n, 2)``
    arrays without CLOSEPOLY vertices and those that are not finite."""
    codes = path.codes
    if codes is not None and np.isin(codes, (Path.CURVE3, Path.CURVE4)).any():
        path = path.cleaned(curves=False)
        codes = path.codes
    xy = np.asarray(path.vertices)
    if codes is None:
        codes = np.full(len(xy), Path.LINETO)
        codes[:1] = Path.MOVETO
    keep = np.isin(codes, (Path.MOVETO, Path.LINETO)) & np.isfinite(xy).all(axis=1)
    runs = np.split(np.arange(len(xy)), np.flatnonzero(codes == Path.MOVETO))
    return [xy[run[keep[run]]] for run in runs if keep[run].any()]


def _even_odd(rings: list[np.ndarray]) -> list:
    """Return the polygons that rings which do not cross bound, by the
    even-odd rule: a ring inside an odd number of others is a hole in the
    innermost of them."""
    rings = [r for r in rings if len(np.unique(r, axis=0)) >= 3]
    areas = [shapely.Polygon(r) for r in rings]
    if len(areas) < 2:
        return areas
    outer, inner = shapely.STRtree(areas).query(areas, predicate="contains")
    outer, inner = outer[outer != inner], inner[outer != inner]
    depth = np.bincount(inner, minlength=len(areas))
    holes = {i: [] for i in range(len(areas)) if depth[i] % 2 == 0}
    for o, i in zip(outer, inner, strict=True):
        if depth[i] % 2 == 1 and depth[o] == depth[i] - 1:
            holes[o].append(rings[i])
    return [shapely.Polygon(rings[i], holes[i]) for i in holes]


def _moved_shape(shape, transform: Transform):
    """Return a shape moved by ``transform``, its lines and polygons as
    Matplotlib paths; see :func:`moved`."""
    parts = shapely.get_parts(shapely.get_parts(shape))
    kinds = shapely.get_type_id(parts)
    out = []
    points = parts[kinds == 0]
    if len(points):
        xy = transform.transform(shapely.get_coordinates(points))
        out += list(shapely.points(xy[np.isfinite(xy).all(axis=1)]))
    lines = parts[(kinds == 1) | (kinds == 2)]
    if len(lines):
        runs = _runs(transform.transform_path(_as_path(lines, rings=False)))
        out += [shapely.LineString(run) for run in runs if len(run) >= 2]
    polygons = parts[kinds == 3]
    if len(polygons):
        rings = shapely.get_rings(polygons)
        out += _even_odd(_runs(transform.transform_path(_as_path(rings, rings=True))))
    kind = shapely.get_type_id(shape)
    if not out:
        return {0: shapely.Point(), 1: shapely.LineString()}.get(
            kind, shapely.Polygon()
        )
    found = set(shapely.get_type_id(out).tolist())
    if len(out) == 1 and kind in (0, 1, 2, 3):
        return out[0]
    if found == {0}:
        return shapely.multipoints(out)
    if found == {1}:
        return shapely.multilinestrings(out)
    if found == {3}:
        return shapely.multipolygons(out)
    return shapely.GeometryCollection(out)


def moved(shapes: np.ndarray, transform: Transform) -> np.ndarray:
    """Return shapes moved by ``transform``.

    An affine transform moves vertices. Any other moves lines and polygons
    as Matplotlib paths, which it may cut or bend, as Cartopy's cut them at
    the edge of a map; polygons are rebuilt from their rings by the
    even-odd rule. Either way, vertices sent off the plane are dropped, and
    parts left with too few are emptied.
    """
    if isinstance(transform, IdentityTransform):
        return shapes
    if transform.is_affine:
        xy = transform.transform(shapely.get_coordinates(shapes))
        return with_coordinates(shapes, xy)
    out = np.empty(len(shapes), dtype=object)
    out[:] = [_moved_shape(shape, transform) for shape in shapes]
    return out


def placed(
    shapes: np.ndarray, transform: Transform, ax
) -> tuple[np.ndarray, np.ndarray]:
    """Return shapes placed by ``transform``, and their coordinates as
    fractions of ``ax``, in the order :func:`shapely.get_coordinates` gives
    them.

    The part of ``transform`` that leads to the axes' data coordinates
    moves the shapes as :func:`moved` does, if it is not affine. Vertices
    then move on their own through the axes' data transform, whose scales,
    such as log, can send some off the plane (see :func:`with_coordinates`).
    """
    if transform.contains_branch(ax.transData):
        before, data = transform - ax.transData, ax.transData
    else:
        before, data = transform, IdentityTransform()
    to_axes = data + ax.transAxes.inverted()
    if not before.is_affine:
        shapes, before = moved(shapes, before), IdentityTransform()
    return shapes, (before + to_axes).transform(shapely.get_coordinates(shapes))


def _bounds(shapes: np.ndarray) -> Bbox:
    """Return the bounds of shapes, with the least positive coordinate
    along each axis, from which a log scale starts, as Matplotlib's
    patches give it."""
    bounds = Bbox.null()
    bounds.update_from_data_xy(shapely.get_coordinates(shapes), ignore=True)
    return bounds


def data_bounds(shapes: np.ndarray, transform: Transform, data: Transform) -> Bbox:
    """Return the bounds of shapes placed by ``transform``, in the
    coordinates the axes' data transform ``data`` takes; a null box if
    ``transform`` doesn't lead there, as for Matplotlib's collections."""
    if not any(transform.contains_branch_separately(data)):
        return Bbox.null()
    shapes = moved(shapes, transform - data)
    shapes = shapes[~shapely.is_empty(shapes)]
    if len(shapes) == 0:
        return Bbox.null()
    return _bounds(shapes)


class _PageArtist(Settable, Antialiased, Artist):
    """Shapes placed by the artist's transform, painted on a grid of page
    millimetres."""

    zorder = 1

    #: A shape whose bounds the axes' limits fit in place of the shapes',
    #: as Matplotlib's fit the grid of filled contours and the outline of
    #: a histogram's empty bins; ``None`` for the shapes'.
    _frame = None

    #: Attributes the painted images don't depend on.
    _uncached: frozenset[str] = frozenset({"_keys", "_typical"})

    #: Whether paint can reach past the shapes, now or once the artist is
    #: changed, so that the axes' limits make room for it: see make_room().
    _reaches = False

    # Set by _check(), through _page_state(), from the arguments.
    _shapes: np.ndarray
    _colours: list[str]
    _alphas: list[float]
    _keys: list[tuple[str, float]]
    _monochrome: bool
    _dpi: float
    _max_cells: float
    _seed: int
    _settings: dict

    def __init__(self, args: dict, kwargs: dict) -> None:
        super().__init__()
        if isinstance(self, ScalarMappable):
            # Matplotlib's Artist does not call the next __init__.
            ScalarMappable.__init__(self)
        # The images last drawn, and those drawn before them: a figure
        # drawn on screen and saved, or zoomed and then reset, paints once.
        self._cache: tuple[object, list] = (None, [])
        self._spare: tuple[object, list] = (None, [])
        # A legend key's box, (x0, y0, width, height) in its transform's
        # units; its shapes are then in mm from the box's corner.
        self._box: tuple[float, float, float, float] | None = None
        # The bounds the axes' limits were fitted to, and along which axes.
        self._fitted: tuple[Bbox, tuple[bool, bool]] | None = None
        self._apply(args)
        self.set(**kwargs)

    def __getstate__(self) -> dict:
        # Painted images are not pickled; they are painted again when drawn.
        state = cast("dict", super().__getstate__())
        state["_cache"] = state["_spare"] = (None, [])
        return state

    def _changed(self, changed: set[str]) -> None:
        super()._changed(changed)
        if changed - self._uncached:
            self._cache = self._spare = (None, [])
        if "_shapes" in changed:
            # New shapes: the limits fit them, when they are fitted again.
            self._frame = None

    @property
    def seed(self) -> int:
        """The seed the noise is drawn from."""
        return self._seed

    def set_opacity(self, opacity) -> None:
        """Set the paint's typical opacity, one value or one per shape.
        :meth:`~matplotlib.artist.Artist.set_alpha` fades the whole layer
        instead, as it fades any Matplotlib artist."""
        self._configure({"opacity": opacity})

    def get_opacity(self):
        """Return the paint's typical opacity."""
        return kept(self._args["opacity"])

    def _reach(self) -> float:
        """Return how far paint reaches past the shapes, in mm, that the
        axes' limits make room for."""
        return 0.0

    def _grid_dpi(self, renderer=None) -> float:
        """Return the cells per inch of the grid paint is computed on: with
        ``dpi="figure"``, the resolution ``renderer`` draws images at."""
        if self._dpi != "figure":
            return self._dpi
        if renderer is None:
            figure = self.get_figure(root=True)
            return float(figure.dpi if figure else rcParams["figure.dpi"])
        return drawn_dpi(renderer)

    def get_datalim(self, transData=None) -> Bbox:  # noqa: N803 (Matplotlib's name)
        """Return the shapes' bounds in data coordinates, or a null box if
        the artist's transform doesn't lead there, as for Matplotlib's
        collections. Off the axes, with no transform, the shapes are taken
        to be in data coordinates."""
        shapes = self._shapes
        if self._frame is not None:
            shapes = np.array([self._frame], dtype=object)
        if len(shapes) == 0:
            return Bbox.null()
        data = transData
        if data is None and self.axes is not None:
            data = self.axes.transData
        if data is None or not self.is_transform_set():
            return _bounds(shapes)
        return data_bounds(shapes, self.get_transform(), data)

    def _colour(self, colour: str) -> str:
        return to_grey([colour])[0] if self._monochrome else colour

    def _bbox(self) -> Bbox:
        """Return the box painted in, in display units: the axes', or a key's."""
        if self._box is None:
            return drawn_axes(self).bbox
        x0, y0, w, h = self._box
        return Bbox(self.get_transform().transform([[x0, y0], [x0 + w, y0 + h]]))

    def _page(self, renderer) -> tuple[tuple[float, float], Bbox, float]:
        """Return the box's size in mm, the box in display units, and units per mm."""
        bbox = self._bbox()
        per_mm = renderer.points_to_pixels(72.0) / MM_PER_INCH
        return (bbox.width / per_mm, bbox.height / per_mm), bbox, per_mm

    def _placed(self, shapes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the shapes placed by the artist's transform, and their
        coordinates as fractions of the axes; see :func:`placed`."""
        return placed(shapes, self.get_transform(), self.axes)

    def _to_mm(self, shapes: np.ndarray, panel_mm: tuple[float, float]) -> np.ndarray:
        """Move shapes from the transform's coordinates to mm from the
        axes' bottom left.

        Scales such as log can send points off the plane: those vertices
        are dropped, and parts left with too few are emptied.
        """
        if self._box is not None:
            return shapes
        shapes, xy = self._placed(shapes)
        return with_coordinates(shapes, xy * np.array(panel_mm))

    def in_box(self, box: tuple[float, float, float, float]) -> _PageArtist:
        """Paint in ``box``, (x0, y0, width, height) in the transform's units,
        with shapes in mm from its corner, as a legend key does."""
        x0, y0, width, height = box
        self._box = (float(x0), float(y0), float(width), float(height))
        return self

    def _images(
        self,
        panel_mm: tuple[float, float],
        shapes: np.ndarray,
        mask: np.ndarray | None,
        dpi: float | None = None,
    ) -> list[tuple[np.ndarray, Frame]]:
        """Return RGBA images and their frames, for shapes and mask in mm, on
        a grid of ``dpi`` cells per inch (the artist's by default)."""
        raise NotImplementedError

    def _cache_key(self, renderer) -> tuple:
        # Images are kept as drawn: averaged into the pixels, or not.
        drawn = (self._antialiased, drawn_dpi(renderer))
        if self._box is not None:
            return (
                *drawn,
                renderer.points_to_pixels(72.0),
                self._grid_dpi(renderer),
                tuple(self._bbox().bounds),
            )
        # Where the shapes land, which any change of limits, scale,
        # projection or transform moves, polar axes' offsets and FuncScales
        # included.
        landed = [self._placed(self._shapes)[1]]
        mask = getattr(self, "_mask", None)
        if mask is not None:
            landed.append(self._placed(mask)[1])
        return (
            *drawn,
            renderer.points_to_pixels(72.0),
            self._grid_dpi(renderer),
            tuple(drawn_axes(self).bbox.bounds),
            *(hash(xy.tobytes()) for xy in landed),
        )

    @allow_rasterization
    def draw(self, renderer) -> None:
        """Compute the paint for the axes' current size, then draw it."""
        if not self.get_visible() or len(self._shapes) == 0:
            return
        if self._box is None and self.axes is None:
            return
        if self._fitted is not None and self._box is None:
            _watch(self.axes)
            # The axes' limits are settled before their artists are drawn.
            _OUTGROWN.pop(self.axes, None)
        panel_mm, bbox, per_mm = self._page(renderer)
        # Axes with no area have no room for paint.
        if not (bbox.width > 0 and bbox.height > 0):
            self.stale = False
            return
        key = self._cache_key(renderer)
        if self._cache[0] != key and self._spare[0] == key:
            self._cache, self._spare = self._spare, self._cache
        elif self._cache[0] != key:
            shapes = self._to_mm(self._shapes, panel_mm)
            mask = getattr(self, "_mask", None)
            if mask is not None:
                mask = self._to_mm(mask, panel_mm)
            images = self._images(panel_mm, shapes, mask, self._grid_dpi(renderer))
            place = (bbox.x0, bbox.y0, per_mm)
            images = self._averaged(composite(images), renderer, place)
            self._spare, self._cache = self._cache, (key, images)
        renderer.open_group(type(self).__name__, gid=self.get_gid())
        for rgba, frame in self._cache[1]:
            extent = Bbox.from_extents(
                bbox.x0 + frame.xmin * per_mm,
                bbox.y0 + frame.ymin * per_mm,
                bbox.x0 + frame.xmax * per_mm,
                bbox.y0 + frame.ymax * per_mm,
            )
            image = BboxImage(extent, interpolation="bilinear", origin="upper")
            image.set_figure(self.figure)
            image.set_data(rgba)
            image.set_clip_on(self.get_clip_on())
            image.set_clip_box(self.get_clip_box())
            image.set_clip_path(self.get_clip_path())
            image.set_alpha(self.get_alpha())
            image.draw(renderer)
        renderer.close_group(type(self).__name__)
        self.stale = False


def _values(values) -> np.ma.MaskedArray:
    """Return values to map to colours as a 1-D masked array of floats, with
    missing values masked."""
    if not isinstance(values, np.ma.MaskedArray):
        values = column(values, name="array")
    if values.ndim != 1:
        msg = f"array must be one-dimensional, not of shape {values.shape}"
        raise ValueError(msg)
    if values.dtype == object:
        values = np.array([np.nan if _is_missing(v) else v for v in values])
    if values.dtype.kind not in "biuf":
        msg = (
            f"array must be numbers, not {values.dtype}; give colours, such as "
            "categories mapped to colours with a dict, as color"
        )
        raise TypeError(msg)
    return np.ma.masked_invalid(values.astype(np.float64))


class _Mapped(Settable, ScalarMappable):
    """Colours from values, as Matplotlib's collections map them.

    With an ``array`` of values, one per shape, each shape takes its colour
    from ``cmap`` and ``norm`` in place of ``color``, and ``fig.colorbar()``
    draws a colorbar for the layer. The colour's own opacity multiplies the
    paint's, and a shape whose colour is clear, as a missing value's is by
    default, is not painted. The colorbar shows the colours as they are
    painted, at the shapes' typical opacity: see :attr:`cmap`.
    """

    #: Whether the colours are being mapped now, when a change of the norm
    #: must not start the mapping again.
    _mapping = False
    #: The values mapped, as Matplotlib's ScalarMappable keeps them.
    _A: np.ma.MaskedArray | None
    #: The shapes' typical opacity, the median of ``opacity``, at which a
    #: colorbar shows the colours; set by _check().
    _typical: float = 1.0
    _monochrome: bool

    @staticmethod
    def _mapped_state(values, opacity) -> dict:
        """Return the attributes the mapping sets: the values mapped, or
        ``None``, and the typical opacity, the median of ``opacity``, one
        value or one per shape (1 for none)."""
        alphas = np.ravel(np.asarray(opacity, dtype=np.float64))
        typical = float(np.median(alphas)) if alphas.size else 1.0
        return {"_A": values, "_typical": typical}

    def _changed(self, changed: set[str]) -> None:
        super()._changed(changed)
        if changed & {"_typical", "_monochrome"}:
            # A colorbar drawn for the layer takes its new look.
            self.callbacks.process("changed", self)

    @property
    def cmap(self) -> Colormap:
        """The colormap a colorbar draws: the colours of :meth:`get_cmap`
        at the shapes' typical opacity, the median of ``opacity``, in greys
        if ``monochrome``. The shapes' colours are mapped from the colormap
        given, which :meth:`get_cmap` returns."""
        return faded_cmap(self.get_cmap(), self._typical, grey=self._monochrome)

    @cmap.setter
    def cmap(self, cmap) -> None:
        # Matplotlib's own setter, which ty reads as the colormap it holds.
        ScalarMappable.cmap.fset(self, cmap)  # ty: ignore[missing-attribute]

    def set_array(self, A) -> None:  # noqa: N803 (Matplotlib's name)
        """Set the values the shapes' colours are mapped from, one per
        shape; or ``None`` to paint them in ``color``."""
        self._configure({"array": None if A is None else _values(A)})

    def get_array(self) -> np.ma.MaskedArray | None:
        """Return the values the shapes' colours are mapped from, or ``None``."""
        return self._A

    def get_clim(self):
        """Return the values mapped to the ends of the colormap."""
        # Matplotlib 3.12.0.dev reads a colorizer property here that only
        # ColorizingArtist has, so a ScalarMappable cannot. Remove this
        # when a release corrects it: matplotlib/matplotlib#32735.
        return self.norm.vmin, self.norm.vmax

    def changed(self) -> None:
        """Map the colours again, from a new colormap or norm, and tell the
        layer's colorbar."""
        if not self._mapping and self._args:
            array = self._args.get("array")
            if self._pending is not None:
                array = self._pending.get("array", array)
            self._configure({"array": array})
        super().changed()

    def _mapped(self, args: dict, color, alpha, n: int, each: str) -> tuple:
        """Return a colour and an opacity for each of ``n`` shapes, which of
        them are shown (``None`` for all), and the values mapped: from
        ``args["array"]``, or else ``color`` and ``opacity``."""
        values = args.get("array")
        if values is None:
            return _colours(color, n), _per_shape(alpha, n, "opacity"), None, None
        if len(values) != n:
            msg = f"array needs one value per {each} ({n}), not {len(values)}"
            raise ValueError(msg)
        alphas = _per_shape(alpha, n, "opacity")
        for a in alphas:
            check_number("opacity", a, high=1)
        if n == 0:
            return [], [], np.zeros(0, dtype=bool), values
        self._mapping = True
        try:
            if not self.norm.scaled():
                self.norm.autoscale_None(values)
            rgba = self.to_rgba(values)
        finally:
            self._mapping = False
        opacities = [
            float(a) * float(c) for a, c in zip(alphas, rgba[:, 3], strict=True)
        ]
        return [to_hex(c) for c in rgba], opacities, rgba[:, 3] > 0, values


#: The arguments of :func:`paint_settings`.
PAINT_SETTINGS = (
    "merge",
    "blend",
    "pooling",
    "pooling_size",
    "rim",
    "rim_width",
    "wobble",
    "wobble_size",
    "granulation",
    "grain_size",
)


class Paint(_PageArtist, _Mapped):
    """Watercolour fills of polygons, painted when drawn.

    Lengths are millimetres on the page. Each shape, or each group of shapes
    with ``merge=True``, is painted with its own noise.

    :param shapes: polygons in data coordinates, or in those of
        ``transform``: shapely geometries, a GeoSeries or a GeoDataFrame
    :param color: one colour, or one per shape
    :param opacity: typical opacity, one value or one per shape
    :param merge: paint shapes of the same colour and opacity together, as
        one area; ``False`` paints each shape on its own
    :param shared_edges: where shapes share a border, as the regions of a
        map or touching bars do, their edges stray together along it, so
        that no paper shows between them and they do not overlap. Where
        three or more shapes meet, a little paper can still show, within
        about ``wobble`` of the point. A shape with no other shape within
        ``wobble`` and 1 mm of its bounds keeps noise of its own. ``False`` gives
        every shape's edge noise of its own, as ggwatercolor does, and
        paper can show along each border
    :param blend: ``"over"`` lays paint over earlier paint; ``"multiply"``
        multiplies overlapping paint, like layers of transparent pigment
    :param monochrome: paint in greys of the same lightness
    :param pooling: variation in opacity across a fill; 0 is flat
    :param pooling_size: feature size of that variation
    :param rim: extra opacity at the edge of a fill
    :param rim_width: distance over which the rim fades
    :param wobble: how far the paint's edge strays from the shape's
    :param wobble_size: feature size of the strays
    :param granulation: strength of the pigment grain; 0 is none
    :param grain_size: feature size of the grain
    :param dpi: cells per inch of the grid paint is computed on, or ``"figure"`` for
        the resolution the figure is drawn at: coarse on screen, fine in
        ``savefig()``
    :param max_cells: the most cells in one grid; ``dpi`` is lowered, with a
        warning, to stay within it
    :param seed: an ``int`` that fixes the noise, between -(2**31 - 1) and
        2**31 - 1: the same seed paints the same layer, as it does in
        ggwatercolor; or ``None`` for a random one
    :param kwargs: :class:`~matplotlib.artist.Artist` properties, such as
        ``zorder``, ``label`` or ``transform``. The transform places the
        shapes, as Matplotlib's artists are placed: the axes' data
        transform by default, ``ax.transAxes`` for fractions of the axes,
        or, on a Cartopy map, the shapes' coordinate reference system.
        Paint is only computed within the axes. Colours mapped from values
        take ``array``, one value per shape, with ``cmap``, ``norm`` and
        ``clim``, as Matplotlib's collections do.
    """

    _settable = (
        "shapes",
        "color",
        *PAINT_SETTINGS,
        "shared_edges",
        "monochrome",
        "dpi",
        "max_cells",
        "seed",
    )

    # How the units' edges stray, as paint_images() takes it. Set by
    # _check() from the arguments; artists made from paint that do not
    # take shared_edges keep their own.
    _edges = "own"
    # With _edges == "alternate", an integer for each shape, as
    # paint_images() takes it: None numbers the shapes in order.
    _parity: Sequence[int] | None = None

    # Set by _check() from the arguments.
    _by: str
    _blend: str

    def __init__(
        self,
        shapes: Shapes,
        color: Colors = "#B9794F",
        opacity: Opacities = 0.5,
        *,
        merge: bool = False,
        shared_edges: bool = True,
        blend: Blend = "over",
        monochrome: bool = False,
        pooling: float = 0.25,
        pooling_size: float = 12,
        rim: float = 0.25,
        rim_width: float = 0.5,
        wobble: float = 0.4,
        wobble_size: float = 2.5,
        granulation: float = 0.35,
        grain_size: float = 0.25,
        dpi: Dpi = 300,
        max_cells: float = MAX_CELLS,
        seed: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(arguments(locals()), kwargs)

    def _check(self, args: dict) -> dict:
        args["shapes"] = shapes = as_shapes(args["shapes"])
        colours, alphas, shown, values = self._mapped(
            args, args["color"], args["opacity"], len(shapes), "shape"
        )
        shared = args["shared_edges"]
        if not isinstance(shared, (bool, np.bool_)):
            msg = f"shared_edges must be True or False, not {shared!r}"
            raise TypeError(msg)
        return {
            **self._mapped_state(values, args["opacity"]),
            "_edges": "shared" if shared else "own",
            **self._painted(args, shapes, colours, alphas, shown),
        }

    def _painted(self, args: dict, shapes, color, alpha, shown=None) -> dict:
        """Check the paint's settings, and the shapes, colours and
        opacities it paints; return the attributes they set."""
        settings = paint_settings(**{name: args[name] for name in PAINT_SETTINGS})
        return {
            # The units of paint, as ggwatercolor names them.
            "_by": "fill" if args["merge"] else "feature",
            "_blend": args["blend"],
            "_settings": settings,
            **_page_state(args, shapes, color, alpha, shown),
        }

    def _legend_key(
        self, width: float, height: float, *, color=None, opacity=None
    ) -> Paint:
        """Return a key for a legend box ``width`` by ``height`` mm: a square
        of the first colour, or of ``color``, inset a little, as
        ggwatercolor's key."""
        inset = 0.08
        square = shapely.box(
            inset * width, inset * height, (1 - inset) * width, (1 - inset) * height
        )
        return Paint(
            square,
            self._colours[0] if color is None else color,
            self._alphas[0] if opacity is None else opacity,
            merge=False,
            blend="over",
            monochrome=self._monochrome,
            dpi=self._dpi,
            max_cells=self._max_cells,
            seed=self._seed,
            **self._settings,
        )

    def _images(self, panel_mm, shapes, mask, dpi=None):
        return paint_images(
            panel_mm,
            shapes,
            [self._colour(c) for c in self._colours],
            self._alphas,
            self._settings,
            by=self._by,
            blend=self._blend,
            seed=self._seed,
            dpi=self._grid_dpi() if dpi is None else dpi,
            max_cells=self._max_cells,
            edges=self._edges,
            parity=self._parity,
        )


def paint_settings(
    *,
    merge,
    blend,
    pooling,
    pooling_size,
    rim,
    rim_width,
    wobble,
    wobble_size,
    granulation,
    grain_size,
) -> dict:
    """Check the settings of paint, and return those of the noise as a dict."""
    if not isinstance(merge, (bool, np.bool_)):
        msg = f"merge must be True or False, not {merge!r}"
        raise TypeError(msg)
    if blend not in ("over", "multiply"):
        msg = f"blend must be 'over' or 'multiply', not {blend!r}"
        raise ValueError(msg)
    lengths = {
        "pooling_size": pooling_size,
        "rim_width": rim_width,
        "wobble_size": wobble_size,
        "grain_size": grain_size,
    }
    for name, value in lengths.items():
        check_number(name, value, open_low=True)
    strengths = {
        "pooling": pooling,
        "rim": rim,
        "wobble": wobble,
        "granulation": granulation,
    }
    for name, value in strengths.items():
        check_number(name, value)
    return {**strengths, **lengths}


#: How the edges of units of paint stray: see :func:`paint_images`.
EDGES = ("own", "alternate", "shared")


def paint_images(
    panel_mm,
    shapes,
    colours,
    alphas,
    settings,
    *,
    by,
    blend,
    seed,
    dpi,
    max_cells,
    edges="own",
    parity=None,
) -> list[tuple[np.ndarray, Frame]]:
    """Paint shapes in mm on a grid covering the panel: one image per unit of
    paint, or one blended image with ``blend="multiply"``.

    :param edges: how the units' edges stray: ``"own"``, each with its own
        noise, as ggwatercolor's; ``"alternate"``, for shapes whose
        neighbours have the opposite ``parity``, whose edges move together
        (:func:`alternate_edges`); or ``"shared"``, for shapes that share
        borders, whose edges move together along each border
        (:func:`shared_edges`)
    :param parity: with ``edges="alternate"``, an integer for each shape;
        the index of each shape if ``None``, as for contour bands from the
        lowest. A unit takes the parity of its first shape
    """
    if edges not in EDGES:
        msg = f"edges must be one of {EDGES}, not {edges!r}"
        raise ValueError(msg)
    s = settings
    pad = s["wobble"] + 1
    frame = wash_frame(panel_mm, pad=pad, dpi=dpi, max_cells=max_cells)
    cell = frame.cell
    # Shapes are checked and measured together, which is quicker for many.
    faults = polygon_faults(shapes)
    empty = shapely.is_empty(shapes)
    bounds = shapely.bounds(shapes)
    units = []
    for i, members in enumerate(paint_units(colours, alphas, by), start=1):
        if empty[members].all():
            continue
        if len(members) == 1:
            box = bounds[members[0]]
        else:
            box = shapely.total_bounds(shapes[members])
        window = window_frame(frame, box, pad=pad)
        if window is None:
            continue
        check_faults(faults[members])
        polygons = shapes[members][faults[members] >= 0]
        units.append((i, members[0], window, cover(polygons, window)))
    windows = [window for _, _, window, _ in units]
    fields = None
    if edges == "alternate":
        firsts = [first for _, first, _, _ in units]
        fields = alternate_edges(
            windows,
            firsts if parity is None else [parity[first] for first in firsts],
            seed,
            s["wobble_size"] / cell,
        )
    elif edges == "shared":
        fields = shared_edges(
            windows,
            [mask for *_, mask in units],
            seed,
            s["wobble_size"] / cell,
            # As far as the edges stray: the turn is no steeper than the
            # strays themselves.
            max(s["wobble"] / cell, 1),
        )
    opacities = paint_alphas(
        [mask for *_, mask in units],
        [alphas[first] for _, first, *_ in units],
        [unit_seed(seed, i) for i, *_ in units],
        pooling=s["pooling"],
        pooling_size=s["pooling_size"] / cell,
        rim=s["rim"],
        rim_width=s["rim_width"] / cell,
        wobble=s["wobble"] / cell,
        wobble_size=s["wobble_size"] / cell,
        granulation=s["granulation"],
        grain_size=s["grain_size"] / cell,
        edges=fields,
    )
    layers = (
        Layer(alpha, colours[first], window)
        for (_, first, window, _), alpha in zip(units, opacities, strict=True)
    )
    if blend == "multiply" and len(units) > 1:
        blended = multiply_layers(list(layers))
        return [(r_bytes(blended.rgba), sub_frame(frame, blended.rows, blended.cols))]
    # Each layer's opacities become bytes as they come, which takes an
    # eighth of the memory.
    return [
        (colour_raster(layer.alpha, layer.colour), layer.window) for layer in layers
    ]


class Wash(_PageArtist):
    """Washes of colour around polygons, painted when drawn.

    A wash is strongest at a shape's edge and fades out over ``width``.
    Lengths are millimetres on the page. Shapes of the same colour and
    opacity share a wash. An outward wash runs on under its own shapes for
    ``tuck``, and no wash is painted over other shapes.

    An outward wash reaches up to ``width * (1 + roughness)`` past its
    shapes. :func:`wash` makes room for that in the axes' limits; added
    with ``ax.add_artist()``, a wash leaves the limits alone.

    :param shapes: polygons in data coordinates, or in those of
        ``transform``: shapely geometries, a GeoSeries or a GeoDataFrame
    :param color: one colour, or one per shape
    :param opacity: peak opacity, one value or one per shape
    :param width: nominal reach of the wash
    :param direction: ``"out"`` (around the shapes), ``"in"`` (inside them,
        along their edges) or ``"both"``
    :param tuck: distance an outward wash runs on under its shapes, fading
        out, so that where paint over the shapes strays inside their edges,
        the wash shows and the paper does not. Give 0 for a wash with no
        paint over its shapes, to stop it at their edges, as ggwatercolor does
    :param mask: land, as polygons in the coordinates of ``shapes``, that
        no wash is painted on, and along whose edges no inward wash runs
    :param mask_tolerance: distance the mask is grown by, to close narrow
        gaps between it and the shapes
    :param monochrome: paint in greys of the same lightness
    :param fade: exponent of the fade; above 1 keeps pigment near the shapes
    :param roughness: variation in reach, from 0 (an even band) to 1
    :param reach_size: feature size of that variation; ``1.75 * width`` by default
    :param granulation: strength of the pigment grain; 0 is none
    :param grain_size: feature size of the grain
    :param dpi: cells per inch of the grid the wash is computed on, or ``"figure"`` for
        the resolution the figure is drawn at: coarse on screen, fine in
        ``savefig()``
    :param max_cells: the most cells in the grid; ``dpi`` is lowered, with a
        warning, to stay within it
    :param seed: an ``int`` that fixes the noise, between -(2**31 - 1) and
        2**31 - 1: the same seed paints the same layer, as it does in
        ggwatercolor; or ``None`` for a random one
    :param kwargs: :class:`~matplotlib.artist.Artist` properties, such as
        ``zorder``, ``label`` or ``transform``. The transform places the
        shapes, as Matplotlib's artists are placed: the axes' data
        transform by default, ``ax.transAxes`` for fractions of the axes,
        or, on a Cartopy map, the shapes' coordinate reference system.
        Paint is only computed within the axes.
    """

    _settable = (
        "shapes",
        "color",
        "width",
        "direction",
        "tuck",
        "mask",
        "mask_tolerance",
        "monochrome",
        "fade",
        "roughness",
        "reach_size",
        "granulation",
        "grain_size",
        "dpi",
        "max_cells",
        "seed",
    )

    _reaches = True

    # Set by _check() from the arguments.
    _direction: str
    _mask: np.ndarray | None

    def __init__(
        self,
        shapes: Shapes,
        color: Colors = "#4E9DB5",
        opacity: Opacities = 0.75,
        *,
        width: float = 4,
        direction: Literal["out", "in", "both"] = "out",
        tuck: float = 0.3,
        mask: Shapes | None = None,
        mask_tolerance: float = 0.5,
        monochrome: bool = False,
        fade: float = 1.6,
        roughness: float = 0.6,
        reach_size: float | None = None,
        granulation: float = 0.5,
        grain_size: float = 0.25,
        dpi: Dpi = 300,
        max_cells: float = MAX_CELLS,
        seed: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(arguments(locals()), kwargs)

    def _check(self, args: dict) -> dict:
        direction, width = args["direction"], args["width"]
        if direction not in DIRECTIONS:
            msg = f"direction must be one of {DIRECTIONS}, not {direction!r}"
            raise ValueError(msg)
        reach_size = args["reach_size"]
        if reach_size is None:
            reach_size = 1.75 * width
        check_number("width", width, open_low=True)
        check_number("fade", args["fade"], open_low=True)
        check_number("roughness", args["roughness"], high=1)
        check_number("reach_size", reach_size, open_low=True)
        check_number("granulation", args["granulation"])
        check_number("grain_size", args["grain_size"], open_low=True)
        check_number("mask_tolerance", args["mask_tolerance"])
        check_number("tuck", args["tuck"])
        mask = args["mask"]
        args["mask"] = mask = None if mask is None else as_shapes(mask)
        args["shapes"] = as_shapes(args["shapes"])
        settings = {
            "width": width,
            "fade": args["fade"],
            "roughness": args["roughness"],
            "reach_size": reach_size,
            "granulation": args["granulation"],
            "grain_size": args["grain_size"],
            "mask_tolerance": args["mask_tolerance"],
            "tuck": args["tuck"],
        }
        return {
            "_direction": direction,
            "_mask": mask,
            "_settings": settings,
            **_page_state(args, args["shapes"], args["color"], args["opacity"]),
        }

    def _changed(self, changed: set[str]) -> None:
        super()._changed(changed)
        # The room in the limits follows the reach; see make_room().
        fitted = self._fitted is not None and self.axes is not None
        if fitted and changed & {"_settings", "_direction"}:
            # Matplotlib's stub leaves out None, which the method documents.
            self.axes.autoscale(enable=None)  # ty: ignore[invalid-argument-type]

    def _reach(self) -> float:
        if self._direction == "in":
            return 0.0
        return self._settings["width"] * (1 + self._settings["roughness"])

    def _images(self, panel_mm, shapes, mask, dpi=None):
        s = self._settings
        frame = wash_frame(
            panel_mm,
            pad=s["width"] * (1 + s["roughness"]),
            dpi=self._grid_dpi() if dpi is None else dpi,
            max_cells=self._max_cells,
        )
        cell = frame.cell
        groups: dict[tuple[str, float], list[int]] = {}
        for i, key in enumerate(zip(self._colours, self._alphas, strict=True)):
            groups.setdefault(key, []).append(i)
        masks = [rasterise(shapes[members], frame) for members in groups.values()]
        dry = None
        if mask is not None and len(mask):
            dry = dry_cells(mask, frame, s["mask_tolerance"])
        blocked = np.any(masks, axis=0)
        if dry is not None:
            blocked = blocked | dry

        images = []
        for (colour, alpha), covered in zip(groups, masks, strict=True):
            wash = shape_wash_alpha(
                covered,
                blocked=blocked,
                dry=dry,
                direction=self._direction,
                tuck=s["tuck"] / cell,
                width=s["width"] / cell,
                alpha=alpha,
                fade=s["fade"],
                roughness=s["roughness"],
                reach_size=s["reach_size"] / cell,
                granulation=s["granulation"],
                grain_size=s["grain_size"] / cell,
                seed=self._seed,
            )
            images.append((colour_raster(wash, self._colour(colour)), frame))
        return images


def _parts(line) -> list[np.ndarray]:
    """Return a line's paths as ``(n, 2)`` arrays, without rows that have NaN."""
    if line is None:
        return []
    if isinstance(line, shapely.Geometry):
        if line.is_empty:
            return []
        if isinstance(line, shapely.MultiLineString):
            paths = [shapely.get_coordinates(part) for part in line.geoms]
        elif isinstance(line, shapely.LineString):  # LinearRing too
            paths = [shapely.get_coordinates(line)]
        else:
            msg = (
                f"lines must be LineStrings or MultiLineStrings, not {line.geom_type}; "
                "for the outlines of polygons, pass their .boundary"
            )
            raise TypeError(msg)
    else:
        path = np.asarray(line, dtype=np.float64)
        if path.ndim != 2 or path.shape[1] != 2:
            msg = f"a path must be an array of shape (n, 2), not {path.shape}"
            raise ValueError(msg)
        paths = [path]
    paths = [p[~np.isnan(p).any(axis=1)] for p in paths]
    if any(np.isinf(p).any() for p in paths):
        msg = "lines must have finite coordinates"
        raise ValueError(msg)
    return [p for p in paths if len(p) >= 2]


def as_lines(lines) -> list:
    """Return lines as a list: one line, or a sequence of them.

    Takes a LineString or MultiLineString, an ``(n, 2)`` array, a sequence
    of them, a GeoSeries, or a GeoDataFrame (its active geometry).
    """
    lines = getattr(lines, "geometry", lines)
    if isinstance(lines, shapely.Geometry):
        return [lines]
    try:
        array = np.asarray(lines, dtype=np.float64)
    except (TypeError, ValueError):
        return list(lines)
    return [array] if array.ndim == 2 else list(array)


def _paths(lines: list) -> tuple[np.ndarray, list[int]]:
    """Return LineStrings, one per path, and the index of the line each is from.

    Each part of a MultiLineString is a path. Rows with NaN are dropped,
    joining the points either side, and so are paths of fewer than two points.
    """
    paths, owners = [], []
    for i, line in enumerate(lines):
        for path in _parts(line):
            paths.append(shapely.linestrings(path))
            owners.append(i)
    return np.array(paths, dtype=object).reshape(-1), owners


def _within(path: np.ndarray, box: tuple[float, float, float, float]) -> list:
    """Return the parts of ``path`` inside ``box``: the path itself if it
    lies inside."""
    x0, y0, x1, y1 = box
    lo, hi = path.min(axis=0), path.max(axis=0)
    if lo[0] >= x0 and lo[1] >= y0 and hi[0] <= x1 and hi[1] <= y1:
        return [path]
    cut = shapely.clip_by_rect(shapely.linestrings(path), x0, y0, x1, y1)
    parts = shapely.get_parts(cut)
    parts = parts[shapely.get_type_id(parts) == 1]
    return [p for p in map(shapely.get_coordinates, parts) if len(p) >= 2]


class Brush(_PageArtist, _Mapped):
    """Lines painted as brush strokes, when drawn.

    Each path is one stroke, whose width varies along it and narrows towards
    the ends. Lengths, ``width`` included, are millimetres on the page, as
    in ggwatercolor's ``geom_path_watercolor()``.

    :param lines: lines in data coordinates, or in those of ``transform``:
        LineStrings or MultiLineStrings (one stroke per part), ``(n, 2)``
        arrays, a sequence of them, a GeoSeries or a GeoDataFrame. Rows
        with NaN are dropped. A line the transform cuts, as Cartopy's cut
        lines at the edge of a map, is one stroke per piece, with the
        line's seed.
    :param color: one colour, or one per line
    :param opacity: typical opacity, one value or one per line
    :param width: typical width of the stroke, one value or one per line
    :param width_variation: how much the width changes along the line, as a
        proportion of ``width``; 0 for a constant width
    :param variation_size: distance along the line over which the stroke
        changes
    :param taper: distance from each end over which the stroke narrows; 0
        for no taper
    :param pigment_variation: how much the opacity changes along the line,
        as a proportion of ``opacity``
    :param dry_brush: strength of the streaks where the paint is thin, in
        [0, 1]; only with ``pigment_variation`` above 0
    :param monochrome: paint in greys of the same lightness
    :param rim: extra opacity at the edge of the stroke
    :param rim_width: distance over which the rim fades
    :param wobble: how far the edge strays from a smooth outline
    :param wobble_size: feature size of the strays
    :param granulation: strength of the pigment grain; 0 is none
    :param grain_size: feature size of the grain
    :param dpi: cells per inch of the grid strokes are computed on, or ``"figure"`` for
        the resolution the figure is drawn at: coarse on screen, fine in
        ``savefig()``
    :param max_cells: the most cells in a grid the size of the axes; ``dpi``
        is lowered, with a warning, to stay within it
    :param seed: an ``int`` that fixes the noise, between -(2**31 - 1) and
        2**31 - 1: the same seed paints the same layer, as it does in
        ggwatercolor; or ``None`` for a random one
    :param kwargs: :class:`~matplotlib.artist.Artist` properties, such as
        ``zorder``, ``label`` or ``transform``. The transform places the
        lines, as Matplotlib's artists are placed: the axes' data
        transform by default, ``ax.transAxes`` for fractions of the axes,
        or, on a Cartopy map, the lines' coordinate reference system.
        Paint is only computed within the axes. Colours mapped from values
        take ``array``, one value per line, with ``cmap``, ``norm`` and
        ``clim``, as Matplotlib's collections do.
    """

    zorder = 2

    _settable = (
        "lines",
        "color",
        "width",
        "width_variation",
        "variation_size",
        "taper",
        "pigment_variation",
        "dry_brush",
        "monochrome",
        "rim",
        "rim_width",
        "wobble",
        "wobble_size",
        "granulation",
        "grain_size",
        "dpi",
        "max_cells",
        "seed",
    )

    # Set by _check() from the arguments.
    _widths: list[float]

    def __init__(
        self,
        lines: Lines,
        color: Colors = "#4E9DB5",
        opacity: Opacities = 0.7,
        *,
        width: float | ArrayLike = 1.2,
        width_variation: float = 0.35,
        variation_size: float = 18,
        taper: float = 4,
        pigment_variation: float = 0,
        dry_brush: float = 0,
        monochrome: bool = False,
        rim: float = 0.3,
        rim_width: float = 0.3,
        wobble: float = 0.15,
        wobble_size: float = 1.2,
        granulation: float = 0.35,
        grain_size: float = 0.25,
        dpi: Dpi = 300,
        max_cells: float = MAX_CELLS,
        seed: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(arguments(locals()), kwargs)

    def _check(self, args: dict) -> dict:
        settings = {
            name: args[name]
            for name in (
                "width_variation",
                "variation_size",
                "taper",
                "pigment_variation",
                "dry_brush",
                "rim",
                "rim_width",
                "wobble",
                "wobble_size",
                "granulation",
                "grain_size",
            )
        }
        for name in ("width_variation", "pigment_variation", "dry_brush"):
            check_number(name, settings[name], high=1)
        for name in ("variation_size", "rim_width", "wobble_size", "grain_size"):
            check_number(name, settings[name], open_low=True)
        for name in ("taper", "rim", "wobble", "granulation"):
            check_number(name, settings[name])

        args["lines"] = lines = as_lines(args["lines"])
        n = len(lines)
        paths, owners = _paths(lines)
        # Each path takes its line's colour, opacity and width; with no
        # paths, none is checked.
        colours, alphas, widths, values = [], [], [], args.get("array")
        if owners:
            colours, alphas, shown, values = self._mapped(
                args, args["color"], args["opacity"], n, "line"
            )
            widths = _per_shape(args["width"], n, "width")
            if shown is not None:
                painted = shown[owners]
                paths = paths[painted]
                owners = [i for i, p in zip(owners, painted, strict=True) if p]
        colours = [colours[i] for i in owners]
        alphas = [alphas[i] for i in owners]
        widths = [widths[i] for i in owners]
        for w in widths:
            check_number("width", w, open_low=True)
        return {
            **self._mapped_state(values, args["opacity"]),
            "_settings": settings,
            "_widths": [float(w) for w in widths],
            **_page_state(args, paths, colours, alphas),
        }

    def _legend_key(self, width: float, height: float) -> Brush:
        """Return a key for a legend box ``width`` by ``height`` mm: a short
        stroke across it, with a taper short enough for the key."""
        settings = {**self._settings, "taper": min(self._settings["taper"], 1)}
        return Brush(
            np.array([[0.1 * width, height / 2], [0.9 * width, height / 2]]),
            self._colours[0],
            self._alphas[0],
            width=self._widths[0],
            monochrome=self._monochrome,
            dpi=self._dpi,
            max_cells=self._max_cells,
            seed=self._seed,
            **settings,
        )

    def _images(self, panel_mm, shapes, mask, dpi=None):
        s = self._settings
        dpi = self._grid_dpi() if dpi is None else dpi
        cell = MM_PER_INCH / capped_dpi(panel_mm, dpi, self._max_cells)
        # Scales such as log can send points out of the plane: drop them. A
        # transform can cut a line in parts, as Cartopy's at a map's edge.
        paths = [
            [shapely.get_coordinates(part) for part in shapely.get_parts(line)]
            for line in shapes
        ]
        paths = [[p[np.isfinite(p).all(axis=1)] for p in parts] for parts in paths]
        paths = [[p for p in parts if len(p) >= 2] for parts in paths]
        keep = [i for i, parts in enumerate(paths) if parts]
        # Strokes are computed on grids around them: cut away what lies so far
        # off the panel that none of it shows, which zooming in can make huge.
        reach = (
            s["taper"]
            + max(self._widths, default=0) * (1 + s["width_variation"])
            + s["wobble"]
            + s["rim_width"]
            + 1
        )
        room = (-reach, -reach, panel_mm[0] + reach, panel_mm[1] + reach)
        pieces = []
        for i, k in enumerate(keep, start=1):
            for path in paths[k]:
                pieces += [(i, k, piece) for piece in _within(path, room)]
        images = []
        for i, k, path in pieces:
            stroke = brush_alpha(
                path / cell,
                self._widths[k] / cell,
                alpha=self._alphas[k],
                width_variation=s["width_variation"],
                variation_size=s["variation_size"] / cell,
                taper=s["taper"] / cell,
                pigment_variation=s["pigment_variation"],
                dry_brush=s["dry_brush"],
                streak_length=12 / cell,
                streak_width=0.16 / cell,
                rim=s["rim"],
                rim_width=s["rim_width"] / cell,
                wobble=s["wobble"] / cell,
                wobble_size=s["wobble_size"] / cell,
                granulation=s["granulation"],
                grain_size=s["grain_size"] / cell,
                seed=unit_seed(self._seed, i),
            )
            if stroke is None:
                continue
            rows, cols = stroke.alpha.shape
            frame = Frame(
                cell=cell,
                rows=rows,
                cols=cols,
                xmin=stroke.xmin * cell,
                xmax=stroke.xmin * cell + cols * cell,
                ymin=stroke.ymin * cell,
                ymax=stroke.ymin * cell + rows * cell,
            )
            colour = self._colour(self._colours[k])
            images.append((colour_raster(stroke.alpha, colour), frame))
        return images


class Painted(Container):
    """A painted artist, as Matplotlib's legends look for it.

    Legends only find lines, patches and collections among the axes'
    children, and the axes' containers; this puts a painted artist among
    the containers. Its label is the artist's, so that ``label=`` and
    ``set_label()`` on the artist name its key, unless it is given one. A
    key may also be one shape's, in that shape's colour and opacity, as
    each of several areas painted together has its own.
    """

    def __new__(cls, artist: _PageArtist, **kwargs) -> Painted:
        return super().__new__(cls, [artist])

    def __init__(self, artist: _PageArtist, *, label=None, shape=None) -> None:
        super().__init__([artist], label=label)
        self._own_label = label is not None
        self._axes = artist.axes
        self._shape = shape

    def __getnewargs__(self):
        # Containers are tuples: unpickling and copying make them anew.
        return (self.artist,)

    @property
    def artist(self) -> _PageArtist:
        """The artist the key is drawn for."""
        return self[0]

    @property
    def key_style(self) -> dict:
        """The colour and opacity of the key's shape, as the artist paints
        it now; none for the artist's own key."""
        if self._shape is None:
            return {}
        colour, alpha = self.artist._keys[self._shape]
        return {"color": colour, "opacity": alpha}

    def get_label(self) -> str | None:
        """Return the label, or a hidden one once the artist has left the axes."""
        if self.artist.axes is None or self.artist.axes is not self._axes:
            return "_removed"
        if self._own_label:
            return super().get_label()
        return cast("str | None", self.artist.get_label())


@runtime_checkable
class _Bounded(Protocol):
    """An artist with data limits, as Matplotlib's collections have."""

    def get_transform(self) -> Transform: ...

    def get_datalim(self, transData=None) -> Bbox: ...  # noqa: N803 (Matplotlib's name)


def fit_limits(ax, artist: _Bounded, *, autoscale: bool = True) -> None:
    """Fit the limits of ``ax`` to ``artist``, which is on it, as Matplotlib
    fits them to a patch: only along the axes its transform leads to data
    coordinates on.

    The limits are autoscaled when next needed, as for Matplotlib's
    artists, or with ``autoscale=False`` only when asked. Paint that
    reaches past its shapes, such as a wash, is given room then: see
    :func:`make_room`.
    """
    transform = artist.get_transform()
    update_x, update_y = transform.contains_branch_separately(ax.transData)
    if ax.name != "rectilinear":
        # As Matplotlib's axvspan and axhspan on polar axes.
        update_x = update_x and transform != ax.get_yaxis_transform()
        update_y = update_y and transform != ax.get_xaxis_transform()
    if not (update_x or update_y):
        return
    limits = artist.get_datalim(ax.transData)
    if np.isfinite(limits.bounds).all():
        points = limits.get_points()
        # The least positive coordinates too, for log scales, as Matplotlib
        # adds a collection's; along an axis with none, the least.
        least = np.where(np.isfinite(limits.minpos), limits.minpos, points[0])
        ax.update_datalim(
            np.vstack([points, least]), updatex=update_x, updatey=update_y
        )
        # Paint may reach past its shapes, now or once it is changed.
        if isinstance(artist, _PageArtist) and artist._reaches:
            artist._fitted = (limits.frozen(), (update_x, update_y))
            _watch(ax)
        if autoscale:
            ax.autoscale(enable=None)


def relim(ax: Axes, visible_only: bool = False) -> None:
    """Recompute the data limits of ``ax`` from its artists, as
    :meth:`matplotlib.axes.Axes.relim` does, counting aquarelle's layers,
    which ``ax.relim()`` leaves out.

    Changing what a layer paints, as with ``set_shapes()``, leaves the
    limits alone, as changing a Matplotlib artist's data does. Call this,
    then ``ax.autoscale_view()``, to fit them to the layers again. A wash
    is given room for its reach anew.

    :param visible_only: count only visible artists
    """
    check_axes(ax, "relim")
    ax.relim(visible_only=visible_only)
    for artist in ax.artists:
        if isinstance(artist, _PageArtist):
            artist._fitted = None
    for artist in ax.artists:
        counted = artist.get_visible() or not visible_only
        if isinstance(artist, Settable) and isinstance(artist, _Bounded) and counted:
            fit_limits(ax, artist, autoscale=False)


_Layer = TypeVar("_Layer", bound="_PageArtist")


#: Axes whose limits make room for paint when they are autoscaled, and the
#: callbacks that do so.
_WATCHED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
#: Axes being given room now.
_FITTING: set[int] = set()
#: For each axis of the axes whose data limits grew to make room, the limits
#: before, until the axes are next drawn.
_OUTGROWN: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _watch(ax) -> None:
    """Give paint on ``ax`` room each time its limits are autoscaled."""
    # Clearing the axes, or unpickling them, makes new callbacks.
    if _WATCHED.get(ax) is not ax.callbacks:
        for name in "xy":
            ax.callbacks.connect(
                f"{name}lim_changed", functools.partial(make_room, name)
            )
        _WATCHED[ax] = ax.callbacks


def _box_mm(ax) -> tuple[float, float]:
    """Return the size in mm of the box ``ax`` is laid out in, before an
    aspect shrinks it."""
    figure = ax.get_figure(root=False)
    box = ax.get_position(original=True)
    if ax.get_box_aspect() is not None:
        fig_aspect = figure.bbox.height / figure.bbox.width
        box = box.shrunk_to_aspect(ax.get_box_aspect(), box, fig_aspect)
    box = box.transformed(figure.transSubfigure)
    per_mm = figure.dpi / MM_PER_INCH
    return box.width / per_mm, box.height / per_mm


def _data_interval(ax, i: int) -> tuple[float, float] | None:
    """Return the data limits along axis ``i`` of ``ax`` and the axes it
    shares that axis with, as Matplotlib autoscales them."""
    shared = (ax.get_shared_x_axes(), ax.get_shared_y_axes())[i].get_siblings(ax)
    ends = [
        v
        for other in shared
        for v in (other.dataLim.intervalx, other.dataLim.intervaly)[i]
        if np.isfinite(v)
    ]
    return (min(ends), max(ends)) if ends else None


def _is_autoscaled(ax, i: int, data: tuple[float, float] | None = None) -> bool:
    """Return whether the view along axis ``i`` is what Matplotlib's
    autoscaling gives: so not limits set some other way, such as by the
    user or by ``adjustable="datalim"``. With ``data``, what it gives for
    those data limits."""
    if not (ax.get_autoscalex_on(), ax.get_autoscaley_on())[i]:
        return False
    if data is None:
        data = _data_interval(ax, i)
    if data is None:
        return False
    axis, margin = (ax.xaxis, ax.yaxis)[i], ax.margins()[i]
    locator, scale = axis.get_major_locator(), axis.get_transform()
    lo, hi = locator.nonsingular(*data)
    # Margins stop at the nearest sticky edge outside the data, if any.
    stickies = []
    if ax.use_sticky_edges and margin:
        shared = (ax.get_shared_x_axes(), ax.get_shared_y_axes())[i].get_siblings(ax)
        stickies = [
            v
            for other in shared
            for artist in other.get_children()
            for v in (artist.sticky_edges.x, artist.sticky_edges.y)[i]
        ]
        if axis.get_scale() == "log":
            stickies = [v for v in stickies if v > 0]
    tol = 1e-5 * max(abs(lo), abs(hi), abs(hi - lo))
    low = max((v for v in stickies if v < lo + tol), default=-np.inf)
    high = min((v for v in stickies if v > hi - tol), default=np.inf)
    lo, hi = axis.limit_range_for_scale(lo, hi)
    t0, t1 = scale.transform([lo, hi])
    delta = (t1 - t0) * margin
    lo, hi = scale.inverted().transform([t0 - delta, t1 + delta])
    want = scale.transform(locator.view_limits(max(lo, low), min(hi, high)))
    got = scale.transform(sorted(axis.get_view_interval()))
    return bool(np.allclose(got, want, rtol=0, atol=1e-6 * abs(want[1] - want[0])))


def make_room(axis: str, ax) -> None:
    """Grow the data limits of ``ax`` to make room on the page for paint
    that reaches past its shapes, as a wash does.

    Called when the limits along ``axis`` change; acts only if Matplotlib's
    autoscaling set them. Each axis the paint was fitted to and that is
    autoscaled gets room for the paint's reach, in mm, at the scale the
    limits, margins, aspect and size of the axes give, the room included.
    The data limits only grow, so the room outlasts later layers.
    """
    if id(ax) in _FITTING:
        return
    _FITTING.add(id(ax))
    try:
        _make_room(ax, "xy".index(axis))
    finally:
        _FITTING.discard(id(ax))


@dataclass
class _Along:
    """What sets the room along one axis, in the scale's coordinates."""

    #: The axis' scale, such as log.
    scale: Transform
    #: Matplotlib's margin.
    margin: float
    #: The data limits, if the view is autoscaled.
    data: tuple[float, float] | None
    #: The view's span, if it is not.
    span: float
    #: The extents of paint that wants room, and its reach in mm.
    extents: list[tuple[float, float, float]]

    def padded(self, per_mm: float) -> list[tuple[float, float]]:
        """Return the extents with the reach at ``per_mm`` units to the mm,
        at most the extents' span past them: a box too small for the reach
        keeps the shapes in view."""
        span = max(b for _, b, _ in self.extents) - min(a for a, _, _ in self.extents)
        pads = [min(r * per_mm, span) for *_, r in self.extents]
        return [(a - p, b + p) for (a, b, _), p in zip(self.extents, pads, strict=True)]

    def view(self, per_mm: float) -> float:
        """Return the span of the view autoscaling gives, with the room."""
        if self.data is None:
            return self.span
        ends = (
            [*self.data, *np.ravel(self.padded(per_mm))] if self.extents else self.data
        )
        return (max(ends) - min(ends)) * (1 + 2 * self.margin)


def _along(ax, i: int, paint: list[_PageArtist]) -> _Along:
    """Return what sets the room along axis ``i`` of ``ax`` for ``paint``."""
    scale = (ax.xaxis, ax.yaxis)[i].get_transform()
    along = _Along(scale, ax.margins()[i], None, 0.0, [])
    data = None
    if (ax.get_autoscalex_on(), ax.get_autoscaley_on())[i]:
        data = _data_interval(ax, i)
    if data is not None:
        data = tuple(scale.transform(data))
    if data is None or not np.isfinite(data).all():
        view = scale.transform(sorted((ax.get_xlim(), ax.get_ylim())[i]))
        along.span = abs(view[1] - view[0])
        return along
    along.data = data
    own = (ax.dataLim.intervalx, ax.dataLim.intervaly)[i]
    for artist in paint:
        if artist._fitted is None:
            continue
        bounds, fitted = artist._fitted
        lo, hi = (bounds.intervalx, bounds.intervaly)[i]
        # Paint left out of the data limits, as by relim(), gets no room.
        if fitted[i] and own[0] <= lo and hi <= own[1]:
            ends = scale.transform([lo, hi])
            if np.isfinite(ends).all():
                along.extents.append((*ends, artist._reach()))
    return along


def _units_per_mm(
    alongs: list[_Along], box: tuple[float, float], aspect
) -> list[float]:
    """Return the units per mm along each axis, with the room. Room widens
    the limits, which shrinks the scale, which wants more room: iterate to
    where they agree."""
    per_mm = [0.0, 0.0]
    for _ in range(200):
        spans = [along.view(u) for along, u in zip(alongs, per_mm, strict=True)]
        if aspect == "auto":
            new = [spans[0] / box[0], spans[1] / box[1]]
        else:
            # A unit of y is ``aspect`` times as long as one of x on the page.
            x = max(spans[0] / box[0], aspect * spans[1] / box[1])
            new = [x, x / aspect]
        if np.allclose(new, per_mm, rtol=1e-12, atol=0):
            return new
        per_mm = new
    return per_mm


def _make_room(ax, changed: int) -> None:
    if not ax.transData.is_separable or hasattr(ax, "zaxis"):
        return
    paint = [
        a
        for a in ax.artists
        if isinstance(a, _PageArtist) and a._fitted is not None and a._reach() > 0
    ]
    if not paint:
        return
    if not _is_autoscaled(ax, changed):
        # ax.autoscale_view() works out the limits of the first axis, then
        # brings the view up to date, which may make room, then sets them:
        # limits for the data limits before the room. Ask for them again.
        before = _OUTGROWN.get(ax, {}).pop(changed, None)
        if before is not None and _is_autoscaled(ax, changed, before):
            del _OUTGROWN[ax]
            ax.autoscale(axis="xy"[changed])
        return
    box = _box_mm(ax)
    alongs = [_along(ax, i, paint) for i in (0, 1)]
    if not (min(box) > 0 and any(along.extents for along in alongs)):
        return
    per_mm = _units_per_mm(alongs, box, ax.get_aspect())
    points = np.array(paint[0]._fitted[0].get_points())
    grow = [False, False]
    for i, along in enumerate(alongs):
        if along.extents:
            ends = np.asarray(along.padded(per_mm[i]), dtype=float).ravel()
            lo, hi = along.scale.inverted().transform([ends.min(), ends.max()])
            own = (ax.dataLim.intervalx, ax.dataLim.intervaly)[i]
            points[:, i] = lo, hi
            tolerance = 1e-9 * abs(hi - lo)
            grow[i] = bool(lo < own[0] - tolerance or hi > own[1] + tolerance)
    if any(grow):
        outgrown = _OUTGROWN.setdefault(ax, {})
        for i in (0, 1):
            if grow[i]:
                outgrown[i] = _data_interval(ax, i)
        ax.update_datalim(points, updatex=grow[0], updatey=grow[1])
        ax.autoscale(enable=None)


def check_axes(ax, function: str) -> None:
    """Refuse ``ax`` if it is not a Matplotlib Axes."""
    if not isinstance(ax, Axes):
        msg = (
            f"{function}() takes the axes first: ax must be a Matplotlib Axes, "
            f"such as one from plt.subplots(), not {type(ax).__name__}"
        )
        raise TypeError(msg)


def drawn_axes(artist: Artist) -> Axes:
    """Return the axes ``artist`` is drawn in."""
    if artist.axes is None:
        msg = f"{type(artist).__name__} is drawn only in an axes"
        raise ValueError(msg)
    # Matplotlib's stub gives _AxesBase, which only Axes subclasses.
    return cast("Axes", artist.axes)


def _add(ax, artist: _Layer, keys: list[Painted] | None = None) -> _Layer:
    """Add ``artist`` to ``ax``, with a legend entry, or the entries ``keys``."""
    ax.add_artist(artist)
    if keys is None:
        keys = [Painted(artist)]
    else:
        for key in keys:
            key._axes = ax
    ax.containers.extend(keys)
    fit_limits(ax, artist)
    return artist


# Matplotlib has no public way to take the next colour of an axes' cycle.
# Its own fill(), hist() and stackplot() use these two private cycles, as
# seaborn does: so that aquarelle's layers and Matplotlib's take turns.
def _next_fill_colour(ax, color):
    """``color``, or the next of the axes' colours, as Matplotlib's fills
    take it."""
    return ax._get_patches_for_fill.get_next_color() if color is None else color


def _next_line_colour(ax, color):
    """``color``, or the next of the axes' colours, as Matplotlib's lines
    take it."""
    return ax._get_lines.get_next_color() if color is None else color


def colour_mapping(c, color, frame, *, cmap, norm, vmin, vmax) -> dict:
    """Return the properties that colour a layer from the values ``c``, an
    array or a column of ``frame``, as Matplotlib's ``scatter()`` takes
    ``c``, ``cmap``, ``norm``, ``vmin`` and ``vmax``; none without ``c``."""
    given = {
        name: value
        for name, value in (
            ("cmap", cmap),
            ("norm", norm),
            ("vmin", vmin),
            ("vmax", vmax),
        )
        if value is not None
    }
    if c is None:
        if given:
            names = ", ".join(given)
            warnings.warn(
                f"no values to map to colours were given as c, so {names} "
                f"{'is' if len(given) == 1 else 'are'} ignored",
                stacklevel=3,
            )
        return {}
    if color is not None:
        msg = "give c, values mapped to colours, or color, not both"
        raise ValueError(msg)
    if isinstance(norm, Normalize) and (vmin is not None or vmax is not None):
        msg = "give vmin and vmax to the norm, not as well as it"
        raise ValueError(msg)
    if isinstance(c, str) and frame is None:
        msg = f"c {c!r} names a column, but there is no data"
        raise ValueError(msg)
    props = {name: given[name] for name in ("norm", "cmap") if name in given}
    props["array"] = c if isinstance(c, np.ma.MaskedArray) else column(c, frame, "c")
    if vmin is not None or vmax is not None:
        props["clim"] = (vmin, vmax)
    return props


def fill(
    ax: Axes,
    shapes: Shapes,
    color: Colors | None = None,
    opacity: Opacities = 0.5,
    *,
    c: Values | None = None,
    cmap: Colormapping | None = None,
    norm: Norming | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    **kwargs,
) -> Paint:
    """Paint polygons on ``ax`` in watercolour, and fit the axes' limits to them.

    :param shapes: polygons: shapely geometries, a GeoSeries or a
        GeoDataFrame
    :param color: one colour, or one per shape; the axes' next colour by
        default, as :meth:`matplotlib.axes.Axes.fill` takes it
    :param opacity: typical opacity, one value or one per shape
    :param c: values to colour the shapes by, in place of ``color``: one
        number per shape, or the name of a column of ``shapes``. ``cmap``
        and ``norm`` map them to colours, as for
        :meth:`matplotlib.axes.Axes.scatter`, and ``fig.colorbar()`` takes
        the layer and shows the colours at the shapes' typical opacity, the
        median of ``opacity``. Shapes with a missing value are not painted,
        unless the colormap has a colour for them
        (``cmap.with_extremes(bad=...)``)
    :param cmap: the colormap, or its name; ``rcParams["image.cmap"]`` by
        default
    :param norm: the norm that scales the values to the colormap, or the
        name of a scale, such as ``"log"``
    :param vmin, vmax: the values at the ends of the colormap; the least
        and greatest of ``c`` by default
    :param kwargs: the arguments of :class:`Paint`
    """
    check_axes(ax, "fill")
    props = colour_mapping(c, color, shapes, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax)
    if not props:
        props["color"] = _next_fill_colour(ax, color)
    return _add(ax, Paint(shapes, opacity=opacity, **kwargs, **props))


def wash(
    ax: Axes,
    shapes: Shapes,
    color: Colors = "#4E9DB5",
    opacity: Opacities = 0.75,
    **kwargs,
) -> Wash:
    """Paint washes around polygons on ``ax``, and fit the axes' limits to
    them, with room for the wash.

    When Matplotlib autoscales the limits, they reach far enough past the
    shapes for an outward wash to fit on the page, at the size and aspect
    the axes have then; margins are added beyond that. Limits you set
    yourself are kept, and cut the wash at the axes' edge.

    Takes the arguments of :class:`Wash`.
    """
    check_axes(ax, "wash")
    return _add(ax, Wash(shapes, color, opacity, **kwargs))


def brush(
    ax: Axes,
    lines: Lines,
    color: Colors | None = None,
    opacity: Opacities = 0.7,
    *,
    c: Values | None = None,
    cmap: Colormapping | None = None,
    norm: Norming | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    **kwargs,
) -> Brush:
    """Paint lines on ``ax`` as brush strokes, and fit the axes' limits to them.

    :param lines: lines: LineStrings or MultiLineStrings, ``(n, 2)`` arrays,
        a sequence of them, a GeoSeries or a GeoDataFrame
    :param color: one colour, or one per line; the axes' next colour by
        default, as :meth:`matplotlib.axes.Axes.plot` takes it
    :param opacity: typical opacity, one value or one per line
    :param c: values to colour the lines by, in place of ``color``: one
        number per line, or the name of a column of ``lines``; see
        :func:`fill`
    :param cmap: the colormap, or its name
    :param norm: the norm that scales the values to the colormap, or the
        name of a scale
    :param vmin, vmax: the values at the ends of the colormap
    :param kwargs: the arguments of :class:`Brush`
    """
    check_axes(ax, "brush")
    props = colour_mapping(c, color, lines, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax)
    if not props:
        props["color"] = _next_line_colour(ax, color)
    return _add(ax, Brush(lines, opacity=opacity, **kwargs, **props))
