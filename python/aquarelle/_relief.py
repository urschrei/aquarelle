"""Hachures for relief (ggwatercolor's ``geom-hachure.R`` and ``hachure-grob.R``).

Lines are traced when the figure is drawn, on a grid that covers the axes
with two cells for each gap between lines, so that their spacing is a
length on the page.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from matplotlib.artist import Artist, allow_rasterization
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex, to_rgba
from matplotlib.transforms import Bbox

from typing import Literal
from matplotlib.axes import Axes
from matplotlib.typing import ColorType
from aquarelle.typing import CRSLike, DataArrayLike, Shapes
from aquarelle import _threads
from aquarelle._artist import (
    as_shapes,
    check_axes,
    data_bounds,
    drawn_axes,
    fit_limits,
    placed,
    with_coordinates,
)
from aquarelle._colour import to_grey
from aquarelle._core import bilinear_resample
from aquarelle._hachure import (
    auto_exaggeration,
    check_heights,
    hachure_lines,
    light_weight,
    smooth_heights,
)
from aquarelle._paint import check_number, check_seed
from aquarelle._properties import Settable, arguments
from aquarelle._raster import MM_PER_INCH, Frame, rasterise

#: Points per mm: Matplotlib's line widths are in points.
_POINTS_PER_MM = 72 / MM_PER_INCH


@dataclass(frozen=True, eq=False)
class Elevation:
    """A grid of heights in metres.

    :param heights: a 2-D array whose first row is the north (top) edge; NaN
        marks unknown heights, such as the sea
    :param bounds: ``(xmin, ymin, xmax, ymax)``, the outer edges of the grid
    :param crs: the coordinate reference system of ``bounds``, as anything
        :meth:`pyproj.CRS.from_user_input` takes, or ``None`` if ``bounds``
        are in the coordinates the hachures' transform takes, the axes'
        data by default, and those are metres
    """

    heights: np.ndarray
    bounds: tuple[float, float, float, float]
    crs: object = None

    def __post_init__(self) -> None:
        heights = check_heights(self.heights)
        bounds = tuple(float(b) for b in self.bounds)
        if len(bounds) != 4 or not np.isfinite(bounds).all():
            msg = "bounds must be four finite numbers: xmin, ymin, xmax, ymax"
            raise ValueError(msg)
        if not (bounds[0] < bounds[2] and bounds[1] < bounds[3]):
            msg = "bounds must have xmin < xmax and ymin < ymax"
            raise ValueError(msg)
        object.__setattr__(self, "heights", heights)
        object.__setattr__(self, "bounds", bounds)

    @classmethod
    def from_xarray(cls, heights, *, x=None, y=None, crs=None) -> Elevation:
        """Return the heights of an xarray ``DataArray``, as opened with
        :func:`xarray.open_dataset` or made by hand.

        Its coordinates are the centres of the cells, evenly spaced, in
        either order. Unknown heights are NaN, masked, or equal to the
        ``_FillValue`` or ``missing_value`` in its attributes. aquarelle
        doesn't import xarray: anything with xarray's ``dims``, ``values``,
        ``coords`` and ``attrs`` will do.

        :param heights: the heights in metres, 2-D but for dimensions of
            length 1
        :param x: the name of the dimension along x; by default the one
            named ``x``, ``lon``, ``longitude`` or ``easting``, or with
            ``axis="X"`` in its attributes
        :param y: the name of the dimension along y, likewise ``y``,
            ``lat``, ``latitude`` or ``northing``, or ``axis="Y"``
        :param crs: the coordinate reference system of the coordinates. By
            default the one its CF grid mapping gives (the ``crs_wkt`` or
            ``spatial_ref`` of the coordinate its ``grid_mapping`` names,
            or of ``spatial_ref``), which needs ``decode_coords="all"`` in
            :func:`xarray.open_dataset`; or else WGS 84 (EPSG:4326) if the
            coordinates are longitude and latitude; or else ``None``
        """
        return from_xarray(heights, x, y, crs)


#: Common names of the dimensions along x and y.
_AXIS_NAMES = {
    "X": ("x", "lon", "longitude", "easting"),
    "Y": ("y", "lat", "latitude", "northing"),
}

#: The names, standard names and units of CF's longitude and latitude.
_LONLAT = {
    "X": (
        {"lon", "longitude"},
        {"degrees_east", "degree_east", "degrees_e", "degree_e", "degreese", "degreee"},
    ),
    "Y": (
        {"lat", "latitude"},
        {
            "degrees_north",
            "degree_north",
            "degrees_n",
            "degree_n",
            "degreesn",
            "degreen",
        },
    ),
}


def _coordinate_attrs(heights, name) -> dict:
    """Return the attributes of a coordinate of ``heights``, or none."""
    if name not in heights.coords:
        return {}
    return dict(getattr(heights.coords[name], "attrs", {}))


def _dimension(heights, name, axis: str) -> str:
    """Return the dimension of ``heights`` along ``axis``, ``"X"`` or ``"Y"``:
    ``name``, or else the one its name or ``axis`` attribute marks."""
    dims = list(heights.dims)
    if name is not None:
        if name not in dims:
            msg = f"{axis.lower()}={name!r} is not one of the dimensions {dims}"
            raise ValueError(msg)
        return name
    found = [
        d
        for d in dims
        if str(d).lower() in _AXIS_NAMES[axis]
        or _coordinate_attrs(heights, d).get("axis") == axis
    ]
    if len(found) != 1:
        msg = f"can't tell which of the dimensions {dims} lies along {axis.lower()}: name it as {axis.lower()}="
        raise ValueError(msg)
    return found[0]


def _edges(heights, dim) -> tuple[float, float, bool]:
    """Return the outer edges of cells centred on the coordinates along
    ``dim``, and whether those increase; refuse uneven spacing."""
    if dim not in heights.coords:
        msg = f"the dimension {dim!r} has no coordinates to place the cells by"
        raise ValueError(msg)
    raw = np.asarray(heights.coords[dim].values)
    centres = raw.astype(np.float64).reshape(-1)
    n = len(centres)
    if n < 2 or not np.isfinite(centres).all():
        msg = f"the coordinates along {dim!r} must be two or more finite numbers"
        raise ValueError(msg)
    step = (centres[-1] - centres[0]) / (n - 1)
    # Within a thousandth of a cell, or the rounding of the coordinates.
    eps = np.finfo(raw.dtype).eps if raw.dtype.kind == "f" else 0.0
    tolerance = 1e-3 * abs(step) + 4 * eps * np.abs(centres).max()
    regular = centres[0] + step * np.arange(n)
    if step == 0 or np.abs(centres - regular).max() > tolerance:
        msg = f"the coordinates along {dim!r} must be evenly spaced: aquarelle doesn't resample uneven grids"
        raise ValueError(msg)
    lo, hi = sorted((centres[0], centres[-1]))
    return lo - abs(step) / 2, hi + abs(step) / 2, bool(step > 0)


def _is_lonlat(heights, dim, axis: str) -> bool:
    """Whether the coordinates along ``dim`` are CF's longitude (``axis``
    ``"X"``) or latitude (``"Y"``)."""
    names, units = _LONLAT[axis]
    attrs = _coordinate_attrs(heights, dim)
    return (
        str(dim).lower() in names
        or str(attrs.get("standard_name", "")).lower() in names
        or str(attrs.get("units", "")).lower() in units
    )


def _xarray_crs(heights, x: str, y: str):
    """Return the coordinate reference system of ``heights``' CF grid
    mapping, or WGS 84 for longitude and latitude, or ``None``."""
    named = heights.attrs.get("grid_mapping") or getattr(heights, "encoding", {}).get(
        "grid_mapping"
    )
    # CF also writes "name: coordinates ...".
    name = str(named).split()[0].rstrip(":") if named else None
    if name is not None and name not in heights.coords:
        msg = (
            f"the heights' grid mapping {name!r} is not among their coordinates: "
            "open them with xarray.open_dataset(..., decode_coords='all'), or give crs="
        )
        raise ValueError(msg)
    for candidate in (name, "spatial_ref"):
        attrs = _coordinate_attrs(heights, candidate) if candidate else {}
        for key in ("crs_wkt", "spatial_ref"):
            if attrs.get(key):
                return str(attrs[key])
        if attrs.get("grid_mapping_name"):
            return _pyproj().CRS.from_cf(attrs)
    if _is_lonlat(heights, x, "X") and _is_lonlat(heights, y, "Y"):
        return "EPSG:4326"
    return None


def as_elevation(value, name: str = "elevation") -> Elevation:
    """Return ``value``, an :class:`Elevation` or an xarray ``DataArray``,
    as an :class:`Elevation`."""
    if isinstance(value, Elevation):
        return value
    if all(hasattr(value, a) for a in ("dims", "values", "coords", "attrs")):
        return from_xarray(value, None, None, None)
    msg = f"{name} must be an Elevation or an xarray DataArray, not {type(value).__name__}"
    raise TypeError(msg)


def from_xarray(heights, x, y, crs) -> Elevation:
    """Return an :class:`Elevation` from an xarray ``DataArray``; see
    :meth:`Elevation.from_xarray`."""
    if hasattr(heights, "data_vars"):
        msg = "heights must be one variable, such as ds['elevation'], not a Dataset"
        raise TypeError(msg)
    x, y = _dimension(heights, x, "X"), _dimension(heights, y, "Y")
    if x == y:
        msg = f"x and y must be different dimensions, not both {x!r}"
        raise ValueError(msg)
    dims = list(heights.dims)
    values = np.ma.asarray(heights.values)
    if values.ndim != len(dims) or values.size == 0:
        msg = "heights must have a value for each cell"
        raise ValueError(msg)
    others = [d for d in dims if d not in (x, y)]
    if any(values.shape[dims.index(d)] != 1 for d in others):
        msg = f"heights must be 2-D, not also along {others}: choose one with .sel() or .isel()"
        raise ValueError(msg)
    values = values[tuple(0 if d in others else slice(None) for d in dims)]
    if [d for d in dims if d not in others] != [y, x]:
        values = values.T
    attrs = dict(heights.attrs)
    if "scale_factor" in attrs or "add_offset" in attrs:
        msg = "heights are packed: open them with xarray's mask_and_scale=True, its default"
        raise ValueError(msg)
    missing = np.ma.getmaskarray(values).copy()
    raw = np.ma.getdata(values)
    for key in ("_FillValue", "missing_value"):
        if key in attrs:
            missing |= np.isin(raw, np.ravel(attrs[key]))
    z = raw.astype(np.float64)
    z[missing] = np.nan
    xmin, xmax, x_increases = _edges(heights, x)
    ymin, ymax, y_increases = _edges(heights, y)
    # The first row is the top, and the first column the left.
    if y_increases:
        z = z[::-1]
    if not x_increases:
        z = z[:, ::-1]
    if crs is None:
        crs = _xarray_crs(heights, x, y)
    return Elevation(z, (xmin, ymin, xmax, ymax), crs)


def sample_heights(elevation: Elevation, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return heights at a grid of points in the elevation's coordinates, as
    GDAL's warper resamples them bilinearly.

    ``x`` and ``y`` are 2-D, one point per cell of the target grid. Where
    the target's cells are larger than the elevation's, the kernel widens to
    cover them, so that heights are averaged and not picked. Unknown cells
    and cells beyond the edge drop out of the weights. A point in an unknown
    cell, or outside the bounds, is unknown.
    """
    z = elevation.heights
    rows, cols = z.shape
    xmin, ymin, xmax, ymax = elevation.bounds
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    # Positions in source cells; a cell's centre is at i + 0.5.
    px = (x - xmin) / ((xmax - xmin) / cols)
    py = (ymax - y) / ((ymax - ymin) / rows)
    out = bilinear_resample(
        np.ascontiguousarray(z),
        np.ascontiguousarray(px.ravel()),
        np.ascontiguousarray(py.ravel()),
        _kernel_scale(px),
        _kernel_scale(py),
        _threads.THREADS,
    )
    return out.reshape(px.shape)


def _kernel_scale(p: np.ndarray) -> float:
    """Return the kernel scale along one axis of the source: 1 where target
    cells span no more than a source cell, otherwise the reciprocal of their
    span.

    A cell spans its steps to its neighbours in both directions of the
    target grid, as its footprint does when the grids are not aligned. A
    grid with one row or column has no step across it.
    """
    span = 0.0
    if p.ndim == 2:
        for axis in (0, 1):
            if p.shape[axis] > 1:
                step = np.abs(np.diff(p, axis=axis))
                step = step[np.isfinite(step)]
                if len(step):
                    span += float(np.median(step))
    if span <= 1:
        return 1.0
    return max(1 / span, np.finfo(np.float64).tiny)


def _pyproj():
    """Import pyproj, which coordinate reference systems need."""
    try:
        import pyproj  # noqa: PLC0415 (an optional dependency)
    except ImportError as e:
        msg = "elevation in a coordinate reference system needs pyproj: install aquarelle[geo]"
        raise ImportError(msg) from e
    return pyproj


def _is_crs(value) -> bool:
    """Whether ``value`` is a :class:`pyproj.CRS`, as Cartopy's are."""
    try:
        import pyproj  # noqa: PLC0415 (an optional dependency)
    except ImportError:
        return False
    return isinstance(value, pyproj.CRS)


def axes_crs(ax, crs, transform):
    """Return the coordinate reference system of the coordinates
    ``transform`` takes on ``ax``, as :class:`Hachure` finds it: ``crs``;
    or else one given as ``transform``, as Cartopy's are; or else, with the
    axes' data transform, the projection of a Cartopy map; or ``None``."""
    if crs is not None:
        return crs
    if hasattr(transform, "_as_mpl_transform") and _is_crs(transform):
        return transform
    if transform is None or transform is ax.transData:
        projection = getattr(ax, "projection", None)
        if projection is not None and _is_crs(projection):
            return projection
    return None


def reprojection(source, target):
    """Return a pyproj transformer from ``source`` to ``target``, with x
    first; or ``None`` if either is ``None`` or they are the same."""
    if source is None or target is None:
        return None
    pyproj = _pyproj()
    source = pyproj.CRS.from_user_input(source)
    target = pyproj.CRS.from_user_input(target)
    if source == target:
        return None
    return pyproj.Transformer.from_crs(source, target, always_xy=True)


def ground_scale(crs, x: tuple[float, float], y: float, span_mm: float) -> float:
    """Return the metres of ground in one mm of the page, between points
    ``(x[0], y)`` and ``(x[1], y)`` that lie ``span_mm`` apart on the page.

    With no ``crs``, coordinates are metres; otherwise the distance is
    measured on the WGS 84 ellipsoid.
    """
    if crs is None:
        return abs(x[1] - x[0]) / span_mm
    pyproj = _pyproj()
    to_lonlat = pyproj.Transformer.from_crs(
        pyproj.CRS.from_user_input(crs), "EPSG:4326", always_xy=True
    )
    lon, lat = to_lonlat.transform(np.asarray(x, dtype=float), np.array([y, y]))
    _, _, metres = pyproj.Geod(ellps="WGS84").inv(lon[0], lat[0], lon[1], lat[1])
    return float(metres) / span_mm


def covered_cells(shape: tuple[int, int], shapes: np.ndarray) -> np.ndarray:
    """Mark the cells of a grid covering the unit square that ``shapes``,
    in that square's coordinates, cover."""
    rows, cols = shape
    frame = Frame(cell=1, rows=rows, cols=cols, xmin=0, xmax=cols, ymin=0, ymax=rows)
    scale = np.array([cols, rows], dtype=np.float64)
    return rasterise(shapely.transform(shapes, lambda xy: xy * scale), frame)


@dataclass(frozen=True)
class Strokes:
    """Segments in the axes' unit square, ``(n, 2, 2)``, and their widths in
    points."""

    segments: np.ndarray
    widths: np.ndarray


def hachure_strokes(heights: np.ndarray, cell: float, scale: float, s: dict) -> Strokes:
    """Trace hachures on ``heights``, a grid of cells ``cell`` mm wide that
    covers the axes, where one mm is ``scale`` metres of ground."""
    cell_size = cell * scale
    exaggeration = s["exaggeration"]
    if exaggeration == "auto":
        exaggeration = auto_exaggeration(heights, cell_size, s["steep_slope"])
    with np.errstate(over="ignore"):
        heights = heights * exaggeration
    if np.isinf(heights).any():
        msg = f"heights times an exaggeration of {exaggeration:g} are too large"
        raise ValueError(msg)
    lines = hachure_lines(
        heights,
        cell_size,
        separation=2,
        min_slope=s["min_slope"],
        min_length=s["min_length"] / cell,
        seed=s["seed"],
    )
    rows, cols = heights.shape
    to_unit = np.array([1 / cols, 1 / rows])
    segments = np.stack(
        [
            np.column_stack([lines.x, lines.y]) * to_unit,
            np.column_stack([lines.xend, lines.yend]) * to_unit,
        ],
        axis=1,
    )
    light_lw, heavy_lw = s["linewidth"]
    weight = light_lw + (heavy_lw - light_lw) * np.minimum(
        lines.slope / s["steep_slope"], 1
    )
    if s["light"] is not None:
        # Lines on lit slopes stay visible at half the lightest width.
        weight = np.maximum(
            weight * light_weight(lines, s["light"], s["light_strength"]),
            light_lw / 2,
        )
    return Strokes(segments, weight * _POINTS_PER_MM)


class Hachure(Settable, Artist):
    """Hachures: fine lines down each slope, heavier where the ground is steeper.

    Lines are traced when the figure is drawn, so ``separation``,
    ``smoothing`` and ``min_length`` are millimetres on the page. Cells of
    unknown height get no lines: set the sea to NaN, or give the land as
    ``clip``.

    :param elevation: heights in metres: an :class:`Elevation`, or an
        xarray ``DataArray``, read as :meth:`Elevation.from_xarray` reads
        it; ``get_elevation()`` returns it as an :class:`Elevation`
    :param color: colour of the lines
    :param opacity: opacity of the lines
    :param crs: the coordinate reference system of the coordinates
        ``transform`` takes, which are the axes' data coordinates by
        default. If ``None``: a coordinate reference system given as
        ``transform``, as Cartopy's are; or else, with the default
        transform on a Cartopy map, the map's projection; or else the
        elevation's
    :param linewidth: the widths of the lightest and heaviest lines
    :param separation: distance between neighbouring lines
    :param min_slope: the gentlest slope that gets lines, in degrees
    :param steep_slope: the slope at which lines reach their full weight
    :param exaggeration: a number that multiplies the heights before the
        slopes are measured, or ``"auto"`` to bring the steepest ground in
        view to ``steep_slope``
    :param light: the compass bearing the light comes from, in degrees
        clockwise from the top of the axes, or ``None`` for light from above
    :param light_strength: how much the light changes the weight of the
        lines, from 0 to 1
    :param mask: polygons, in the coordinates ``transform`` takes, that get
        no lines
    :param clip: polygons outside which there are no lines
    :param smoothing: how much to smooth the ground before tracing
    :param min_length: the shortest line to keep
    :param monochrome: draw in the grey of the same lightness
    :param seed: an ``int`` that fixes the noise, between -(2**31 - 1) and
        2**31 - 1: the same seed paints the same layer, as it does in
        ggwatercolor; or ``None`` for a random one
    :param kwargs: :class:`~matplotlib.artist.Artist` properties, such as
        ``transform``, which places the grid of heights as Matplotlib's
        artists are placed: the axes' data transform by default
    """

    zorder = 1.5

    _settable = (
        "elevation",
        "color",
        "crs",
        "linewidth",
        "separation",
        "min_slope",
        "steep_slope",
        "exaggeration",
        "light",
        "light_strength",
        "mask",
        "clip",
        "smoothing",
        "min_length",
        "monochrome",
        "seed",
    )

    # Set by _check() from the arguments.
    _elevation: Elevation
    _crs: object
    _rgba: tuple[float, float, float, float]
    _mask: np.ndarray | None
    _clip: np.ndarray | None
    _settings: dict

    def __init__(
        self,
        elevation: Elevation | DataArrayLike,
        color: ColorType = "#7A4A2A",
        opacity: float = 0.85,
        *,
        crs: CRSLike = None,
        linewidth: tuple[float, float] = (0.09, 0.45),
        separation: float = 0.5,
        min_slope: float = 3,
        steep_slope: float = 35,
        exaggeration: float | Literal["auto"] = 1,
        light: float | None = None,
        light_strength: float = 0.6,
        mask: Shapes | None = None,
        clip: Shapes | None = None,
        smoothing: float = 0.4,
        min_length: float = 1,
        monochrome: bool = False,
        seed: int | None = None,
        **kwargs,
    ) -> None:
        args = arguments(locals())
        super().__init__()
        self._transform_crs = None
        self._cache: tuple[object, Strokes | None] = (None, None)
        self._apply(args)
        self.set(**kwargs)

    def _check(self, args: dict) -> dict:
        args["elevation"] = elevation = as_elevation(args["elevation"])
        alpha = args["opacity"]
        check_number("opacity", alpha, high=1)
        widths = np.asarray(args["linewidth"], dtype=np.float64)
        if widths.shape != (2,) or not np.isfinite(widths).all() or (widths < 0).any():
            msg = "linewidth must be two finite, non-negative numbers"
            raise ValueError(msg)
        check_number("separation", args["separation"], open_low=True)
        check_number("min_slope", args["min_slope"], high=90)
        check_number("steep_slope", args["steep_slope"], open_low=True, high=90)
        exaggeration, light = args["exaggeration"], args["light"]
        if isinstance(exaggeration, str):
            if exaggeration != "auto":
                msg = f'exaggeration must be a number or "auto", not {exaggeration!r}'
                raise ValueError(msg)
        else:
            check_number("exaggeration", exaggeration, open_low=True)
        if light is not None:
            check_number("light", light, low=-np.inf)
        check_number("light_strength", args["light_strength"], high=1)
        check_number("smoothing", args["smoothing"])
        check_number("min_length", args["min_length"])
        if args["crs"] is not None or elevation.crs is not None:
            # Fail here, not when the figure is drawn.
            _pyproj()
        colour = to_hex(args["color"])
        if args["monochrome"]:
            colour = to_grey([colour])[0]
        mask, clip = args["mask"], args["clip"]
        args["mask"] = mask = None if mask is None else as_shapes(mask)
        args["clip"] = clip = None if clip is None else as_shapes(clip)
        args["seed"] = seed = check_seed(args["seed"])
        return {
            "_elevation": elevation,
            "_crs": args["crs"],
            "_rgba": to_rgba(colour, alpha),
            "_mask": None if mask is None else _polygons(mask),
            "_clip": None if clip is None else _polygons(clip),
            "_settings": {
                "linewidth": tuple(sorted(float(w) for w in widths)),
                "separation": float(args["separation"]),
                "min_slope": float(args["min_slope"]),
                "steep_slope": float(args["steep_slope"]),
                "exaggeration": "auto"
                if isinstance(exaggeration, str)
                else float(exaggeration),
                "light": None if light is None else float(light),
                "light_strength": float(args["light_strength"]),
                "smoothing": float(args["smoothing"]),
                "min_length": float(args["min_length"]),
                "seed": seed,
            },
        }

    def _changed(self, changed: set[str]) -> None:
        # The lines' colour is drawn as it is; all else is traced anew.
        if changed != {"_rgba"}:
            self._cache = (None, None)

    @property
    def seed(self) -> int:
        """The seed that fixes where the lines start."""
        return self._settings["seed"]

    def set_opacity(self, opacity) -> None:
        """Set the lines' opacity.
        :meth:`~matplotlib.artist.Artist.set_alpha` overrides it, as it
        overrides the opacity of a Matplotlib collection's colours."""
        self._configure({"opacity": opacity})

    def get_opacity(self) -> float:
        """Return the lines' opacity."""
        return self._args["opacity"]

    def set_transform(self, t) -> None:
        """Set the transform; a coordinate reference system given as one,
        as Cartopy's are, is also the default ``crs``."""
        given = hasattr(t, "_as_mpl_transform") and _is_crs(t)
        self._transform_crs = t if given else None
        super().set_transform(t)

    def _data_crs(self):
        """Return the coordinate reference system of the coordinates the
        transform takes: ``crs``; or else one given as the transform; or
        else, with the axes' data transform, the projection of a Cartopy
        map; or ``None``."""
        if self._crs is not None:
            return self._crs
        if self._transform_crs is not None:
            return self._transform_crs
        ax = self.axes
        if ax is not None and self.get_transform() is ax.transData:
            projection = getattr(ax, "projection", None)
            if projection is not None and _is_crs(projection):
                return projection
        return None

    def _to_elevation(self):
        """Return a function from the transform's coordinates to the
        elevation's."""
        source, target = self._data_crs(), self._elevation.crs
        if source is None or target is None:
            return lambda x, y: (x, y)
        pyproj = _pyproj()
        source = pyproj.CRS.from_user_input(source)
        target = pyproj.CRS.from_user_input(target)
        if source == target:
            return lambda x, y: (x, y)
        return pyproj.Transformer.from_crs(source, target, always_xy=True).transform

    def get_datalim(self, transData=None) -> Bbox:  # noqa: N803 (Matplotlib's name)
        """Return the elevation's bounds in data coordinates, or a null box
        if the transform doesn't lead there, as for Matplotlib's
        collections."""
        bounds = self._elevation.bounds
        source, target = self._data_crs(), self._elevation.crs
        if source is not None and target is not None:
            pyproj = _pyproj()
            bounds = pyproj.Transformer.from_crs(
                pyproj.CRS.from_user_input(target),
                pyproj.CRS.from_user_input(source),
                always_xy=True,
            ).transform_bounds(*bounds)
        data = transData
        if data is None and self.axes is not None:
            data = self.axes.transData
        if data is None or not self.is_transform_set():
            return Bbox.from_extents(*bounds)
        box = np.array([shapely.box(*bounds)])
        return data_bounds(box, self.get_transform(), data)

    def _from_axes(self):
        """Return the transform from fractions of the axes to the
        coordinates the artist's transform takes."""
        return drawn_axes(self).transAxes + self.get_transform().inverted()

    def _grid(self, renderer) -> tuple[int, int, np.ndarray]:
        """Return the cells' rows and columns, and their centres in the
        transform's coordinates, one row of the grid after another from the
        top."""
        ax = drawn_axes(self)
        per_mm = renderer.points_to_pixels(72.0) / MM_PER_INCH
        # Two cells for each gap between lines.
        cell = self._settings["separation"] / 2
        # Matplotlib's sizes carry rounding error: 60 mm can come back as
        # 60.000000001, which would add a row.
        rows = max(2, int(np.ceil(np.round(ax.bbox.height / per_mm / cell, 9))))
        cols = max(2, int(np.ceil(np.round(ax.bbox.width / per_mm / cell, 9))))
        u, v = np.meshgrid(
            (np.arange(cols) + 0.5) / cols, 1 - (np.arange(rows) + 0.5) / rows
        )
        return (
            rows,
            cols,
            self._from_axes().transform(np.column_stack([u.ravel(), v.ravel()])),
        )

    def _cache_key(self, renderer, xy: np.ndarray) -> tuple:
        # The cells' places in the transform's coordinates follow every
        # change of limits, scale and transform, a swapped FuncScale's
        # included.
        ax = drawn_axes(self)
        return (
            renderer.points_to_pixels(72.0),
            tuple(ax.bbox.bounds),
            hash(np.ascontiguousarray(xy).tobytes()),
        )

    def _strokes(self, renderer, rows: int, cols: int, xy: np.ndarray) -> Strokes:
        ax = drawn_axes(self)
        s = self._settings
        per_mm = renderer.points_to_pixels(72.0) / MM_PER_INCH
        panel_mm = (ax.bbox.width / per_mm, ax.bbox.height / per_mm)
        cell = s["separation"] / 2
        ex, ey = self._to_elevation()(xy[:, 0], xy[:, 1])
        heights = sample_heights(
            self._elevation,
            np.reshape(ex, (rows, cols)),
            np.reshape(ey, (rows, cols)),
        )
        transform = self.get_transform()
        if self._mask is not None:
            mask = with_coordinates(*placed(self._mask, transform, ax))
            heights[covered_cells(heights.shape, mask)] = np.nan
        if self._clip is not None:
            clip = with_coordinates(*placed(self._clip, transform, ax))
            heights[~covered_cells(heights.shape, clip)] = np.nan
        heights = smooth_heights(heights, s["smoothing"] / cell)
        # The ground under one mm, measured across the middle of the axes.
        ends = self._from_axes().transform([[0.495, 0.5], [0.505, 0.5]])
        crs = self._data_crs()
        if crs is None:
            crs = self._elevation.crs
        scale = ground_scale(
            crs, (ends[0, 0], ends[1, 0]), ends[0, 1], panel_mm[0] / 100
        )
        return hachure_strokes(heights, cell, scale, s)

    @allow_rasterization
    def draw(self, renderer) -> None:
        """Trace the lines for the axes' current size, then draw them."""
        if not self.get_visible() or self.axes is None:
            return
        # Axes with no area have no room for lines.
        if not (self.axes.bbox.width > 0 and self.axes.bbox.height > 0):
            self.stale = False
            return
        rows, cols, xy = self._grid(renderer)
        key = self._cache_key(renderer, xy)
        strokes = self._cache[1]
        if self._cache[0] != key or strokes is None:
            strokes = self._strokes(renderer, rows, cols, xy)
            self._cache = (key, strokes)
        if len(strokes.segments):
            lines = LineCollection(
                list(strokes.segments),
                linewidths=strokes.widths,
                colors=[self._rgba],
                capstyle="round",
                transform=self.axes.transAxes,
            )
            lines.set_figure(self.figure)
            lines.set_clip_on(self.get_clip_on())
            lines.set_clip_box(self.get_clip_box())
            lines.set_clip_path(self.get_clip_path())
            if self.get_alpha() is not None:
                lines.set_alpha(self.get_alpha())
            lines.draw(renderer)
        self.stale = False


def _polygons(shapes) -> np.ndarray:
    shapes = as_shapes(shapes)
    keep = ~(shapely.is_missing(shapes) | shapely.is_empty(shapes))
    return shapes[keep]


def hachure(
    ax: Axes,
    elevation: Elevation | DataArrayLike,
    color: ColorType = "#7A4A2A",
    opacity: float = 0.85,
    **kwargs,
) -> Hachure:
    """Draw hachures on ``ax``, and fit the axes' limits to the elevation.

    Takes the arguments of :class:`Hachure`.
    """
    check_axes(ax, "hachure")
    artist = Hachure(elevation, color, opacity, **kwargs)
    ax.add_artist(artist)
    fit_limits(ax, artist)
    return artist
