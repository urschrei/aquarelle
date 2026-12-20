"""Charts in watercolour: bars, histograms, areas, contours, densities,
lines, dots and smooths.

Each function takes the axes first, as :func:`~aquarelle.fill` does, then
positions as arrays, Series, or column names of ``data`` (any data frame
narwhals reads, such as pandas or polars, or a dict). Categories and dates
go through Matplotlib's units, as they do for ``ax.bar()``.

Where Matplotlib has a function of the same name, a call means what it
means there, and the shapes are Matplotlib's own; densities are seaborn's.
What is the medium's own: lengths on the page are in mm, and paint has a
typical opacity rather than none.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import shapely
from matplotlib import cbook, rcParams
from matplotlib.colors import (
    BoundaryNorm,
    ListedColormap,
    is_color_like,
    to_hex,
    to_rgba,
)
from matplotlib.figure import Figure
from matplotlib.path import Path

from collections.abc import Callable, Sequence
from typing import Literal, TypeVar, cast
from matplotlib.axes import Axes
from matplotlib.ticker import Locator
from matplotlib.typing import ColorType
from numpy.typing import ArrayLike
from aquarelle.typing import (
    CRSLike,
    Colormapping,
    Colors,
    Data,
    Norming,
    Opacities,
    Orientation,
    Shapes,
    Values,
)
from aquarelle import _stats
from aquarelle._artist import (
    Brush,
    Paint,
    Painted,
    _add,
    _even_odd,
    _next_fill_colour,
    _next_line_colour,
    _per_shape,
    as_shapes,
    check_axes,
    colour_mapping,
    painted_shapes,
)
from aquarelle._colour import to_grey
from aquarelle._density import DensityPaint
from aquarelle._data import column, has_column, lengths, positions
from aquarelle._marks import POINT_SIZE, Dots, Smooth
from aquarelle._paint import check_number, check_seed
from aquarelle._properties import kept
from aquarelle._r import unit_seed
from aquarelle._relief import Elevation, axes_crs, reprojection
from aquarelle._shapes import shape_from_path

_Framed = TypeVar("_Framed", bound=Paint)

#: Steps along each side of a bar on axes whose straight lines curve, as
#: Matplotlib's bars have on polar axes.
_CURVED_STEPS = 100


def _xy(ax, x, y, data, *, names=("x", "y")) -> tuple[np.ndarray, np.ndarray]:
    """Return ``x`` and ``y`` as floats on ``ax``, checked to match."""
    x = positions(ax, column(x, data, names[0]), "x")
    y = positions(ax, column(y, data, names[1]), "y")
    if len(x) != len(y):
        msg = f"{names[0]} and {names[1]} must have the same length, not {len(x)} and {len(y)}"
        raise ValueError(msg)
    return x, y


def _ribbon(x, lo, hi, *, along: str = "x") -> shapely.Polygon:
    """Return the outline between ``lo`` and ``hi`` over ``x``, which is
    sorted; rows with a missing value are dropped."""
    keep = np.isfinite(x) & np.isfinite(lo) & np.isfinite(hi)
    x, lo, hi = x[keep], lo[keep], hi[keep]
    if len(x) < 2:
        return shapely.Polygon()
    ring = np.column_stack([np.r_[x, x[::-1]], np.r_[hi, lo[::-1]]])
    if along == "y":
        ring = ring[:, ::-1]
    return shapely.Polygon(ring)


def _on(ax, artist, axis: str, bases, keys=None):
    """Add ``artist`` to ``ax``, with no margin past ``bases`` on ``axis``,
    as Matplotlib's bars have."""
    getattr(artist.sticky_edges, axis).extend(
        float(b) for b in np.unique(bases) if np.isfinite(b)
    )
    return _add(ax, artist, keys)


def _broadcast(value, n: int, name: str) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    if value.size == 1:
        return np.full(n, float(value.reshape(-1)[0]))
    if value.shape != (n,):
        msg = f"{name} must be one value or {n}, not of shape {value.shape}"
        raise ValueError(msg)
    return value


def _from_data(value, data, name: str):
    """Return the column of ``data`` that ``value`` names, if it names one,
    as Matplotlib's ``data=`` does; otherwise ``value``."""
    if isinstance(value, str) and data is not None and has_column(data, value):
        return list(column(value, data, name))
    return value


def bar(
    ax: Axes,
    x: Values,
    height: Values,
    width: Values = 0.8,
    bottom: Values | None = None,
    *,
    align: Literal["center", "edge"] = "center",
    data: Data = None,
    color: Colors | None = None,
    opacity: Opacities = 0.5,
    **kwargs,
) -> Paint:
    """Paint vertical bars on ``ax``, as :meth:`matplotlib.axes.Axes.bar`.

    :param x: positions of the bars
    :param height: heights
    :param width: widths in data units, one value or one per bar
    :param bottom: where the bars start, one value or one per bar; 0 by
        default. To stack bars, start each at the top of those below.
    :param align: ``"center"`` to centre the bars on ``x``, or ``"edge"``
        to start them there (and end them there, with a negative width)
    :param data: a data frame whose columns the other arguments may name
    :param color: one colour, or one per bar, or a column of ``data``
        holding colours; the axes' next colour by default
    :param opacity: typical opacity, one value or one per bar, or a column of
        ``data``
    :param kwargs: the arguments of :class:`~aquarelle.Paint`, and
        ``label`` for a legend
    """
    check_axes(ax, "bar")
    return _bars(ax, x, height, data, width, bottom, align, color, opacity, "x", kwargs)


def barh(
    ax: Axes,
    y: Values,
    width: Values,
    height: Values = 0.8,
    left: Values | None = None,
    *,
    align: Literal["center", "edge"] = "center",
    data: Data = None,
    color: Colors | None = None,
    opacity: Opacities = 0.5,
    **kwargs,
) -> Paint:
    """Paint horizontal bars on ``ax``, as :meth:`matplotlib.axes.Axes.barh`;
    see :func:`bar`.

    :param y: positions of the bars
    :param width: lengths
    :param height: thicknesses in data units
    :param left: where the bars start; 0 by default
    """
    check_axes(ax, "barh")
    return _bars(ax, y, width, data, height, left, align, color, opacity, "y", kwargs)


def _boxes(lo, base, hi, end, along: str, steps: int) -> np.ndarray:
    """Return boxes from ``lo`` to ``hi`` along the positions and ``base``
    to ``end`` across, with ``steps`` points to a side."""
    x0, y0, x1, y1 = (lo, base, hi, end) if along == "x" else (base, lo, end, hi)
    if steps == 1:
        return shapely.box(x0, y0, x1, y1)
    t = np.linspace(0, 1, steps, endpoint=False)[None, :]
    x0, y0, x1, y1 = (v[:, None] for v in (x0, y0, x1, y1))
    ones = np.ones_like(t)
    xs = np.hstack([x0 + (x1 - x0) * t, x1 * ones, x1 - (x1 - x0) * t, x0 * ones])
    ys = np.hstack([y0 * ones, y0 + (y1 - y0) * t, y1 * ones, y1 - (y1 - y0) * t])
    ring = np.stack([xs, ys], axis=-1)
    return shapely.polygons(np.concatenate([ring, ring[:, :1]], axis=1))


def _bars(ax, at, length, data, thickness, base, align, color, alpha, along, kwargs):
    if align not in ("center", "edge"):
        msg = f"align must be 'center' or 'edge', not {align!r}"
        raise ValueError(msg)
    across = "y" if along == "x" else "x"
    raw_at = column(at, data, along)
    at = positions(ax, raw_at, along)
    n = len(at)
    raw_base = np.zeros(1) if base is None else column(base, data, "bottom")
    base = _broadcast(positions(ax, raw_base, across), n, "bottom")
    raw_length = column(length, data, "height" if along == "x" else "width")
    if len(raw_length) == 1:
        raw_length = np.repeat(raw_length, n)
    if len(raw_length) != n:
        msg = f"positions and lengths must have the same length, not {n} and {len(raw_length)}"
        raise ValueError(msg)
    length = lengths(ax, raw_length, raw_base, base, across)
    thickness = _broadcast(
        lengths(ax, column(thickness, data, "width"), raw_at, at, along), n, "width"
    )
    lo = at - thickness / 2 if align == "center" else at
    hi = lo + thickness
    end = base + length
    # Bars with a missing position or length are not drawn.
    good = np.isfinite(np.column_stack([lo, hi, base, end])).all(axis=1)
    boxes = np.full(n, shapely.Polygon(), dtype=object)
    steps = 1 if ax.transData.is_separable else _CURVED_STEPS
    boxes[good] = _boxes(lo[good], base[good], hi[good], end[good], along, steps)
    color = _next_fill_colour(ax, _from_data(color, data, "color"))
    alpha = _from_data(alpha, data, "opacity")
    return _on(ax, Paint(boxes, color, alpha, **kwargs), across, base)


#: Outlines are rounded to this share of their extent on each axis, so
#: that GEOS can make them valid robustly; far below a page's resolution.
_SNAP = 2.0**-40


def _rings(path: Path) -> list[np.ndarray]:
    """Return the sub-paths of a Matplotlib path, each begun by a MOVETO,
    with their closing vertices; those of fewer than four are left out."""
    rings = [np.asarray(path.vertices)]
    if path.codes is not None:
        starts = np.flatnonzero(path.codes == Path.MOVETO)
        rings = np.split(path.vertices, starts[starts > 0])
    return [ring for ring in rings if len(ring) >= 4]


def _polygons(geometry) -> list[shapely.Polygon]:
    """Return the polygons among the parts of ``geometry``, or of an array
    of geometries; lines and points are left out."""
    parts = shapely.get_parts(shapely.get_parts(geometry))
    return list(parts[shapely.get_type_id(parts) == shapely.GeometryType.POLYGON])


def _areas(paths: list[list[np.ndarray]]) -> list[shapely.MultiPolygon]:
    """Return the area of each path, given as its rings, as Matplotlib fills
    it, made valid.

    Matplotlib's outlines cross or touch themselves where an area falls to
    nothing. GEOS makes them valid, but not robustly where coordinates
    differ by many orders of magnitude, so they are first rounded to a fine
    grid over the extent of all the paths, each axis on its own scale; paths
    that share an edge still share it. A path of several rings, as a filled
    contour is, is filled by the even-odd rule: a ring inside an odd number
    of others is a hole. Matplotlib's contours and fills don't overlap
    themselves, so this is how Matplotlib fills them.
    """
    rings = [r for path in paths for r in path]
    if not rings:
        return [shapely.MultiPolygon() for _ in paths]
    points = np.concatenate(rings)
    lo, hi = points.min(axis=0), points.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    areas = []
    for path in paths:
        snapped = [
            shapely.Polygon(np.round((r - lo) / span / _SNAP) * _SNAP) for r in path
        ]
        # GEOS's linework method keeps every lobe; edges that collapse to
        # lines are left out.
        polygons = _polygons(shapely.make_valid(snapped))
        if len(path) > 1 and polygons:
            # The lobes' rings, nested by the even-odd rule. Rings that
            # touch along an edge are made valid again.
            nested = [
                shapely.get_coordinates(ring)
                for ring in shapely.get_rings(np.array(polygons, dtype=object))
            ]
            polygons = _even_odd(nested)
            area = shapely.MultiPolygon(polygons)
            if not area.is_valid:
                polygons = _polygons(shapely.make_valid(area, method="structure"))
        areas.append(
            shapely.transform(shapely.MultiPolygon(polygons), lambda v: v * span + lo)
        )
    return areas


def _matplotlibs(method: str, *args, **kwargs) -> list[shapely.MultiPolygon]:
    """Return the areas Matplotlib's ``Axes.<method>`` fills, one per
    collection it makes, in data coordinates.

    The shapes are Matplotlib's own: its handling of ``where``,
    ``interpolate``, ``step``, missing values and stacking.
    """
    scratch = Figure().add_subplot()
    result = getattr(scratch, method)(*args, **kwargs)
    collections = result if isinstance(result, list) else [result]
    areas = []
    for c in collections:
        parts = _areas([_rings(p) for p in c.get_paths()])
        areas.append(shapely.MultiPolygon([q for a in parts for q in a.geoms]))
    return areas


def _between(
    ax, t_axis, t, f1, f2, where, interpolate, step, data, color, alpha, kwargs
):
    f_axis = "y" if t_axis == "x" else "x"
    t = positions(ax, column(t, data, t_axis), t_axis)
    f1, f2 = (
        _broadcast(positions(ax, column(f, data, name), f_axis), len(t), name)
        for f, name in ((f1, f"{f_axis}1"), (f2, f"{f_axis}2"))
    )
    if where is not None:
        where = column(where, data, "where").astype(bool)
    method = "fill_between" if t_axis == "x" else "fill_betweenx"
    (area,) = _matplotlibs(
        method, t, f1, f2, where=where, interpolate=interpolate, step=step
    )
    color = _next_fill_colour(ax, color)
    return _add(ax, Paint([area], color, alpha, **kwargs))


def fill_between(
    ax: Axes,
    x: Values,
    y1: Values,
    y2: Values = 0,
    where: Values | None = None,
    interpolate: bool = False,
    step: Literal["pre", "post", "mid"] | None = None,
    *,
    data: Data = None,
    color: ColorType | None = None,
    opacity: float = 0.5,
    **kwargs,
) -> Paint:
    """Paint the area between ``y1`` and ``y2`` over ``x``, as
    :meth:`matplotlib.axes.Axes.fill_between`: missing values leave gaps.

    :param x, y1, y2: arrays, or column names of ``data``; ``y1`` and
        ``y2`` may be one value
    :param where: paint only where this is true
    :param interpolate: with ``where``, run the area to where ``y1`` and
        ``y2`` cross
    :param step: ``"pre"``, ``"post"`` or ``"mid"`` to paint steps
    :param color: the axes' next colour by default
    :param kwargs: the arguments of :class:`~aquarelle.Paint`
    """
    check_axes(ax, "fill_between")
    return _between(
        ax, "x", x, y1, y2, where, interpolate, step, data, color, opacity, kwargs
    )


def fill_betweenx(
    ax: Axes,
    y: Values,
    x1: Values,
    x2: Values = 0,
    where: Values | None = None,
    interpolate: bool = False,
    step: Literal["pre", "post", "mid"] | None = None,
    *,
    data: Data = None,
    color: ColorType | None = None,
    opacity: float = 0.5,
    **kwargs,
) -> Paint:
    """Paint the area between ``x1`` and ``x2`` over ``y``, as
    :meth:`matplotlib.axes.Axes.fill_betweenx`; see :func:`fill_between`."""
    check_axes(ax, "fill_betweenx")
    return _between(
        ax, "y", y, x1, x2, where, interpolate, step, data, color, opacity, kwargs
    )


def _one_or_each(values, n: int, name: str, each: str = "area") -> list:
    """Return one colour or opacity per area, from one or ``n`` of them."""
    single = isinstance(values, str) or np.ndim(values) == 0
    if not single and np.ndim(values) == 1 and len(values) in (3, 4):
        # An RGB(A) tuple is one colour.
        single = name == "colors" and not isinstance(values[0], str)
    values = [values] * n if single else list(values)
    if len(values) != n:
        msg = f"{name} must be one value or one per {each} ({n}), not {len(values)}"
        raise ValueError(msg)
    return values


def stackplot(
    ax: Axes,
    x: Values,
    *ys: Values,
    labels: Sequence[str] = (),
    colors: Sequence[ColorType] | None = None,
    baseline: Literal["zero", "sym", "wiggle", "weighted_wiggle"] = "zero",
    data: Data = None,
    opacity: Opacities = 0.5,
    **kwargs,
) -> Paint:
    """Paint areas stacked on each other over ``x``, as
    :meth:`matplotlib.axes.Axes.stackplot`: the first area at the bottom.

    :param ys: one series per area, or a 2-D array of them, one per row
    :param labels: a legend label per area, from the first
    :param colors: one colour, or one per area; the axes' next colours by
        default
    :param baseline: ``"zero"``, ``"sym"``, ``"wiggle"`` or
        ``"weighted_wiggle"``, as Matplotlib's
    :param opacity: typical opacity, one value or one per area
    :param kwargs: the arguments of :class:`~aquarelle.Paint`. The areas
        are painted together, area ``i`` (from 1) with
        ``unit_seed(seed, i)``.
    """
    check_axes(ax, "stackplot")
    x = positions(ax, column(x, data, "x"), "x")
    series = []
    for i, values in enumerate(ys):
        rows = np.asarray(values) if np.ndim(values) == 2 else [values]
        for row in rows:
            y = positions(ax, column(row, data, f"ys[{i}]"), "y")
            if len(y) != len(x):
                msg = f"each series must have the length of x, {len(x)}, not {len(y)}"
                raise ValueError(msg)
            series.append(y)
    k = len(series)
    if colors is None:
        colors = [_next_line_colour(ax, None) for _ in range(k)]
    colors = _one_or_each(colors, k, "colors")
    alphas = _one_or_each(opacity, k, "opacity")
    labels = [labels] if isinstance(labels, str) else list(labels)
    if len(labels) > k:
        msg = f"labels has {len(labels)} labels for {k} areas"
        raise ValueError(msg)
    shapes = _matplotlibs("stackplot", x, *series, baseline=baseline) if k else []
    painted = Paint(shapes, colors, alphas, **kwargs)
    keys = [Painted(painted, label=label, shape=i) for i, label in enumerate(labels)]
    return _on(ax, painted, "y", [0] if baseline == "zero" else [], keys)


def _wedge_colours(ax, colors, k: int) -> list:
    """Return a colour per wedge: the axes' next colours, one colour, or
    the colours given in turn, as Matplotlib's pie takes them."""
    if colors is None:
        return [_next_fill_colour(ax, None) for _ in range(k)]
    if is_color_like(colors):
        return [colors] * k
    colors = list(colors)
    if not colors:
        msg = "colors must be a colour or a sequence of them, not an empty sequence"
        raise ValueError(msg)
    return [colors[i % len(colors)] for i in range(k)]


def _gapped(wedge, gap: float) -> shapely.MultiPolygon:
    """Return a Matplotlib wedge as polygons, less ``gap / 2`` along each of
    its straight sides."""
    shape = shape_from_path(
        wedge.get_patch_transform().transform_path(wedge.get_path())
    )
    if gap == 0:
        return shape
    centre = np.asarray(wedge.center, dtype=np.float64)
    angles = np.radians([wedge.theta1, wedge.theta2])
    # Rays from the centre past the edge of the wedge.
    ends = centre + 2 * wedge.r * np.column_stack([np.cos(angles), np.sin(angles)])
    sides = [shapely.LineString([centre, end]) for end in ends]
    strips = shapely.buffer(sides, gap / 2, cap_style="flat")
    cut = shapely.difference(shape, shapely.union_all(strips))
    return shapely.MultiPolygon(_polygons(cut))


def pie(
    ax: Axes,
    x: Values,
    explode: Values | None = None,
    labels: Sequence[str] = (),
    colors: Colors | None = None,
    *,
    startangle: float = 0,
    radius: float = 1,
    counterclock: bool = True,
    width: float | None = None,
    gap: float = 0,
    center: tuple[float, float] = (0, 0),
    frame: bool = False,
    normalize: bool = True,
    data: Data = None,
    opacity: Opacities = 0.5,
    wobble: float = 0.1,
    wobble_size: float = 0.625,
    **kwargs,
) -> Paint:
    """Paint a pie chart on ``ax``, as :meth:`matplotlib.axes.Axes.pie`:
    each wedge takes ``x / sum(x)`` of the circle, anticlockwise from the
    x-axis by default.

    :param x: the wedges' sizes, or a column of ``data``
    :param explode: for each wedge, the share of the radius to move it out
        from the centre by, or a column of ``data``
    :param labels: a legend label per wedge, from the first
    :param colors: one colour, or colours the wedges take in turn; the
        axes' next colours by default
    :param startangle: where the first wedge starts, in degrees
        anticlockwise from the x-axis
    :param radius: the radius of the pie, in data units
    :param counterclock: ``False`` to lay the wedges clockwise
    :param width: how far each wedge reaches in from the edge, in data
        units, for a ring, as Matplotlib's ``wedgeprops={"width": width}``;
        ``None`` for wedges that reach the centre
    :param gap: the width of the paper between neighbouring wedges, in
        data units; Matplotlib's pie has none
    :param center: the centre of the pie, in data coordinates
    :param frame: ``False`` hides the axes' frame and ticks and sets the
        limits 1.25 either side of the centre, as Matplotlib does; ``True``
        keeps them, and fits the limits to the pie
    :param normalize: ``True`` fills the circle; ``False`` takes ``x`` as
        shares of the circle, which may not add up to more than 1
    :param data: a data frame whose columns ``x`` and ``explode`` may name
    :param opacity: typical opacity, one value or one per wedge
    :param wobble: how far the wedges' edges stray from their outlines, in
        mm: a quarter of a fill's, so that wedges and thin rings keep clean
        shapes
    :param wobble_size: feature size of the strays, in mm: a quarter of a
        fill's
    :param kwargs: the arguments of :class:`~aquarelle.Paint`.
        Neighbouring wedges share their edges, so that no paper shows
        between them. The axes' aspect is set equal, as Matplotlib's pie
        sets it.
    """
    check_axes(ax, "pie")
    check_number("gap", gap)
    x = column(x, data, "x")
    if explode is not None:
        explode = column(explode, data, "explode")
    wedges = (
        Figure()
        .add_subplot()
        .pie(
            x,
            explode=explode,
            startangle=startangle,
            radius=radius,
            counterclock=counterclock,
            wedgeprops=None if width is None else {"width": width},
            center=center,
            normalize=normalize,
            labeldistance=None,
        )
        .wedges
    )
    shapes = [_gapped(w, gap) for w in wedges]
    k = len(shapes)
    labels = [labels] if isinstance(labels, str) else list(labels)
    if len(labels) > k:
        msg = f"labels has {len(labels)} labels for {k} wedges"
        raise ValueError(msg)
    colours = _wedge_colours(ax, colors, k)
    alphas = _one_or_each(opacity, k, "opacity", "wedge")
    painted = Paint(
        shapes, colours, alphas, wobble=wobble, wobble_size=wobble_size, **kwargs
    )
    keys = [Painted(painted, label=label, shape=i) for i, label in enumerate(labels)]
    _add(ax, painted, keys)
    ax.set_aspect("equal")
    if not frame:
        ax.set(
            frame_on=False,
            xticks=[],
            yticks=[],
            xlim=(center[0] - 1.25, center[0] + 1.25),
            ylim=(center[1] - 1.25, center[1] + 1.25),
        )
    return painted


#: Matplotlib's kinds of histogram.
_HISTTYPES = ("bar", "barstacked", "step", "stepfilled")


def _datasets(values, data, name: str) -> list[np.ndarray]:
    """Return one dataset or several as 1-D arrays, as Matplotlib's ``hist``
    takes them: a sequence of arrays, or a 2-D array with a dataset in each
    column; or a column of ``data``."""
    if isinstance(values, str):
        return [column(values, data, name)]
    if hasattr(values, "to_numpy"):
        # A pandas or polars Series or DataFrame.
        values = values.to_numpy()
    if np.isscalar(values):
        values = [values]
    if isinstance(values, np.ndarray) and values.dtype != object:
        if values.ndim > 2:
            msg = f"{name} must have 2 or fewer dimensions"
            raise ValueError(msg)
        if values.ndim == 2 and values.size:
            return [np.asarray(c) for c in values.T]
        return [values.reshape(-1)]
    items = list(values)
    if all(isinstance(v, str) or np.ndim(v) == 0 for v in items):
        return [np.asarray(items).reshape(-1)]
    datasets = []
    for item in items:
        dataset = np.asarray(item.to_numpy() if hasattr(item, "to_numpy") else item)
        if dataset.ndim > 1:
            msg = f"{name} must have 2 or fewer dimensions"
            raise ValueError(msg)
        datasets.append(dataset.reshape(-1))
    return datasets


def _hist_colours(ax, color, k: int) -> list:
    """Return a colour for each of ``k`` datasets, as Matplotlib's ``hist``
    takes them: the axes' next colours by default."""
    if color is None:
        return [_next_line_colour(ax, None) for _ in range(k)]
    colours = [color] * k if is_color_like(color) else list(color)
    if len(colours) != k:
        msg = f"color must be one colour or one per dataset ({k}), not {len(colours)}"
        raise ValueError(msg)
    return colours


def _hist_labels(label, k: int) -> list:
    """Return a label, or ``None``, for each of ``k`` datasets: a single
    label is the first dataset's, as in Matplotlib."""
    labels = [] if label is None else [str(v) for v in np.atleast_1d(label)]
    if len(labels) > k:
        msg = f"label has {len(labels)} labels for {k} datasets"
        raise ValueError(msg)
    return labels + [None] * (k - len(labels))


def _binned(ax, artists, histtype: str, along: str, colour, alpha, kwargs):
    """Paint one dataset of a histogram from the artists Matplotlib's
    ``hist`` made for it: its bars, or its step outline."""
    across = "y" if along == "x" else "x"
    if histtype.startswith("bar"):
        boxes = [(r.get_x(), r.get_y(), r.get_width(), r.get_height()) for r in artists]
        x, y, w, h = np.array(boxes, dtype=np.float64).reshape(-1, 4).T
        at, thickness, base, length = (x, w, y, h) if along == "x" else (y, h, x, w)
        return _bars(
            ax, at, length, None, thickness, base, "edge", colour, alpha, along, kwargs
        )
    (outline,) = artists
    if histtype == "step":
        painted = Brush([outline.get_xy()], colour, alpha, **kwargs)
    else:
        (area,) = _areas([_rings(outline.get_path())])
        painted = Paint([area], colour, alpha, **kwargs)
        # Empty bins at the ends have no area, but Matplotlib's limits take
        # them in.
        painted._frame = shapely.multipoints(outline.get_xy())
    # On the axis, as Matplotlib's steps are, whatever the bottom.
    return _on(ax, painted, across, [0])


def hist(
    ax: Axes,
    x: Values | Sequence[ArrayLike],
    bins: int | Sequence[float] | str | None = None,
    *,
    range: tuple[float, float] | None = None,
    density: bool = False,
    weights: Values | None = None,
    cumulative: bool | float = False,
    bottom: ArrayLike | None = None,
    histtype: Literal["bar", "barstacked", "step", "stepfilled"] = "bar",
    align: Literal["left", "mid", "right"] = "mid",
    orientation: Orientation = "vertical",
    rwidth: float | None = None,
    log: bool = False,
    color: Colors | None = None,
    label: str | Sequence[str] | None = None,
    stacked: bool = False,
    data: Data = None,
    opacity: Opacities | None = None,
    **kwargs,
) -> tuple[
    np.ndarray | list[np.ndarray], np.ndarray, Paint | Brush | list[Paint | Brush]
]:
    """Paint a histogram of ``x``, as :meth:`matplotlib.axes.Axes.hist` draws
    one: Matplotlib bins and counts the values, and places the bars, so
    the counts, bins and limits are its own.

    Returns ``(n, bins, painted)``, as Matplotlib returns ``(n, bins,
    patches)``: the counts, or one row of them per dataset; the edges of
    the bins; and the layer painted, or a list of them, one per dataset.

    :param x: the values, or several datasets: a sequence of arrays, or a
        2-D array with a dataset in each column; or a column of ``data``.
        Missing values are left out.
    :param bins: how many bins of equal width; their edges, increasing; or
        the name of one of NumPy's rules, such as ``"auto"``.
        ``rcParams["hist.bins"]`` by default
    :param range: the lowest and highest values binned; those of ``x`` by
        default
    :param density: count each bin as a density, so that the bars' area is
        1
    :param weights: a weight per value, in place of a count of 1, in the
        shape of ``x``; or a column of ``data``
    :param cumulative: count each bin with the bins before it; or, if
        negative, with the bins after it
    :param bottom: where the bars start, one value or one per bin; 0 by
        default
    :param histtype: ``"bar"``, bars, side by side for several datasets;
        ``"barstacked"``, bars stacked on each other; ``"stepfilled"``, an
        area; or ``"step"``, an outline, painted with the brush as
        :func:`line` paints a line, and taking the arguments of
        :class:`~aquarelle.Brush`
    :param align: ``"left"``, ``"mid"`` or ``"right"``: centre the bars on
        the left edges of their bins, their middles, or their right edges
    :param orientation: ``"vertical"``, with the values on x; or
        ``"horizontal"``, with the values on y
    :param rwidth: the width of a bar, or of the bars of a bin side by
        side, as a share of the bin's; 0.8 for several datasets side by
        side, and 1 otherwise. Steps fill their bins
    :param log: put the counts on a log scale
    :param color: one colour, or one per dataset; the axes' next colours
        by default, as Matplotlib's lines take them
    :param label: a label for the legend, or one per dataset; a single
        label is the first dataset's
    :param stacked: stack several datasets on each other, the first at the
        bottom
    :param data: a data frame whose columns ``x`` and ``weights`` may name
    :param opacity: typical opacity, one value or one per dataset; 0.5 for
        bars and areas, and 0.7 for outlines, as :func:`bar` and
        :func:`line` take by default
    :param kwargs: the arguments of :class:`~aquarelle.Paint`, or of
        :class:`~aquarelle.Brush` for ``histtype="step"``. Each dataset is
        a layer of its own. With a ``seed``, the bars of all the datasets
        are painted with ``unit_seed(seed, i)``, bar ``i`` counting from 1
        across the datasets, as if they were one layer.
    """
    check_axes(ax, "hist")
    for name, value, allowed in (
        ("histtype", histtype, _HISTTYPES),
        ("align", align, ("left", "mid", "right")),
        ("orientation", orientation, ("vertical", "horizontal")),
    ):
        if value not in allowed:
            msg = f"{name} must be one of {allowed}, not {value!r}"
            raise ValueError(msg)
    along = "x" if orientation == "vertical" else "y"
    across = "y" if along == "x" else "x"
    xs = [positions(ax, v, along) for v in _datasets(x, data, "x")]
    if weights is not None:
        weights = [
            np.asarray(w, dtype=np.float64) for w in _datasets(weights, data, "weights")
        ]
    # Matplotlib converts the bins and range by the units of x.
    if range is not None:
        range = tuple(positions(ax, np.asarray(range), along))
    if not cbook.is_scalar_or_string(bins):
        bins = list(positions(ax, np.asarray(bins), along))
    if bottom is not None:
        bottom = positions(ax, np.atleast_1d(bottom), across)
        bottom = bottom[0] if len(bottom) == 1 else bottom
    n, edges, patches = (
        Figure()
        .add_subplot()
        .hist(
            xs,
            bins,
            range=range,
            density=density,
            weights=weights,
            cumulative=cumulative,
            bottom=bottom,
            histtype=histtype,
            align=align,
            orientation=orientation,
            rwidth=rwidth,
            log=log,
            stacked=stacked,
        )
    )
    k = len(xs)
    colours = _hist_colours(ax, color, k)
    default = 0.7 if histtype == "step" else 0.5
    alphas = _one_or_each(
        default if opacity is None else opacity, k, "opacity", "dataset"
    )
    labels = _hist_labels(label, k)
    seed = kwargs.pop("seed", None)
    seed = None if seed is None else check_seed(seed)
    if log:
        scale = ax.set_yscale if along == "x" else ax.set_xscale
        scale("log", nonpositive="clip")
    # A step histogram of one dataset is a list of polygons too.
    artists = [patches] if k == 1 else list(cast("list", patches))
    painted: list = [None] * k
    # Matplotlib adds steps from the last dataset, so that the first lies on
    # top; the legend lists them in that order too.
    # range is an argument of hist().
    order = np.arange(k) if histtype.startswith("bar") else np.arange(k)[::-1]
    for i in order.tolist():
        layer = dict(kwargs)
        if seed is not None:
            layer["seed"] = (
                seed if i == 0 else unit_seed(seed, 1 + i * (len(edges) - 1))
            )
        if labels[i] is not None:
            layer["label"] = labels[i]
        painted[i] = _binned(
            ax, artists[i], histtype, along, colours[i], alphas[i], layer
        )
        if i > 0 and histtype.startswith("bar"):
            # Only the lowest bars are sticky, as Matplotlib's, or the
            # margins could not reach past those stacked on them.
            painted[i].sticky_edges.x[:] = painted[i].sticky_edges.y[:] = []
    return n, edges, painted[0] if k == 1 else painted


#: Matplotlib's ways of extending filled contours past their levels.
_EXTENDS = ("neither", "min", "max", "both")


class ContourPaint(Paint):
    """Filled contours, painted when drawn: a band of paint for each
    interval between levels, as :func:`contourf` returns them. Neighbouring
    bands share their edges, so no paper shows between them.

    A colorbar can be drawn for it, as for Matplotlib's filled contours:
    ``fig.colorbar(cs)`` shows the bands' colours, at their typical
    opacity, between the levels. ``cmap`` and ``norm`` are those colours as
    a :class:`~matplotlib.colors.ListedColormap` and the levels as a
    :class:`~matplotlib.colors.BoundaryNorm`, the norm a colorbar takes
    bands from. :meth:`legend_elements` gives a key and a label for each
    band.

    :param bands: polygons, one per band from the lowest, in data
        coordinates or in those of ``transform``; a band may be empty
    :param color: one colour, or one per band
    :param opacity: typical opacity, one value or one per band
    :param levels: the levels between the bands, increasing
    :param extend: as Matplotlib's: ``"neither"``; ``"min"`` for a first
        band below the lowest level; ``"max"`` for a last band above the
        highest; or ``"both"``
    :param kwargs: the arguments of :class:`Paint`
    """

    _settable = ("color",)
    # The bands follow the levels: contour new values with contourf(). Their
    # colours are fixed: give new ones with set_color().
    set_shapes = set_array = None
    _uncached = frozenset({"_keys", "_cmap"})

    # Set by _check() from the arguments.
    _cmap: ListedColormap

    def __init__(
        self,
        bands: Shapes,
        color: Colors,
        opacity: Opacities = 0.5,
        *,
        levels: ArrayLike,
        extend: Literal["neither", "min", "max", "both"] = "neither",
        **kwargs,
    ) -> None:
        if extend not in _EXTENDS:
            msg = f"extend must be one of {_EXTENDS}, not {extend!r}"
            raise ValueError(msg)
        levels = np.asarray(levels, dtype=np.float64)
        if (
            levels.ndim != 1
            or len(levels) < 2
            or not np.isfinite(levels).all()
            or (np.diff(levels) <= 0).any()
        ):
            msg = "levels must be two or more finite numbers, increasing"
            raise ValueError(msg)
        bands = as_shapes(bands)
        n = len(levels) - 1 + (extend in ("min", "both")) + (extend in ("max", "both"))
        if len(bands) != n:
            msg = f"{len(levels)} levels with extend={extend!r} bound {n} bands, not {len(bands)}"
            raise ValueError(msg)
        self._levels, self._extend = levels, extend
        self._norm = BoundaryNorm(levels, n, extend=extend)
        super().__init__(bands, color, opacity, **kwargs)

    def _check(self, args: dict) -> dict:
        attrs = super()._check(args)
        grey = attrs["_monochrome"]
        shown = [to_rgba(to_grey([c])[0] if grey else c, a) for c, a in attrs["_keys"]]
        cmap = ListedColormap(shown).with_extremes(under=shown[0], over=shown[-1])
        # Neighbouring bands always share their edges.
        return {**attrs, "_cmap": cmap, "_edges": "alternate"}

    def _changed(self, changed: set[str]) -> None:
        super()._changed(changed)
        if "_cmap" in changed:
            # A colorbar drawn for the bands takes their new colours.
            self.callbacks.process("changed", self)

    @property
    def levels(self) -> np.ndarray:
        """The levels between the bands."""
        return self._levels.copy()

    @property
    def extend(self) -> str:
        """Whether bands reach below the lowest level and above the highest."""
        return self._extend

    # The colours are fixed: set_color() gives new ones.
    @property
    def cmap(self) -> ListedColormap:  # ty: ignore[incompatible-property-override]
        """The bands' colours, at their typical opacity, from the lowest."""
        return self._cmap

    # The levels are fixed: contourf() contours new ones.
    @property
    def norm(self) -> BoundaryNorm:  # ty: ignore[incompatible-property-override]
        """The levels, as the boundaries of the colours of :attr:`cmap`."""
        return self._norm

    def get_array(self) -> None:
        """Return ``None``: the bands' colours are fixed, as a colorbar
        needs to know."""
        return

    def legend_elements(
        self, variable_name: str = "x", str_format=str
    ) -> tuple[list[Painted], list[str]]:
        """Return a key and a label for each band, from the lowest, for
        :meth:`~matplotlib.axes.Axes.legend`, as Matplotlib's
        :meth:`~matplotlib.contour.ContourSet.legend_elements` does.

        :param variable_name: the name in the labels, such as ``"0 < x ≤ 1"``
        :param str_format: a function that writes a level as a string
        """
        x, levels = variable_name, [str_format(v) for v in self._levels]
        labels = [rf"${lo} < {x} \leq {hi}$" for lo, hi in pairwise(levels)]
        if self._extend in ("min", "both"):
            labels.insert(0, rf"${x} \leq {levels[0]}$")
        if self._extend in ("max", "both"):
            labels.append(rf"${x} > {levels[-1]}$")
        keys = [Painted(self, shape=i) for i in range(len(self._keys))]
        return keys, labels


#: Steps along each side of a cell of a mesh on axes whose straight lines
#: curve; a cell spans less of them than a bar.
_CELL_STEPS = 16


def _corner_grid(coordinates) -> np.ndarray:
    """Return the corners of a grid of cells as an ``(M + 1, N + 1, 2)``
    array of floats, masked corners as NaN."""
    if isinstance(coordinates, np.ma.MaskedArray):
        coordinates = coordinates.astype(np.float64).filled(np.nan)
    corners = np.asarray(coordinates, dtype=np.float64)
    if (
        corners.ndim != 3
        or corners.shape[2] != 2
        or corners.shape[0] < 2
        or corners.shape[1] < 2
    ):
        msg = (
            "coordinates must be of shape (M + 1, N + 1, 2), with M and N "
            f"at least 1, not {corners.shape}"
        )
        raise ValueError(msg)
    return corners


def _grid_shape(coordinates) -> tuple[int, int]:
    """Return the rows and columns of cells that a grid of corners bounds."""
    rows, cols = np.shape(coordinates)[:2]
    return rows - 1, cols - 1


def _cells(corners: np.ndarray, steps: int = 1) -> np.ndarray:
    """Return a quadrilateral for each cell of a grid of corners, row by
    row, with ``steps`` points to a side. A cell with a corner that is not
    finite, or with no area, is empty."""
    quads = np.stack(
        [corners[:-1, :-1], corners[:-1, 1:], corners[1:, 1:], corners[1:, :-1]],
        axis=2,
    ).reshape(-1, 4, 2)
    t = (np.arange(steps) / steps)[None, None, :, None]
    after = np.roll(quads, -1, axis=1)
    sides = quads[:, :, None, :] + t * (after - quads)[:, :, None, :]
    ring = sides.reshape(len(quads), 4 * steps, 2)
    ring = np.concatenate([ring, ring[:, :1]], axis=1)
    cells = np.full(len(ring), shapely.Polygon(), dtype=object)
    good = np.isfinite(ring).all(axis=(1, 2))
    cells[good] = shapely.polygons(ring[good])
    cells[shapely.area(cells) == 0] = shapely.Polygon()
    return cells


def _per_cell(values, grid: tuple[int, int], name: str):
    """Return ``values`` row by row, if given as an ``(M, N)`` array, after
    checking its shape; any other value as it is."""
    if isinstance(values, str) or np.ndim(values) != 2:
        return values
    if np.shape(values) != grid:
        msg = f"{name} must have one value per cell, of shape {grid}, not {np.shape(values)}"
        raise ValueError(msg)
    return np.ma.ravel(values)


class MeshPaint(Paint):
    """Cells of a grid, painted when drawn, as :func:`pcolormesh` returns
    them. Each cell is painted on its own. Neighbouring cells share their
    edges, as the squares of a checkerboard: no paper shows between them,
    along their borders or at the corners where four meet. Near a corner,
    two cells can overlap, within about ``wobble``.

    A colorbar drawn for it, ``fig.colorbar(mesh)``, shows the colours at
    the cells' typical opacity, as they are painted: the median of
    ``opacity``. :attr:`cmap` is that colormap; the cells' colours are
    mapped from the one given, which :meth:`get_cmap` returns, as for every
    mapped layer.

    :param coordinates: the corners of the cells, of shape
        ``(M + 1, N + 1, 2)``, as Matplotlib's
        :class:`~matplotlib.collections.QuadMesh` takes them:
        ``coordinates[i, j]`` is the ``(x, y)`` of a corner, in data
        coordinates or in those of ``transform``. A cell with a corner that
        is not finite is not painted.
    :param color: one colour, or one per cell, row by row
    :param opacity: typical opacity: one value, or one per cell, row by row
        or as an ``(M, N)`` array
    :param kwargs: the arguments of :class:`Paint`, except ``merge`` and
        ``shared_edges``. Colours mapped from values take ``array``, one
        value per cell, row by row or as an ``(M, N)`` array.
    """

    _settable = ("coordinates",)
    # The cells follow the coordinates, and each is painted on its own,
    # sharing its edges with its neighbours.
    set_shapes = set_merge = set_shared_edges = None

    # Set by _check() from the arguments.
    _coordinates: np.ndarray
    _kept: np.ndarray
    # The cells with steps along their sides, and the shapes they bend.
    _bent: tuple[np.ndarray, np.ndarray] | None = None

    def __init__(
        self,
        coordinates: ArrayLike,
        color: Colors = "#B9794F",
        opacity: Opacities = 0.5,
        **kwargs,
    ) -> None:
        for name in ("merge", "shared_edges"):
            if name in kwargs:
                msg = (
                    f"MeshPaint takes no {name}: each cell is painted on its "
                    "own, and shares its edges with its neighbours"
                )
                raise TypeError(msg)
        # _check() makes the shapes from the coordinates.
        self._args = {"coordinates": kept(coordinates)}
        super().__init__(None, color, opacity, **kwargs)

    def _check(self, args: dict) -> dict:
        corners = _corner_grid(args["coordinates"])
        args["shapes"] = _cells(corners)
        return {**super()._check(args), "_coordinates": corners}

    def _mapped(self, args: dict, color, alpha, n: int, each: str) -> tuple:
        grid = _grid_shape(args["coordinates"])
        return super()._mapped(
            args, color, _per_cell(alpha, grid, "opacity"), n, "cell"
        )

    def _painted(self, args: dict, shapes, color, alpha, shown=None) -> dict:
        attrs = super()._painted(args, shapes, color, alpha, shown)
        rows, cols = _grid_shape(args["coordinates"])
        parity = np.add.outer(np.arange(rows), np.arange(cols)).ravel()
        kept = painted_shapes(as_shapes(shapes), shown)
        return {**attrs, "_edges": "alternate", "_parity": parity[kept], "_kept": kept}

    def set_array(self, A) -> None:  # noqa: N803 (Matplotlib's name)
        """Set the values the cells' colours are mapped from: one per cell,
        row by row or as an ``(M, N)`` array; or ``None`` to paint them in
        ``color``."""
        pending = self._pending or {}
        coordinates = pending.get("coordinates", self._args["coordinates"])
        super().set_array(
            None if A is None else _per_cell(A, _grid_shape(coordinates), "array")
        )

    def _placed(self, shapes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Where the transform bends straight lines, as polar axes do, the
        # cells' sides bend with it, as bars' do.
        if shapes is self._shapes and not self.get_transform().is_separable:
            if self._bent is None or self._bent[0] is not self._shapes:
                bent = _cells(self._coordinates, _CELL_STEPS)[self._kept]
                self._bent = (self._shapes, bent)
            shapes = self._bent[1]
        return super()._placed(shapes)


def _named(value, data, name: str):
    """Return the item of ``data`` that ``value`` names, if it names one, as
    Matplotlib's ``data=`` does; otherwise ``value``."""
    if isinstance(value, str) and data is not None:
        if not has_column(data, value):
            msg = f"{name}: no column {value!r} in data"
            raise KeyError(msg)
        return np.asarray(data[value])
    return value


def _elevation_grid(ax, elevation: Elevation, crs, transform):
    """Return the centres of an elevation's cells, ``x`` and ``y``
    increasing, its heights in their order, a function that moves points
    from the elevation's coordinate reference system to that of the
    coordinates ``transform`` takes (``None`` if they are the same), and
    the elevation's bounds in the latter."""
    rows, cols = elevation.heights.shape
    xmin, ymin, xmax, ymax = elevation.bounds
    x = xmin + (np.arange(cols) + 0.5) * (xmax - xmin) / cols
    y = ymin + (np.arange(rows) + 0.5) * (ymax - ymin) / rows
    move = reprojection(elevation.crs, axes_crs(ax, crs, transform))
    bounds = (
        elevation.bounds
        if move is None
        else move.transform_bounds(xmin, ymin, xmax, ymax)
    )
    return x, y, elevation.heights[::-1], move, bounds


def _moved(paths: list[list[np.ndarray]], move) -> list[list[np.ndarray]]:
    """Return rings with their vertices moved by a pyproj transformer;
    vertices it can't move are dropped."""
    rings = [r for path in paths for r in path]
    if not rings:
        return paths
    points = np.concatenate(rings)
    x, y = move.transform(points[:, 0], points[:, 1])
    points = np.column_stack([x, y])
    moved, at = [], 0
    for path in paths:
        out = []
        for ring in path:
            xy = points[at : at + len(ring)]
            at += len(ring)
            xy = xy[np.isfinite(xy).all(axis=1)]
            if len(xy) >= 4:
                out.append(xy)
        moved.append(out)
    return moved


def _contour_args(ax, args, levels, data, crs, transform):
    """Return the positions and values that Matplotlib's ``contourf`` takes
    from :func:`contourf`'s arguments, the levels, and, for an elevation, a
    function that moves points to the axes' coordinate reference system
    and its bounds there (see :func:`_elevation_grid`)."""
    if args and isinstance(args[0], Elevation):
        xyz, rest = args[:1], args[1:]
    elif len(args) in (1, 2):
        xyz, rest = args[:1], args[1:]
    elif len(args) in (3, 4):
        xyz, rest = args[:3], args[3:]
    else:
        msg = f"contourf takes Z, or X, Y and Z, and then levels; not {len(args)} arguments"
        raise TypeError(msg)
    if len(rest) > 1:
        msg = "contourf takes an Elevation and then levels"
        raise TypeError(msg)
    if rest:
        if levels is not None:
            msg = "levels given twice"
            raise TypeError(msg)
        (levels,) = rest
    if isinstance(xyz[0], Elevation):
        x, y, z, move, bounds = _elevation_grid(ax, xyz[0], crs, transform)
        return (x, y, z), levels, move, bounds
    if crs is not None:
        msg = "crs is the coordinate reference system an Elevation is drawn in; X, Y and Z are drawn as they are"
        raise TypeError(msg)
    xyz = [
        _named(v, data, name)
        for v, name in zip(xyz, ("X", "Y", "Z")[-len(xyz) :], strict=True)
    ]
    if len(xyz) == 3:
        xyz[:2] = [
            positions(ax, np.ravel(v), axis).reshape(np.shape(v))
            for v, axis in zip(xyz[:2], "xy", strict=True)
        ]
    return xyz, levels, None, None


def _add_framed(ax: Axes, painted: _Framed, frame: shapely.Polygon) -> _Framed:
    """Add ``painted`` to ``ax``, and fit the axes' limits to ``frame``,
    with no margin past it, as Matplotlib's filled contours and meshes have."""
    painted._frame = frame
    _add(ax, painted)
    (x0, y0), (x1, y1) = painted.get_datalim(ax.transData).get_points()
    on_x, on_y = painted.get_transform().contains_branch_separately(ax.transData)
    if on_x and np.isfinite([x0, x1]).all():
        painted.sticky_edges.x[:] = [x0, x1]
    if on_y and np.isfinite([y0, y1]).all():
        painted.sticky_edges.y[:] = [y0, y1]
    if painted.sticky_edges.x or painted.sticky_edges.y:
        ax.autoscale_view()
    return painted


def contourf(
    ax: Axes,
    *args: ArrayLike | str | Elevation,
    levels: int | ArrayLike | None = None,
    data: Data = None,
    colors: Colors | None = None,
    cmap: Colormapping | None = None,
    norm: Norming | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    extend: Literal["neither", "min", "max", "both"] = "neither",
    origin: Literal["upper", "lower", "image"] | None = None,
    extent: tuple[float, float, float, float] | None = None,
    locator: Locator | None = None,
    corner_mask: bool | None = None,
    algorithm: Literal["mpl2005", "mpl2014", "serial", "threaded"] | None = None,
    crs: CRSLike = None,
    opacity: Opacities = 0.5,
    **kwargs,
) -> ContourPaint:
    """Paint filled contours of a grid of values, as
    :meth:`matplotlib.axes.Axes.contourf` fills them: a band between each
    pair of levels, in its colour.

    Call it as Matplotlib's, ``contourf(ax, Z)`` or
    ``contourf(ax, X, Y, Z)``, with ``levels`` after them or by name; or
    with an :class:`Elevation` in place of ``X, Y, Z``, contoured at the
    centres of its cells. Masked values, and NaN, are left unpainted.

    :param args: ``Z``, a 2-D array; or ``X, Y, Z``, where ``X`` and ``Y``
        are the positions of ``Z``'s columns and rows, or 2-D arrays of the
        positions of its values; or an :class:`Elevation`. Then the levels,
        if not given by name.
    :param levels: the levels, increasing; or how many to choose, about,
        as Matplotlib chooses them
    :param data: anything indexed by name, such as a dict, whose items
        ``X``, ``Y`` and ``Z`` may name
    :param colors: one colour, or one per band, in place of ``cmap``
    :param cmap: the colormap the bands' values are coloured from;
        ``rcParams["image.cmap"]`` by default
    :param norm: the norm that maps the bands' values to ``cmap``; one
        from ``vmin`` to ``vmax``, or across the levels, by default
    :param extend: ``"neither"``; ``"min"`` or ``"max"`` to paint values
        below the lowest level or above the highest; or ``"both"``
    :param origin: where ``Z``'s first row lies when ``X`` and ``Y`` are
        not given, as Matplotlib's
    :param extent: ``(x0, x1, y0, y1)``, where ``Z`` lies when ``X`` and
        ``Y`` are not given, as Matplotlib's
    :param locator: a Matplotlib locator that chooses the levels
    :param corner_mask: as Matplotlib's: cut a masked value's corner off
        the bands, or leave out every cell it touches
    :param algorithm: Matplotlib's contouring algorithm
    :param crs: with an :class:`Elevation`, the coordinate reference system
        of the coordinates ``transform`` takes, as for :func:`hachure`: the
        bands are reprojected to it from the elevation's, which needs
        pyproj (``uv add "aquarelle[geo]"`` or
        ``pip install "aquarelle[geo]"``). If ``None``: a coordinate
        reference system given as ``transform``, as Cartopy's are; or else,
        on a Cartopy map, the map's projection; or else the elevation's
    :param opacity: typical opacity, one value or one per band
    :param kwargs: the arguments of :class:`Paint`. The bands are painted
        together: one ``seed`` covers them all. Neighbouring bands share
        their edges: where one strays from a contour, the other follows it.
    """
    check_axes(ax, "contourf")
    xyz, levels, move, bounds = _contour_args(
        ax, args, levels, data, crs, kwargs.get("transform")
    )
    scratch = Figure().add_subplot()
    cs = scratch.contourf(
        *xyz,
        levels=levels,
        colors=colors,
        cmap=cmap,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
        extend=extend,
        origin=origin,
        extent=extent,
        locator=locator,
        corner_mask=corner_mask,
        algorithm=algorithm,
    )
    paths = [_rings(p) for p in cs.get_paths()]
    if move is not None:
        paths = _moved(paths, move)
    # Matplotlib's stub leaves out cvalues, which ContourSet documents.
    cvalues = np.asarray(cs.cvalues)  # ty: ignore[missing-attribute]
    rgba = cs.to_rgba(cvalues)
    colours = [to_hex(c) for c in rgba]
    if (rgba[:, 3] < 1).any():
        # A colour's own opacity fades its band, as it does mapped colours.
        bands = _per_shape(opacity, len(colours), "opacity")
        opacity = [float(a) * float(c) for a, c in zip(bands, rgba[:, 3], strict=True)]
    painted = ContourPaint(
        _areas(paths), colours, opacity, levels=cs.levels, extend=cs.extend, **kwargs
    )
    if bounds is None:
        bounds = scratch.dataLim.extents
    return _add_framed(ax, painted, shapely.box(*bounds))


def _mesh_args(ax, args, data) -> list:
    """Return the positions and values that Matplotlib's ``pcolormesh``
    takes from :func:`pcolormesh`'s arguments, positions with units, such
    as categories, converted on ``ax``."""
    if len(args) not in (1, 3):
        msg = f"pcolormesh takes C, or X, Y and C; not {len(args)} arguments"
        raise TypeError(msg)
    names = ("X", "Y", "C")[-len(args) :]
    xyc = [_named(v, data, name) for v, name in zip(args, names, strict=True)]
    if len(xyc) == 3:
        xyc[:2] = [
            positions(ax, np.ravel(v), axis).reshape(np.shape(v))
            for v, axis in zip(xyc[:2], "xy", strict=True)
        ]
    return xyc


def pcolormesh(
    ax: Axes,
    *args: ArrayLike | str,
    data: Data = None,
    shading: Literal["flat", "nearest", "auto"] | None = None,
    cmap: Colormapping | None = None,
    norm: Norming | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    opacity: Opacities = 0.5,
    **kwargs,
) -> MeshPaint:
    """Paint a grid of cells, each in the colour of its value, as
    :meth:`matplotlib.axes.Axes.pcolormesh` colours them: a heat map.

    Call it as Matplotlib's, ``pcolormesh(ax, C)`` or
    ``pcolormesh(ax, X, Y, C)``. Masked values, and NaN, are left
    unpainted. Neighbouring cells share their edges: see
    :class:`MeshPaint`.

    :param args: ``C``, a 2-D array of values, one per cell, the first row
        lowest; or ``X, Y, C``, where ``X`` and ``Y`` give the cells' corners
        or centres, as ``shading`` takes them: arrays of the columns' and
        rows' positions, or 2-D arrays of the positions of each corner or
        centre. Categories, such as strings, place a row or column at each,
        as for :func:`bar`.
    :param data: anything indexed by name, such as a dict, whose items
        ``X``, ``Y`` and ``C`` may name
    :param shading: as Matplotlib's: ``"flat"`` if ``X`` and ``Y`` are the
        corners, one more than ``C`` has columns and rows; ``"nearest"`` if
        they are the centres, cells reaching halfway to the next; or
        ``"auto"``, either, from their shapes.
        ``rcParams["pcolor.shading"]`` by default. Paint is not
        interpolated across a cell, so ``"gouraud"`` is refused: use
        :func:`contourf`
    :param cmap: the colormap, or its name; ``rcParams["image.cmap"]`` by
        default
    :param norm: the norm that scales the values to the colormap, or the
        name of a scale, such as ``"log"``
    :param vmin, vmax: the values at the ends of the colormap; the least
        and greatest of ``C`` by default
    :param opacity: typical opacity: one value, or one per cell, row by row
        or as an array of the shape of ``C``
    :param kwargs: the arguments of :class:`MeshPaint`. On polar axes, a
        grid all round the circle needs an even number of columns: with an
        odd number, the first and last take the same parity, and paper or
        an overlap shows along the border between them.
    """
    check_axes(ax, "pcolormesh")
    shading = rcParams["pcolor.shading"] if shading is None else shading
    if shading == "gouraud":
        msg = (
            "pcolormesh paints each cell in one colour, and takes no "
            "shading='gouraud': use contourf"
        )
        raise ValueError(msg)
    xyc = _mesh_args(ax, args, data)
    mesh = Figure().add_subplot().pcolormesh(*xyc, shading=shading)
    coordinates = np.asarray(mesh.get_coordinates(), dtype=np.float64)
    props = colour_mapping(
        mesh.get_array(), None, None, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax
    )
    painted = MeshPaint(coordinates, opacity=opacity, **kwargs, **props)
    (x0, y0), (x1, y1) = coordinates.min(axis=(0, 1)), coordinates.max(axis=(0, 1))
    return _add_framed(ax, painted, shapely.box(x0, y0, x1, y1))


def point_density(
    ax: Axes,
    x: Values,
    y: Values,
    *,
    data: Data = None,
    weights: Values | None = None,
    radius: float = 6,
    cmap: Colormapping | None = None,
    vmax: float | Literal["auto"] = "auto",
    edge: float | None = None,
    opacity: float = 0.8,
    **kwargs,
) -> DensityPaint:
    """Paint the density of points, as the heat maps of web maps show it:
    hot where points cluster, clear where there are none.

    Each point adds its weight times a Gaussian that reaches ``radius`` mm
    on the page, as a point in MapLibre's heatmap layer reaches its radius
    in pixels: see :class:`DensityPaint`. For values on a grid, use
    :func:`pcolormesh`.

    :param x, y: the points, or columns of ``data``. Points with a missing
        coordinate or weight are left out
    :param data: anything indexed by name, such as a dict or a data frame
    :param weights: a weight for each point, 0 or more, or a column of
        ``data``; 1 each by default
    :param radius: how far a point's influence reaches, in mm
    :param cmap: the colormap, or its name; ``rcParams["image.cmap"]`` by
        default. A colormap whose first colour is clear fades the paint
        out as MapLibre's do
    :param vmax: the density at the top of ``cmap``; or ``"auto"`` for the
        99th percentile of the painted cells
    :param edge: the share of ``vmax`` at which the paint ends in an edge,
        as a fill's does; ``None`` for paint that fades in
    :param opacity: the paint's opacity where the colour is opaque
    :param kwargs: the arguments of :class:`DensityPaint`
    """
    check_axes(ax, "point_density")
    x, y = _xy(ax, x, y, data)
    if weights is not None:
        weights = np.asarray(column(weights, data, "weights"), dtype=np.float64)
    if cmap is not None:
        kwargs["cmap"] = cmap
    painted = DensityPaint(
        x, y, weights, radius=radius, vmax=vmax, edge=edge, opacity=opacity, **kwargs
    )
    return _add(ax, painted)


def density(
    ax: Axes,
    x: Values,
    *,
    data: Data = None,
    weights: Values | None = None,
    bw_method: Literal["scott", "silverman", "nrd0", "nrd"]
    | float
    | Callable[..., float] = "scott",
    bw_adjust: float = 1,
    gridsize: int = 200,
    cut: float = 3,
    clip: tuple[float | None, float | None] | None = None,
    stat: Literal["density", "count", "scaled"] = "density",
    orientation: Orientation = "vertical",
    color: ColorType | None = None,
    opacity: float = 0.5,
    **kwargs,
) -> Paint:
    """Paint a Gaussian kernel density estimate of ``x`` as an area, as
    seaborn's ``kdeplot(fill=True)`` computes it, by SciPy's
    :class:`~scipy.stats.gaussian_kde`.

    :param x: the sample; missing values are dropped, with their weights
    :param weights: a weight per value, or ``None`` for equal weights; they
        must be finite and not negative
    :param bw_method: the bandwidth, as SciPy's: ``"scott"``,
        ``"silverman"``, a multiple of the sample's standard deviation, or
        a function of the estimate; or one of R's rules, ``"nrd0"`` or
        ``"nrd"``
    :param bw_adjust: a multiple of the bandwidth
    :param gridsize: how many points the estimate is evaluated at
    :param cut: how many bandwidths past the extreme values the estimate
        runs; with ``cut=0``, ``gridsize=512`` and ``bw_method="nrd0"``,
        the curve is ggplot2's
    :param clip: the lowest and highest values the estimate may run to
    :param stat: what the area shows: ``"density"``; ``"count"``, the
        density times the number of values; or ``"scaled"``, the density
        over its maximum
    :param orientation: ``"vertical"`` for a density over x, or
        ``"horizontal"`` for one over y
    :param color: the axes' next colour by default
    :param kwargs: the arguments of :class:`~aquarelle.Paint`
    """
    check_axes(ax, "density")
    if orientation not in ("vertical", "horizontal"):
        msg = f"orientation must be 'vertical' or 'horizontal', not {orientation!r}"
        raise ValueError(msg)
    if stat not in ("density", "count", "scaled"):
        msg = f"stat must be 'density', 'count' or 'scaled', not {stat!r}"
        raise ValueError(msg)
    along = "x" if orientation == "vertical" else "y"
    values = positions(ax, column(x, data, "x"), along)
    keep = np.isfinite(values)
    w = None
    if weights is not None:
        w = np.asarray(column(weights, data, "weights"), dtype=np.float64)
        if len(w) != len(values):
            msg = f"weights must have the length of x, {len(values)}, not {len(w)}"
            raise ValueError(msg)
        w = w[keep]
    values = values[keep]
    grid, d = _stats.kde(
        values,
        w,
        bw_method=bw_method,
        bw_adjust=bw_adjust,
        gridsize=gridsize,
        cut=cut,
        clip=clip,
    )
    if stat == "count":
        d = d * len(values)
    elif stat == "scaled":
        d = d / d.max()
    band = _ribbon(grid, np.zeros_like(d), d, along=along)
    color = _next_fill_colour(ax, color)
    return _on(
        ax, Paint([band], color, opacity, **kwargs), "y" if along == "x" else "x", 0
    )


def line(
    ax: Axes,
    x: Values,
    y: Values,
    *,
    data: Data = None,
    color: ColorType | None = None,
    opacity: float = 0.7,
    width: float = 1.2,
    **kwargs,
) -> Brush:
    """Paint a line through the points in the order given, as
    :meth:`matplotlib.axes.Axes.plot` draws one: a missing value breaks it,
    and each unbroken run is a brush stroke.

    :param color: the axes' next colour by default
    :param width: typical width of the stroke in mm
    :param kwargs: the arguments of :class:`~aquarelle.Brush`
    """
    check_axes(ax, "line")
    x, y = _xy(ax, x, y, data)
    runs = cbook.contiguous_regions(np.isfinite(x) & np.isfinite(y))
    paths = [np.column_stack([x[a:b], y[a:b]]) for a, b in runs if b - a >= 2]
    color = _next_line_colour(ax, color)
    return _add(ax, Brush(paths, color, opacity, width=width, **kwargs))


def scatter(
    ax: Axes,
    x: Values,
    y: Values,
    *,
    data: Data = None,
    size: float | Values = POINT_SIZE,
    c: Values | None = None,
    color: Colors | None = None,
    cmap: Colormapping | None = None,
    norm: Norming | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    opacity: Opacities = 0.55,
    **kwargs,
) -> Dots:
    """Paint points as discs ``size`` mm across.

    :param size: diameter in mm, one value or one per point, or a column
        of ``data``
    :param c: values to colour the points by, in place of ``color``: one
        number per point, or a column of ``data``. ``cmap`` and ``norm``
        map them to colours, as :meth:`matplotlib.axes.Axes.scatter` maps
        its ``c``, and ``fig.colorbar()`` takes the layer and shows the
        colours at the points' typical opacity, the median of ``opacity``.
        Points with a missing value are not painted, unless the colormap
        has a colour for them (``cmap.with_extremes(bad=...)``)
    :param color: one colour, or one per point, or a column of ``data``
        holding colours; the axes' next colour by default, as
        :meth:`matplotlib.axes.Axes.scatter`
    :param cmap: the colormap, or its name; ``rcParams["image.cmap"]`` by
        default
    :param norm: the norm that scales the values to the colormap, or the
        name of a scale, such as ``"log"``
    :param vmin, vmax: the values at the ends of the colormap; the least
        and greatest of ``c`` by default
    :param opacity: typical opacity, one value or one per point, or a column
        of ``data``
    :param kwargs: the arguments of :class:`Dots`
    """
    check_axes(ax, "scatter")
    x, y = _xy(ax, x, y, data)
    if isinstance(size, str):
        if data is None:
            msg = f"size {size!r} names a column, but there is no data"
            raise ValueError(msg)
        size = np.asarray(column(size, data, "size"), dtype=np.float64)
    props = colour_mapping(c, color, data, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax)
    if not props:
        props["color"] = _next_fill_colour(ax, _from_data(color, data, "color"))
    opacity = _from_data(opacity, data, "opacity")
    return _add(ax, Dots(x, y, opacity=opacity, size=size, **kwargs, **props))


def smooth(
    ax: Axes,
    x: Values,
    y: Values,
    *,
    data: Data = None,
    method: Literal["linear", "loess"] = "linear",
    ci: float | None = 95,
    span: float = 0.75,
    n: int = 100,
    color: ColorType | None = None,
    opacity: float = 0.7,
    band_opacity: float = 0.3,
    **kwargs,
) -> Smooth:
    """Paint a fitted line through the points, over its confidence band.
    Points with a missing value are dropped.

    :param method: ``"linear"``, a straight line by least squares, as
        seaborn's ``regplot()`` fits; or ``"loess"``, local regression as
        R's ``loess()``, which needs scikit-misc
        (``uv add "aquarelle[smooth]"`` or
        ``pip install "aquarelle[smooth]"``)
    :param ci: the confidence level of the band, in percent, as seaborn's
        ``ci``; ``None`` for no band
    :param span: the share of the points each local fit uses, for loess
    :param n: how many points the line is evaluated at, across the range of
        ``x``
    :param color: colour of the line and band; the axes' next colour by
        default
    :param opacity: typical opacity of the line
    :param band_opacity: typical opacity of the band
    :param kwargs: the arguments of :class:`Smooth`
    """
    check_axes(ax, "smooth")
    if method not in _stats.METHODS:
        msg = f"method must be one of {sorted(_stats.METHODS)}, not {method!r}"
        raise ValueError(msg)
    if ci is not None and (isinstance(ci, bool) or not 0 < ci < 100):
        msg = f"ci must be a percentage between 0 and 100, or None, not {ci!r}"
        raise ValueError(msg)
    n = _stats.whole(n, "n")
    x, y = _xy(ax, x, y, data)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(np.unique(x)) < 2:
        msg = "smooth needs at least two different x"
        raise ValueError(msg)
    se = ci is not None
    options = {"se": se, "level": ci / 100 if se else 0.95}
    if method == "loess":
        options["span"] = span
    fit = _stats.METHODS[method](x, y, _stats.smooth_grid(x, n), **options)
    line = np.column_stack([fit.x, fit.y])
    band = None
    if se and fit.ymin is not None:
        band = _ribbon(fit.x, fit.ymin, fit.ymax)
    color = _next_line_colour(ax, color)
    smoothed = Smooth(
        line, band, color, opacity, band_opacity=band_opacity, key_band=se, **kwargs
    )
    return _add(ax, smoothed)
