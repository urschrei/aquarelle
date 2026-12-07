"""Charts in watercolour: bars, areas, densities, lines, dots and smooths.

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

import numpy as np
import shapely
from matplotlib import cbook
from matplotlib.figure import Figure

from aquarelle import _stats
from aquarelle._artist import Brush, Paint, Painted, _add
from aquarelle._data import column, has_column, lengths, positions
from aquarelle._marks import POINT_SIZE, Dots, Smooth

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


def _next_fill_colour(ax, color):
    """``color``, or the next of the axes' colours, as Matplotlib's fills
    take it."""
    return ax._get_patches_for_fill.get_next_color() if color is None else color


def _next_line_colour(ax, color):
    """``color``, or the next of the axes' colours, as Matplotlib's lines
    take it."""
    return ax._get_lines.get_next_color() if color is None else color


def bar(
    ax,
    x,
    height,
    width=0.8,
    bottom=None,
    *,
    align: str = "center",
    data=None,
    color=None,
    alpha=0.5,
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
    :param alpha: typical opacity, one value or one per bar, or a column of
        ``data``
    :param kwargs: the arguments of :class:`~aquarelle.Paint`, and
        ``label`` for a legend
    """
    return _bars(ax, x, height, data, width, bottom, align, color, alpha, "x", kwargs)


def barh(
    ax,
    y,
    width,
    height=0.8,
    left=None,
    *,
    align: str = "center",
    data=None,
    color=None,
    alpha=0.5,
    **kwargs,
) -> Paint:
    """Paint horizontal bars on ``ax``, as :meth:`matplotlib.axes.Axes.barh`;
    see :func:`bar`.

    :param y: positions of the bars
    :param width: lengths
    :param height: thicknesses in data units
    :param left: where the bars start; 0 by default
    """
    return _bars(ax, y, width, data, height, left, align, color, alpha, "y", kwargs)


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
    alpha = _from_data(alpha, data, "alpha")
    return _on(ax, Paint(boxes, color, alpha, **kwargs), across, base)


#: Outlines are rounded to this share of their extent on each axis, so
#: that GEOS can make them valid robustly; far below a page's resolution.
_SNAP = 2.0**-40


def _valid(rings: list[np.ndarray]) -> shapely.MultiPolygon:
    """Return the area of ``rings`` as Matplotlib fills them, made valid.

    Matplotlib's outlines cross or touch themselves where an area falls to
    nothing. GEOS makes them valid, but not robustly where coordinates
    differ by many orders of magnitude, so they are first rounded to a fine
    grid over their extent, each axis on its own scale.
    """
    if not rings:
        return shapely.MultiPolygon()
    points = np.concatenate(rings)
    lo, hi = points.min(axis=0), points.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    snapped = [
        shapely.Polygon(np.round((r - lo) / span / _SNAP) * _SNAP) for r in rings
    ]
    # GEOS's linework method keeps every lobe; edges that collapse to lines
    # are left out.
    parts = shapely.get_parts(shapely.get_parts(shapely.make_valid(snapped)))
    polygons = parts[shapely.get_type_id(parts) == shapely.GeometryType.POLYGON]
    return shapely.transform(
        shapely.MultiPolygon(list(polygons)), lambda v: v * span + lo
    )


def _matplotlibs(method: str, *args, **kwargs) -> list[shapely.MultiPolygon]:
    """Return the areas Matplotlib's ``Axes.<method>`` fills, one per
    collection it makes, in data coordinates.

    The shapes are Matplotlib's own: its handling of ``where``,
    ``interpolate``, ``step``, missing values and stacking.
    """
    scratch = Figure().add_subplot()
    result = getattr(scratch, method)(*args, **kwargs)
    collections = result if isinstance(result, list) else [result]
    return [
        _valid([p.vertices for p in c.get_paths() if len(p.vertices) >= 4])
        for c in collections
    ]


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
    ax,
    x,
    y1,
    y2=0,
    where=None,
    interpolate: bool = False,
    step=None,
    *,
    data=None,
    color=None,
    alpha=0.5,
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
    return _between(
        ax, "x", x, y1, y2, where, interpolate, step, data, color, alpha, kwargs
    )


def fill_betweenx(
    ax,
    y,
    x1,
    x2=0,
    where=None,
    interpolate: bool = False,
    step=None,
    *,
    data=None,
    color=None,
    alpha=0.5,
    **kwargs,
) -> Paint:
    """Paint the area between ``x1`` and ``x2`` over ``y``, as
    :meth:`matplotlib.axes.Axes.fill_betweenx`; see :func:`fill_between`."""
    return _between(
        ax, "y", y, x1, x2, where, interpolate, step, data, color, alpha, kwargs
    )


def _one_or_each(values, n: int, name: str) -> list:
    """Return one colour or opacity per area, from one or ``n`` of them."""
    single = isinstance(values, str) or np.ndim(values) == 0
    if not single and np.ndim(values) == 1 and len(values) in (3, 4):
        # An RGB(A) tuple is one colour.
        single = name == "colors" and not isinstance(values[0], str)
    values = [values] * n if single else list(values)
    if len(values) != n:
        msg = f"{name} must be one value or one per area ({n}), not {len(values)}"
        raise ValueError(msg)
    return values


def stackplot(
    ax,
    x,
    *ys,
    labels=(),
    colors=None,
    baseline: str = "zero",
    data=None,
    alpha=0.5,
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
    :param alpha: typical opacity, one value or one per area
    :param kwargs: the arguments of :class:`~aquarelle.Paint`. The areas
        are painted together, area ``i`` (from 1) with
        ``unit_seed(seed, i)``.
    """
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
        colors = [ax._get_lines.get_next_color() for _ in range(k)]
    colors = _one_or_each(colors, k, "colors")
    alphas = _one_or_each(alpha, k, "alpha")
    labels = [labels] if isinstance(labels, str) else list(labels)
    if len(labels) > k:
        msg = f"labels has {len(labels)} labels for {k} areas"
        raise ValueError(msg)
    shapes = _matplotlibs("stackplot", x, *series, baseline=baseline) if k else []
    painted = Paint(shapes, colors, alphas, **kwargs)
    keys = [
        Painted(painted, label=label, color=colors[i], alpha=alphas[i])
        for i, label in enumerate(labels)
    ]
    return _on(ax, painted, "y", [0] if baseline == "zero" else [], keys)


def density(
    ax,
    x,
    *,
    data=None,
    weights=None,
    bw_method="scott",
    bw_adjust: float = 1,
    gridsize: int = 200,
    cut: float = 3,
    clip=None,
    scale: str = "density",
    orientation: str = "vertical",
    color=None,
    alpha=0.5,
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
    :param scale: ``"density"``; ``"count"``, the density times the number
        of values; or ``"scaled"``, the density over its maximum
    :param orientation: ``"vertical"`` for a density over x, or
        ``"horizontal"`` for one over y
    :param color: the axes' next colour by default
    :param kwargs: the arguments of :class:`~aquarelle.Paint`
    """
    if orientation not in ("vertical", "horizontal"):
        msg = f"orientation must be 'vertical' or 'horizontal', not {orientation!r}"
        raise ValueError(msg)
    if scale not in ("density", "count", "scaled"):
        msg = f"scale must be 'density', 'count' or 'scaled', not {scale!r}"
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
    if scale == "count":
        d = d * len(values)
    elif scale == "scaled":
        d = d / d.max()
    band = _ribbon(grid, np.zeros_like(d), d, along=along)
    color = _next_fill_colour(ax, color)
    return _on(
        ax, Paint([band], color, alpha, **kwargs), "y" if along == "x" else "x", 0
    )


def line(ax, x, y, *, data=None, color=None, alpha=0.7, width=1.2, **kwargs) -> Brush:
    """Paint a line through the points in the order given, as
    :meth:`matplotlib.axes.Axes.plot` draws one: a missing value breaks it,
    and each unbroken run is a brush stroke.

    :param color: the axes' next colour by default
    :param width: typical width of the stroke in mm
    :param kwargs: the arguments of :class:`~aquarelle.Brush`
    """
    x, y = _xy(ax, x, y, data)
    runs = cbook.contiguous_regions(np.isfinite(x) & np.isfinite(y))
    paths = [np.column_stack([x[a:b], y[a:b]]) for a, b in runs if b - a >= 2]
    color = _next_line_colour(ax, color)
    return _add(ax, Brush(paths, color, alpha, width=width, **kwargs))


def scatter(
    ax,
    x,
    y,
    *,
    data=None,
    size=POINT_SIZE,
    color=None,
    alpha=0.55,
    **kwargs,
) -> Dots:
    """Paint points as discs ``size`` mm across.

    :param size: diameter in mm, one value or one per point, or a column
        of ``data``
    :param color: one colour, or one per point, or a column of ``data``
        holding colours; the axes' next colour by default, as
        :meth:`matplotlib.axes.Axes.scatter`
    :param alpha: typical opacity, one value or one per point, or a column
        of ``data``
    :param kwargs: the arguments of :class:`Dots`
    """
    x, y = _xy(ax, x, y, data)
    if isinstance(size, str):
        if data is None:
            msg = f"size {size!r} names a column, but there is no data"
            raise ValueError(msg)
        size = np.asarray(column(size, data, "size"), dtype=np.float64)
    color = _next_fill_colour(ax, _from_data(color, data, "color"))
    alpha = _from_data(alpha, data, "alpha")
    return _add(ax, Dots(x, y, color, alpha, size=size, **kwargs))


def smooth(
    ax,
    x,
    y,
    *,
    data=None,
    method: str = "lm",
    se: bool = True,
    level: float = 0.95,
    span: float = 0.75,
    n: int = 100,
    color=None,
    alpha=0.3,
    **kwargs,
) -> Smooth:
    """Paint a fitted line through the points, over its confidence band.
    Points with a missing value are dropped.

    :param method: ``"lm"``, a straight line by least squares, as seaborn's
        ``regplot()`` fits; or ``"loess"``, local regression as R's
        ``loess()``, which needs scikit-misc
        (``pip install aquarelle[smooth]``)
    :param se: paint the confidence band
    :param level: confidence level of the band, between 0 and 1
    :param span: the share of the points each local fit uses, for loess
    :param n: how many points the line is evaluated at, across the range of
        ``x``
    :param color: colour of the line and band; the axes' next colour by
        default
    :param alpha: typical opacity of the band
    :param kwargs: the arguments of :class:`Smooth`
    """
    if method not in _stats.METHODS:
        msg = f"method must be one of {sorted(_stats.METHODS)}, not {method!r}"
        raise ValueError(msg)
    if not 0 < level < 1:
        msg = f"level must be between 0 and 1, not {level}"
        raise ValueError(msg)
    n = _stats.whole(n, "n")
    x, y = _xy(ax, x, y, data)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(np.unique(x)) < 2:
        msg = "smooth needs at least two different x"
        raise ValueError(msg)
    options = {"se": se, "level": level}
    if method == "loess":
        options["span"] = span
    fit = _stats.METHODS[method](x, y, _stats.smooth_grid(x, n), **options)
    line = np.column_stack([fit.x, fit.y])
    band = None
    if se and fit.ymin is not None:
        band = _ribbon(fit.x, fit.ymin, fit.ymax)
    color = _next_line_colour(ax, color)
    return _add(ax, Smooth(line, band, color, alpha, se=se, **kwargs))
