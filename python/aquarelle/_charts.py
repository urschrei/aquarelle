"""Charts in watercolour: bars, areas, densities, lines, dots and smooths.

Each function takes the axes first, as :func:`~aquarelle.fill` does, then
positions as arrays, Series, or column names of ``data`` (any data frame
narwhals reads, such as pandas or polars, or a dict). Categories and dates
go through Matplotlib's units, as they do for ``ax.bar()``. Lengths on the
page are in mm, and the defaults are ggwatercolor's.
"""

from __future__ import annotations

import numpy as np
import shapely
from matplotlib.category import StrCategoryConverter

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
    """Return the outline between ``lo`` and ``hi`` over ``x``, as
    ggwatercolor's ``ribbon_vertices()``: incomplete rows dropped, ``x``
    sorted."""
    keep = np.isfinite(x) & np.isfinite(lo) & np.isfinite(hi)
    x, lo, hi = x[keep], lo[keep], hi[keep]
    order = np.argsort(x, kind="stable")
    x, lo, hi = x[order], lo[order], hi[order]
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


def _categorical(ax, axis: str) -> bool:
    """Whether ``axis`` of ``ax`` holds categories."""
    which = ax.xaxis if axis == "x" else ax.yaxis
    return isinstance(which.get_converter(), StrCategoryConverter)


def bar(
    ax,
    x,
    height=None,
    *,
    data=None,
    width=None,
    bottom=None,
    color="#B9794F",
    alpha=0.5,
    **kwargs,
) -> Paint:
    """Paint vertical bars on ``ax``, as ggwatercolor's ``geom_col_watercolor()``.

    :param x: positions of the bars
    :param height: heights, or ``None`` to count how often each ``x`` occurs,
        as ``geom_bar()`` does
    :param data: a data frame whose columns ``x`` and ``height`` name
    :param width: widths in data units. By default, 0.9 times the smallest
        gap between positions (counting 0 as a position for counts, as
        ``geom_bar()`` does), or 0.9 on an axis of categories.
    :param bottom: where the bars start, one value or one per bar. By
        default, bars at the same position are stacked from 0 in the order
        given, those below 0 downwards, as ggplot2 stacks them.
    :param color: one colour, or one per bar, or a column of ``data``
        holding colours
    :param alpha: typical opacity, one value or one per bar, or a column of
        ``data``
    :param kwargs: the arguments of :class:`~aquarelle.Paint`, and
        ``label`` for a legend
    """
    return _bars(ax, x, height, data, width, bottom, color, alpha, "x", kwargs)


def barh(
    ax,
    y,
    width=None,
    *,
    data=None,
    height=None,
    left=None,
    color="#B9794F",
    alpha=0.5,
    **kwargs,
) -> Paint:
    """Paint horizontal bars on ``ax``; see :func:`bar`.

    :param y: positions of the bars
    :param width: lengths, or ``None`` to count how often each ``y`` occurs
    :param height: thicknesses in data units, by default as :func:`bar`'s
        widths
    :param left: where the bars start; by default, stacked from 0
    """
    return _bars(ax, y, width, data, height, left, color, alpha, "y", kwargs)


def _stacked(at: np.ndarray, length: np.ndarray) -> np.ndarray:
    """Return where each bar starts when bars at the same position are
    stacked in order, those below 0 downwards, as ``position_stack()``."""
    base = np.zeros(len(at))
    ok = np.flatnonzero(np.isfinite(at) & np.isfinite(length))
    _, inverse, counts = np.unique(at[ok], return_inverse=True, return_counts=True)
    tops: dict[tuple[float, bool], float] = {}
    for i in ok[counts[inverse] > 1]:
        key = (at[i], bool(length[i] < 0))
        base[i] = tops.get(key, 0.0)
        tops[key] = base[i] + length[i]
    return base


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


def _bars(ax, at, length, data, thickness, base, color, alpha, along, kwargs):
    across = "y" if along == "x" else "x"
    raw_at = column(at, data, along)
    at = positions(ax, raw_at, along)
    # A position and its float, from which widths with units are measured.
    first = np.flatnonzero(np.isfinite(at))[:1]
    start, converted_start = raw_at[first], at[first]
    counted = length is None
    if counted:
        at, counts = _stats.counts(at)
        length = counts.astype(np.float64)
    n = len(at)
    stack = base is None
    raw_base = np.zeros(1) if stack else column(base, data, "bottom")
    base = _broadcast(positions(ax, raw_base, across), n, "bottom")
    if not counted:
        raw_length = column(length, data, "height")
        if len(raw_length) != n:
            msg = f"positions and lengths must have the same length, not {n} and {len(raw_length)}"
            raise ValueError(msg)
        length = lengths(ax, raw_length, raw_base, base, across)
    if stack:
        base = _stacked(at, length)
    if thickness is None:
        if _categorical(ax, along):
            thickness = 0.9
        else:
            thickness = 0.9 * _stats.resolution(at, zero=counted)
    else:
        thickness = lengths(ax, thickness, start, converted_start, along)
    thickness = _broadcast(thickness, n, "width")
    lo, hi = at - thickness / 2, at + thickness / 2
    end = base + length
    # Bars with a missing position or length are not drawn.
    good = np.isfinite(np.column_stack([lo, hi, base, end])).all(axis=1)
    boxes = np.full(n, shapely.Polygon(), dtype=object)
    steps = 1 if ax.transData.is_separable else _CURVED_STEPS
    boxes[good] = _boxes(lo[good], base[good], hi[good], end[good], along, steps)
    color, alpha = _from_data(color, data, "color"), _from_data(alpha, data, "alpha")
    return _on(ax, Paint(boxes, color, alpha, **kwargs), across, base)


def fill_between(
    ax, x, y1, y2=0, *, data=None, color="#B9794F", alpha=0.5, **kwargs
) -> Paint:
    """Paint the area between ``y1`` and ``y2`` over ``x``, as ggwatercolor
    paints ribbons. Points with a missing value are dropped.

    :param x, y1, y2: arrays, or column names of ``data``; ``y1`` and
        ``y2`` may be one value
    :param kwargs: the arguments of :class:`~aquarelle.Paint`
    """
    x = positions(ax, column(x, data, "x"), "x")
    y1, y2 = (
        _broadcast(positions(ax, column(y, data, name), "y"), len(x), name)
        for y, name in ((y1, "y1"), (y2, "y2"))
    )
    return _add(ax, Paint([_ribbon(x, y2, y1)], color, alpha, **kwargs))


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
    data=None,
    colors=None,
    labels=(),
    alpha=0.5,
    reverse: bool = False,
    **kwargs,
) -> Paint:
    """Paint areas stacked on each other over ``x``, as ggwatercolor's
    ``geom_area_watercolor()`` does by default.

    As ggplot2 stacks areas, each is interpolated at the others' positions
    and where any crosses 0, within its own range; values above 0 are
    stacked upwards from 0 and those below downwards; and the first area is
    outermost. Points with a missing value are dropped.

    :param ys: one series per area
    :param colors: one colour, or one per area; Matplotlib's cycle by default
    :param labels: a legend label per area, from the first
    :param alpha: typical opacity, one value or one per area
    :param reverse: stack the first area innermost, as Matplotlib does
    :param kwargs: the arguments of :class:`~aquarelle.Paint`. The areas
        are painted together, area ``i`` (from 1) with
        ``unit_seed(seed, i)``, as one layer of ggwatercolor paints its
        groups.
    """
    x = positions(ax, column(x, data, "x"), "x")
    k = len(ys)
    series = []
    for i, values in enumerate(ys):
        y = positions(ax, column(values, data, f"ys[{i}]"), "y")
        if len(y) != len(x):
            msg = f"each series must have the length of x, {len(x)}, not {len(y)}"
            raise ValueError(msg)
        keep = np.isfinite(x) & np.isfinite(y)
        series.append((x[keep], y[keep]))
    if colors is None:
        colors = [ax._get_lines.get_next_color() for _ in range(k)]
    colors = _one_or_each(colors, k, "colors")
    alphas = _one_or_each(alpha, k, "alpha")
    labels = [labels] if isinstance(labels, str) else list(labels)
    if len(labels) > k:
        msg = f"labels has {len(labels)} labels for {k} areas"
        raise ValueError(msg)
    areas = _stats.stack_areas(_stats.align_areas(series), reverse=reverse)
    shapes = [shapely.Polygon() if a is None else _ribbon(*a) for a in areas]
    painted = Paint(shapes, colors, alphas, **kwargs)
    keys = [
        Painted(painted, label=label, color=colors[i], alpha=alphas[i])
        for i, label in enumerate(labels)
    ]
    return _on(ax, painted, "y", [0], keys)


def density(
    ax,
    x,
    *,
    data=None,
    weights=None,
    bw="nrd0",
    adjust: float = 1,
    n: int = 512,
    scale: str = "density",
    color="#B9794F",
    alpha=0.5,
    orientation: str = "vertical",
    old_coords: bool = False,
    **kwargs,
) -> Paint:
    """Paint a Gaussian kernel density estimate of ``x`` as an area, as
    ggwatercolor's ``geom_density_watercolor()``, computed as R's
    ``density()``.

    :param x: the sample; missing values are dropped
    :param weights: a weight per value, or ``None`` for equal weights; they
        must be finite and not negative, and are scaled to sum to 1
    :param bw: a bandwidth, or the rule that picks one: ``"nrd0"``
        (Silverman's, R's default) or ``"nrd"`` (Scott's)
    :param adjust: a multiple of the bandwidth
    :param n: how many points the estimate is evaluated at, across the
        range of ``x``
    :param scale: ``"density"``; ``"count"``, the density times the number
        of values; or ``"scaled"``, the density over its maximum
    :param orientation: ``"vertical"`` for a density over x, or
        ``"horizontal"`` for one over y
    :param old_coords: use the grid of R's ``density()`` before R 4.4,
        as R's ``old.coords = TRUE`` does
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
        # Values that are missing go with their weights, as in ggplot2.
        w = _stats.check_weights(w[keep])
    values = values[keep]
    if len(values) < 2:
        msg = "density needs at least 2 values"
        raise ValueError(msg)
    grid, d = _stats.kde(
        values, w, bw=bw, adjust=adjust, n=n, old_coords=bool(old_coords)
    )
    if scale == "count":
        d = d * len(values)
    elif scale == "scaled":
        d = d / d.max()
    band = _ribbon(grid, np.zeros_like(d), d, along=along)
    return _on(
        ax, Paint([band], color, alpha, **kwargs), "y" if along == "x" else "x", 0
    )


def line(
    ax, x, y, *, data=None, color="#4E9DB5", alpha=0.7, width=1.2, **kwargs
) -> Brush:
    """Paint a line through the points in order of ``x`` as one brush
    stroke, as ggwatercolor's ``geom_line_watercolor()``. Points with a
    missing value are dropped.

    :param width: typical width of the stroke in mm
    :param kwargs: the arguments of :class:`~aquarelle.Brush`
    """
    x, y = _xy(ax, x, y, data)
    keep = np.isfinite(x) & np.isfinite(y)
    order = np.argsort(x[keep], kind="stable")
    path = np.column_stack([x[keep][order], y[keep][order]])
    return _add(ax, Brush([path], color, alpha, width=width, **kwargs))


def scatter(
    ax,
    x,
    y,
    *,
    data=None,
    size=POINT_SIZE,
    color="#B9794F",
    alpha=0.55,
    **kwargs,
) -> Dots:
    """Paint points as discs ``size`` mm across, as ggwatercolor's
    ``geom_point_watercolor()``.

    :param size: diameter in mm, one value or one per point, or a column
        of ``data``
    :param color: one colour, or one per point, or a column of ``data``
        holding colours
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
    color, alpha = _from_data(color, data, "color"), _from_data(alpha, data, "alpha")
    return _add(ax, Dots(x, y, color, alpha, size=size, **kwargs))


def smooth(
    ax,
    x,
    y,
    *,
    data=None,
    method: str = "loess",
    se: bool = True,
    level: float = 0.95,
    span: float = 0.75,
    n: int = 80,
    color="#4E9DB5",
    alpha=0.3,
    **kwargs,
) -> Smooth:
    """Paint a smoothed line through the points, over its confidence band,
    as ggwatercolor's ``geom_smooth_watercolor()``. Points with a missing
    value are dropped; with fewer than two distinct ``x``, as in ggplot2,
    nothing is painted.

    :param method: ``"loess"``, local regression as R's ``loess()`` (which
        needs scikit-misc: ``pip install aquarelle[smooth]``), or ``"lm"``,
        a straight line by least squares. ggplot2 uses a GAM for 1000 or
        more points; this uses loess unless told otherwise.
    :param se: paint the confidence band
    :param level: confidence level of the band, between 0 and 1
    :param span: the share of the points each local fit uses, for loess
    :param n: how many points the line is evaluated at, across the range of
        ``x``
    :param color: colour of the line and band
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
    line, band = np.empty((0, 2)), None
    if len(np.unique(x)) >= 2:
        options = {"se": se, "level": level}
        if method == "loess":
            options["span"] = span
        fit = _stats.METHODS[method](x, y, _stats.smooth_grid(x, n), **options)
        line = np.column_stack([fit.x, fit.y])
        if se and fit.ymin is not None:
            band = _ribbon(fit.x, fit.ymin, fit.ymax)
    return _add(ax, Smooth(line, band, color, alpha, se=se, **kwargs))
