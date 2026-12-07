"""Charts in watercolour: bars, areas, densities, lines, dots and smooths.

Each function takes the axes first, as :func:`~aquarelle.fill` does, then
positions as arrays, Series, or column names of ``data`` (any data frame
narwhals reads, such as pandas or polars). Categories and dates go through
Matplotlib's units, as they do for ``ax.bar()``. Lengths on the page are in
mm, and the defaults are ggwatercolor's.
"""

from __future__ import annotations

import numpy as np
import shapely

from aquarelle import _stats
from aquarelle._artist import Brush, Paint, _add
from aquarelle._data import column, positions
from aquarelle._marks import POINT_SIZE, Dots, Smooth
from aquarelle._r import unit_seed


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


def _on(ax, artist, axis: str, bases) -> Paint:
    """Add ``artist`` to ``ax``, with no margin past ``bases`` on ``axis``,
    as Matplotlib's bars have."""
    getattr(artist.sticky_edges, axis).extend(
        float(b) for b in np.unique(bases) if np.isfinite(b)
    )
    return _add(ax, artist)


def _broadcast(value, n: int, name: str) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    if value.size == 1:
        return np.full(n, float(value.reshape(-1)[0]))
    if value.shape != (n,):
        msg = f"{name} must be one value or {n}, not of shape {value.shape}"
        raise ValueError(msg)
    return value


def bar(
    ax,
    x,
    height=None,
    *,
    data=None,
    width=None,
    bottom=0,
    color="#B9794F",
    alpha=0.5,
    **kwargs,
) -> Paint:
    """Paint vertical bars on ``ax``, as ggwatercolor's ``geom_col_watercolor()``.

    :param x: positions of the bars
    :param height: heights, or ``None`` to count how often each ``x`` occurs,
        as ``geom_bar()`` does
    :param data: a data frame whose columns ``x`` and ``height`` name
    :param width: widths in data units; 0.9 times the smallest gap between
        positions by default
    :param bottom: where the bars start, one value or one per bar
    :param color: one colour, or one per bar
    :param alpha: typical opacity, one value or one per bar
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
    left=0,
    color="#B9794F",
    alpha=0.5,
    **kwargs,
) -> Paint:
    """Paint horizontal bars on ``ax``; see :func:`bar`.

    :param y: positions of the bars
    :param width: lengths, or ``None`` to count how often each ``y`` occurs
    :param height: thicknesses in data units; 0.9 times the smallest gap
        between positions by default
    :param left: where the bars start
    """
    return _bars(ax, y, width, data, height, left, color, alpha, "y", kwargs)


def _bars(ax, at, length, data, thickness, base, color, alpha, along, kwargs):
    across = "y" if along == "x" else "x"
    at = positions(ax, column(at, data, along), along)
    if length is None:
        at, counts = _stats.counts(at)
        length = counts.astype(np.float64)
    else:
        length = positions(ax, column(length, data, "height"), across)
        if len(length) != len(at):
            msg = f"positions and lengths must have the same length, not {len(at)} and {len(length)}"
            raise ValueError(msg)
    n = len(at)
    if thickness is None:
        thickness = 0.9 * _stats.resolution(at)
    thickness = _broadcast(thickness, n, "width")
    base = _broadcast(base, n, "bottom")
    lo, hi = at - thickness / 2, at + thickness / 2
    end = base + length
    boxes = (
        shapely.box(lo, base, hi, end)
        if along == "x"
        else shapely.box(base, lo, end, hi)
    )
    # Bars with a missing position or length are not drawn.
    bad = ~np.isfinite(np.column_stack([lo, hi, base, end])).all(axis=1)
    boxes[bad] = shapely.Polygon()
    return _on(ax, Paint(boxes, color, alpha, **kwargs), across, base)


def fill_between(
    ax, x, y1, y2=0, *, data=None, color="#B9794F", alpha=0.5, **kwargs
) -> Paint:
    """Paint the area between ``y1`` and ``y2`` over ``x``, as ggwatercolor's
    ``geom_ribbon_watercolor()``. Points with a missing value are dropped.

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


def stackplot(
    ax,
    x,
    *ys,
    data=None,
    colors=None,
    labels=(),
    alpha=0.5,
    baseline: float = 0,
    **kwargs,
) -> list[Paint]:
    """Paint areas stacked on each other over ``x``, as ggwatercolor's
    ``geom_area_watercolor()`` does by default.

    :param ys: one series per area, from the bottom up
    :param colors: one colour per area; Matplotlib's cycle by default
    :param labels: one legend label per area
    :param kwargs: the arguments of :class:`~aquarelle.Paint`; area ``i``
        (from 1) is painted with ``unit_seed(seed, i)``, as one layer of
        ggwatercolor's paints its groups
    """
    x = positions(ax, column(x, data, "x"), "x")
    layers = [positions(ax, column(y, data, "y"), "y") for y in ys]
    if colors is None:
        colors = [ax._get_lines.get_next_color() for _ in layers]
    if len(colors) != len(layers):
        msg = (
            f"colors must have one colour per area, not {len(colors)} for {len(layers)}"
        )
        raise ValueError(msg)
    seed = kwargs.pop("seed", None)
    below = np.full(len(x), float(baseline))
    painted = []
    for i, y in enumerate(layers):
        if len(y) != len(x):
            msg = f"each series must have the length of x, {len(x)}, not {len(y)}"
            raise ValueError(msg)
        # A missing value counts as 0 in the stack, as ggplot2 stacks.
        above = below + np.nan_to_num(y)
        label = labels[i] if i < len(labels) else None
        area = Paint(
            [_ribbon(x, below, above)],
            colors[i],
            alpha,
            seed=None if seed is None else unit_seed(seed, i + 1),
            label=label,
            **kwargs,
        )
        painted.append(_on(ax, area, "y", baseline) if i == 0 else _add(ax, area))
        below = above
    return painted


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
    **kwargs,
) -> Paint:
    """Paint a Gaussian kernel density estimate of ``x`` as an area, as
    ggwatercolor's ``geom_density_watercolor()``.

    :param x: the sample; missing values are dropped
    :param weights: a weight per value, or ``None`` for equal weights
    :param bw: a bandwidth, or the rule that picks one: ``"nrd0"``
        (Silverman's, R's default) or ``"nrd"`` (Scott's)
    :param adjust: a multiple of the bandwidth
    :param n: how many points the estimate is evaluated at, across the
        range of ``x``
    :param scale: ``"density"``; ``"count"``, the density times the number
        of values; or ``"scaled"``, the density over its maximum
    :param orientation: ``"vertical"`` for a density over x, or
        ``"horizontal"`` for one over y
    :param kwargs: the arguments of :class:`~aquarelle.Paint`
    """
    if orientation not in ("vertical", "horizontal"):
        msg = f"orientation must be 'vertical' or 'horizontal', not {orientation!r}"
        raise ValueError(msg)
    along = "x" if orientation == "vertical" else "y"
    values = positions(ax, column(x, data, "x"), along)
    w = None
    if weights is not None:
        w = np.asarray(column(weights, data, "weights"), dtype=np.float64)
        if len(w) != len(values):
            msg = f"weights must have the length of x, {len(values)}, not {len(w)}"
            raise ValueError(msg)
    keep = np.isfinite(values) if w is None else np.isfinite(values) & np.isfinite(w)
    values = values[keep]
    if len(values) < 2:
        msg = "density needs at least 2 values"
        raise ValueError(msg)
    grid, d = _stats.kde(
        values, None if w is None else w[keep], bw=bw, adjust=adjust, n=n
    )
    if scale == "count":
        d = d * len(values)
    elif scale == "scaled":
        d = d / d.max()
    elif scale != "density":
        msg = f"scale must be 'density', 'count' or 'scaled', not {scale!r}"
        raise ValueError(msg)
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

    :param size: diameter in mm, one value or one per point
    :param color: one colour, or one per point
    :param kwargs: the arguments of :class:`Dots`
    """
    x, y = _xy(ax, x, y, data)
    if isinstance(size, str):
        size = np.asarray(column(size, data, "size"), dtype=np.float64)
    if isinstance(color, str) and data is not None and _is_column(color, data):
        color = list(column(color, data, "color"))
    return _add(ax, Dots(x, y, color, alpha, size=size, **kwargs))


def _is_column(name: str, data) -> bool:
    import narwhals as nw  # noqa: PLC0415 (only for data frames)

    frame = nw.from_native(data, eager_only=True, pass_through=True)
    return isinstance(frame, nw.DataFrame) and name in frame.columns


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
    as ggwatercolor's ``geom_smooth_watercolor()``.

    :param method: ``"loess"``, local regression as R's ``loess()`` (which
        needs scikit-misc: ``pip install aquarelle[smooth]``), or ``"lm"``,
        a straight line by least squares. ggplot2 uses a GAM for 1000 or
        more points; this uses loess unless told otherwise.
    :param se: paint the confidence band
    :param level: confidence level of the band
    :param span: the share of the points each local fit uses, for loess
    :param n: how many points the line is evaluated at, across the range of
        ``x``; integers are evaluated at each distinct value instead
    :param color: colour of the line and band
    :param alpha: typical opacity of the band
    :param kwargs: the arguments of :class:`Smooth`
    """
    if method not in _stats.METHODS:
        msg = f"method must be one of {sorted(_stats.METHODS)}, not {method!r}"
        raise ValueError(msg)
    raw_x = column(x, data, "x")
    x, y = _xy(ax, raw_x, y, data)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < 2:
        msg = "smooth needs at least 2 points"
        raise ValueError(msg)
    at = _stats.smooth_grid(raw_x[keep] if raw_x.dtype.kind in "iu" else x, n)
    options = {"se": se, "level": level}
    if method == "loess":
        options["span"] = span
    fit = _stats.METHODS[method](x, y, at, **options)
    band = None
    if se and fit.ymin is not None:
        band = _ribbon(fit.x, fit.ymin, fit.ymax)
    return _add(
        ax,
        Smooth(np.column_stack([fit.x, fit.y]), band, color, alpha, **kwargs),
    )
