"""Statistics of charts, as ggplot2 computes them: counts, densities and
smoothed lines."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import stats

#: R's ``sqrt(.Machine$double.eps)``.
_TOLERANCE = np.sqrt(np.finfo(np.float64).eps)


def _zero_range(lo: float, hi: float) -> bool:
    """Whether ``lo`` and ``hi`` are equal but for rounding, as scales'
    ``zero_range()``."""
    lo, hi = float(lo), float(hi)
    if lo == hi:
        return True
    m = min(abs(lo), abs(hi))
    return m != 0 and abs(lo - hi) < 1000 * np.finfo(np.float64).eps * m


def resolution(x: np.ndarray, *, zero: bool = False) -> float:
    """Return the smallest gap between distinct values, as ggplot2 4's
    ``resolution(x, zero)``: gaps under ``sqrt(eps)`` are ignored, 0 counts
    as a value with ``zero=True``, and a single value or no gap gives 1.

    Positions reach the statistics as doubles, as ggplot2's scales make
    them, so integers are not special.
    """
    x = np.asarray(x, dtype=np.float64)
    x = np.unique(x[np.isfinite(x)])
    if len(x) == 0 or _zero_range(x[0], x[-1]):
        return 1.0
    if zero:
        x = np.union1d(x, [0.0])
    gaps = np.diff(x)
    gaps = gaps[gaps > _TOLERANCE]
    # R's min() of no gaps is Inf, with a warning.
    return float(gaps.min()) if len(gaps) else 1.0


def counts(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the distinct finite values of ``x`` and how often each occurs."""
    x = np.asarray(x, dtype=np.float64)
    return np.unique(x[np.isfinite(x)], return_counts=True)


def _spread(x: np.ndarray) -> float:
    """Return ``min(sd, IQR / 1.34)`` as R's bandwidth rules take it.

    NumPy's default quantile is R's type 7. Its arithmetic differs from R's
    in the last bits, which shows only where the spread is a millionth of
    the values' size, and is the more accurate there.
    """
    sd = float(np.std(x, ddof=1))
    q1, q3 = np.quantile(x, [0.25, 0.75])
    return min(sd, (q3 - q1) / 1.34)


def bw_nrd0(x: np.ndarray) -> float:
    """Return R's ``bw.nrd0(x)``: Silverman's rule of thumb."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        msg = "need at least 2 points to select a bandwidth"
        raise ValueError(msg)
    sd = float(np.std(x, ddof=1))
    lo = _spread(x)
    # R falls back to the sd, then |x[1]|, then 1, where each is zero.
    for fallback in (sd, abs(x[0]), 1.0):
        if lo:
            break
        lo = fallback
    return 0.9 * lo * len(x) ** -0.2


def bw_nrd(x: np.ndarray) -> float:
    """Return R's ``bw.nrd(x)``: Scott's variation of Silverman's rule."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        msg = "need at least 2 points to select a bandwidth"
        raise ValueError(msg)
    return 1.06 * _spread(x) * len(x) ** -0.2


BANDWIDTHS = {"nrd0": bw_nrd0, "nrd": bw_nrd}


def bandwidth(x: np.ndarray, bw) -> float:
    """Return the bandwidth ``bw`` names (``"nrd0"`` or ``"nrd"``), or
    ``bw`` itself if it is a number."""
    if isinstance(bw, str):
        if bw not in BANDWIDTHS:
            msg = f"bw must be a number or one of {sorted(BANDWIDTHS)}, not {bw!r}"
            raise ValueError(msg)
        return BANDWIDTHS[bw](x)
    bw = float(bw)
    if not (np.isfinite(bw) and bw > 0):
        msg = f"bw must be positive and finite, not {bw}"
        raise ValueError(msg)
    return bw


def bin_dist(x: np.ndarray, w: np.ndarray, lo: float, hi: float, n: int) -> np.ndarray:
    """R's ``BinDist()``: weights shared linearly between the two nearest of
    ``n`` points from ``lo`` to ``hi``, padded with ``n`` zeros."""
    y = np.zeros(2 * n)
    delta = (hi - lo) / (n - 1)
    pos = (x - lo) / delta
    keep = np.isfinite(pos) & (pos >= -1) & (pos < n)
    pos, w = pos[keep], w[keep]
    ix = np.floor(pos).astype(np.int64)
    fx = pos - ix
    # Cells -1 to n - 1: each value gives 1 - fx to its own cell and fx to
    # the next, except to cells -1 and n, which R leaves out.
    own = np.where(ix >= 0, (1 - fx) * w, 0)
    nxt = np.where(ix <= n - 2, fx * w, 0)
    y[:n] += np.bincount(ix + 1, weights=own, minlength=n + 1)[1:]
    y[:n] += np.bincount(ix + 1, weights=nxt, minlength=n + 1)[:n]
    return y


def whole(value, name: str, *, low: int = 1) -> int:
    """Return ``value`` as an int, refusing fractions, bools and values under ``low``."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a whole number, not {value!r}"
        raise TypeError(msg)
    if value < low:
        msg = f"{name} must be at least {low}, not {value}"
        raise ValueError(msg)
    return int(value)


def check_weights(w: np.ndarray) -> np.ndarray:
    """Return weights normalised to sum to 1, refusing those R refuses."""
    w = np.asarray(w, dtype=np.float64)
    if not np.isfinite(w).all():
        msg = "weights must all be finite"
        raise ValueError(msg)
    if (w < 0).any():
        msg = "weights must not be negative"
        raise ValueError(msg)
    total = w.sum()
    if not total > 0:
        msg = "weights must not all be zero"
        raise ValueError(msg)
    return w / total


def kde(
    x: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    bw="nrd0",
    adjust: float = 1,
    n: int = 512,
    lo: float | None = None,
    hi: float | None = None,
    old_coords: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``n`` points from ``lo`` to ``hi`` (the range of ``x`` by
    default) and a Gaussian kernel density estimate at each, as R's
    ``density()`` computes it for ggplot2.

    As R does, the sample is binned onto a grid, convolved with the kernel
    by FFT, and interpolated. ``old_coords=True`` uses the grid of R before
    4.4. Weights are normalised to sum to 1; the bandwidth ignores them.
    """
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        msg = "x must be finite"
        raise ValueError(msg)
    n = whole(n, "n")
    weights = np.full(len(x), 1 / len(x)) if weights is None else check_weights(weights)
    adjust = float(adjust)
    if not (np.isfinite(adjust) and adjust > 0):
        msg = f"adjust must be positive and finite, not {adjust}"
        raise ValueError(msg)
    sd = bandwidth(x, bw) * adjust
    # Under the smallest normal double, the kernel's peak overflows.
    if not sd >= np.finfo(np.float64).tiny:
        msg = f"the bandwidth, {sd}, is too small for a density"
        raise ValueError(msg)
    lo = float(np.min(x)) if lo is None else float(lo)
    hi = float(np.max(x)) if hi is None else float(hi)
    m = max(n, 512)
    if m > 512:
        m = 2 ** math.ceil(math.log2(m))
    left, right = lo - 4 * sd, hi + 4 * sd
    y = bin_dist(x, weights, left, right, m)
    reach = (2 if old_coords else (2 * m - 1) / (m - 1)) * (right - left)
    kernel = np.linspace(0, reach, 2 * m)
    kernel[m + 1 :] = -kernel[m - 1 : 0 : -1]
    # Far out in the tails the square overflows, and the kernel is 0.
    with np.errstate(over="ignore"):
        kernel = stats.norm.pdf(kernel, scale=sd)
    # R's unnormalised inverse FFT, divided by the length: NumPy's ifft.
    smooth = np.fft.ifft(np.fft.fft(y) * np.conj(np.fft.fft(kernel)))
    smooth = np.maximum(0, smooth.real[:m])
    grid = np.linspace(lo, hi, n)
    return grid, np.interp(grid, np.linspace(left, right, m), smooth)


def align_areas(series: list[tuple[np.ndarray, np.ndarray]]) -> list:
    """Put areas on shared positions, as ggplot2's ``stat_align()``.

    Takes ``(x, y)`` per area, finite and in the order given. Each area is
    interpolated at every position of every area, and where any area
    crosses 0, within its own range; then padded with 0 just beyond it.
    Returns ``(x, y)`` per area, or ``None`` for an area with fewer than two
    distinct positions. A single area is returned as it is.
    """
    if len(series) < 2:
        return list(series)
    crossings = []
    for x, y in series:
        # Where the sign changes between neighbours, in the order given.
        i = np.flatnonzero((y[:-1] < 0) != (y[1:] < 0))
        crossings.append(-y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]) + x[i])
    loc = np.unique(np.concatenate([x for x, _ in series] + crossings))
    if len(loc) < 2:
        return [None] * len(series)
    adjust = min(np.ptp(loc) * 0.001, np.diff(loc).min() / 3)
    loc = np.unique(np.concatenate([loc - adjust, loc, loc + adjust]))
    aligned = []
    for x, y in series:
        values, first, counts = np.unique(x, return_index=True, return_counts=True)
        if len(values) < 2:
            aligned.append(None)
            continue
        # Of the values at one position, the first, moved back a little,
        # and the last, as ggplot2 keeps them.
        last = len(x) - 1 - np.unique(x[::-1], return_index=True)[1]
        dup = counts > 1
        xs = np.concatenate([values, values[dup] - adjust])
        ys = np.concatenate([np.where(dup, y[last], y[first]), y[first[dup]]])
        order = np.argsort(xs)
        xs, ys = xs[order], ys[order]
        at = loc[(loc >= xs[0]) & (loc <= xs[-1])]
        aligned.append(
            (
                np.r_[at[0] - adjust, at, at[-1] + adjust],
                np.r_[0.0, np.interp(at, xs, ys), 0.0],
            )
        )
    return aligned


def stack_areas(aligned: list, *, reverse: bool = False) -> list:
    """Stack areas, as ggplot2's ``position_stack()``: at each position,
    values above 0 upwards from 0, those below downwards, the first area
    outermost (innermost with ``reverse=True``).

    Takes ``(x, y)`` per area, or ``None``; returns ``(x, lower, upper)`` per
    area, or ``None``. A single area runs from 0 to its values.
    """
    present = [a for a in aligned if a is not None]
    if len(aligned) == 1 and present:
        x, y = present[0]
        return [(x, np.zeros_like(y), y)]
    if not present:
        return [None] * len(aligned)
    grid = np.unique(np.concatenate([x for x, _ in present]))
    up, down = np.zeros(len(grid)), np.zeros(len(grid))
    stacked = [None] * len(aligned)
    order = range(len(aligned)) if reverse else reversed(range(len(aligned)))
    for j in order:
        if aligned[j] is None:
            continue
        x, y = aligned[j]
        at = np.searchsorted(grid, x)
        below = y < 0
        if len(np.unique(at)) == len(at):
            base = np.where(below, down[at], up[at])
            top = base + y
            up[at[~below]] = top[~below]
            down[at[below]] = top[below]
        else:
            # Padding closer than rounding can tell: each value in turn.
            base, top = np.empty_like(y), np.empty_like(y)
            for i, (a, v) in enumerate(zip(at, y, strict=True)):
                ends = down if v < 0 else up
                base[i] = ends[a]
                top[i] = ends[a] = base[i] + v
        stacked[j] = (x, np.minimum(base, top), np.maximum(base, top))
    return stacked


@dataclass(frozen=True)
class Fit:
    """A smoothed line at ``x``, with a confidence band if one was asked for."""

    x: np.ndarray
    y: np.ndarray
    ymin: np.ndarray | None = None
    ymax: np.ndarray | None = None


def smooth_grid(x: np.ndarray, n: int = 80) -> np.ndarray:
    """Return where ggplot2 evaluates a smooth: ``n`` points across the
    range of ``x``."""
    x = np.asarray(x, dtype=np.float64)
    return np.linspace(np.min(x), np.max(x), n)


def _quantile_t(level: float, df: float) -> float:
    return float(stats.t.ppf(0.5 + level / 2, df))


def fit_lm(x, y, at, *, se: bool = True, level: float = 0.95) -> Fit:
    """Fit ``y ~ x`` by least squares, as R's ``lm()``, and predict at
    ``at`` with a ``level`` confidence band.

    As R's pivoting QR does, the slope is dropped when ``x`` varies by less
    than 1e-7 of its size, and the line is the mean of ``y``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    at = np.asarray(at, dtype=np.float64)
    size = float(np.linalg.norm(x)) or 1.0
    flat = np.linalg.norm(x - x.mean()) < 1e-7 * size
    design = np.ones((len(x), 1)) if flat else np.column_stack([np.ones_like(x), x])
    new = np.ones((len(at), 1)) if flat else np.column_stack([np.ones_like(at), at])
    q, r = np.linalg.qr(design)
    coef = np.linalg.solve(r, q.T @ y)
    fit = new @ coef
    if not se:
        return Fit(at, fit)
    df = len(x) - design.shape[1]
    if df <= 0:
        nan = np.full(len(at), np.nan)
        return Fit(at, fit, nan, nan)
    resid = y - design @ coef
    sigma = np.sqrt(resid @ resid / df)
    # sqrt(x0' (X'X)^-1 x0), through R's triangular factor.
    se_fit = sigma * np.linalg.norm(np.linalg.solve(r.T, new.T), axis=0)
    half = se_fit * _quantile_t(level, df)
    return Fit(at, fit, fit - half, fit + half)


#: The messages of loess's errors (``ehg182()``), which stop R. Its other
#: messages are warnings, after which R carries on.
_LOESS_ERRORS = (
    "Wrong version number",
    "d>dMAX",
    "liv too small",
    "lv too small",
    "Span too small",
    "k>d2MAX",
    "lwork too small",
    "Invalid value",
    "lowstt only",
    "Not enough extra workspace",
    "Zero-width neighborhood",
    "All data on boundary",
    "Extrapolation not allowed",
    "ihat=1",
    "lowesd must",
    "lowesf must",
    "lowesb must",
    "lowesb need",
    "Need setLf",
    "nv>nvmax",
    "nt>20",
    "svddc failed",
    "Did not find edge",
    "Zero-width cell",
    "Trouble descending",
    "Insufficient",
    "Computed trace L was negative",
    "Computed delta was negative",
    "Workspace in loread",
    "Trouble in l2fit",
    "Only constant",
    "degree must be",
    "span is too small",
    "workspace required",
)


class LoessWarning(UserWarning):
    """loess warned, as R's ``loess()`` would; the fit may be poor."""


def _loess_message(error: Exception) -> str:
    message = error.args[0] if error.args else str(error)
    if isinstance(message, bytes):
        message = message.decode(errors="replace")
    return str(message).strip()


def _loess_call(call, *args, **kwargs):
    """Call ``call``, turning loess's warnings into Python's and its errors
    into ``ValueError``; return its result, or ``None`` after a warning
    that left no result."""
    try:
        return call(*args, **kwargs), None
    except ValueError as e:
        message = _loess_message(e)
        if message.startswith(_LOESS_ERRORS):
            msg = f"loess failed: {message}"
            raise ValueError(msg) from None
        return None, message


def fit_loess(
    x, y, at, *, se: bool = True, level: float = 0.95, span: float = 0.75
) -> Fit:
    """Fit ``y ~ x`` by local regression, as R's ``loess()``, and predict at
    ``at`` with a ``level`` confidence band.

    Uses scikit-misc, which wraps the same Fortran as R, with R's defaults.
    Where R's loess only warns, so does this, with :class:`LoessWarning`;
    if the band cannot then be estimated, it is left out.
    """
    try:
        from skmisc.loess import loess  # noqa: PLC0415 (an optional dependency)
    except ImportError as e:
        msg = (
            "method='loess' needs scikit-misc: install aquarelle[smooth], "
            "or use method='lm'"
        )
        raise ImportError(msg) from e
    x = np.asarray(x, dtype=np.float64)
    span = float(span)
    # loess's own check, which scikit-misc makes too late to stop a crash.
    if not (np.isfinite(span) and math.floor(len(x) * span + 1e-5) > 0):
        msg = f"span is too small for {len(x)} points: span * n must be at least 1"
        raise ValueError(msg)
    at = np.asarray(at, dtype=np.float64)
    model = loess(x, np.asarray(y, dtype=np.float64), span=span, trace_hat="exact")
    _, warned = _loess_call(model.fit)
    if warned:
        warnings.warn(f"loess: {warned}", LoessWarning, stacklevel=3)
    prediction, warned = _loess_call(model.predict, at, stderror=se)
    if prediction is None:
        # The band's own local fits warned: draw the line alone.
        warnings.warn(
            f"loess: {warned}; the confidence band is left out",
            LoessWarning,
            stacklevel=3,
        )
        prediction, warned = _loess_call(model.predict, at, stderror=False)
        if prediction is None:
            msg = f"loess failed: {warned}"
            raise ValueError(msg)
        return Fit(at, np.asarray(prediction.values))
    fit = np.asarray(prediction.values)
    if not se:
        return Fit(at, fit)
    half = np.asarray(prediction.stderr) * _quantile_t(level, prediction.df)
    return Fit(at, fit, fit - half, fit + half)


METHODS = {"lm": fit_lm, "loess": fit_loess}
