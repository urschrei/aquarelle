"""Statistics of charts: kernel densities, by SciPy as seaborn computes
them, and smoothed lines with their confidence bands."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import stats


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


#: R's rules for the bandwidth, which ``bw_method`` may name.
R_BANDWIDTHS = {"nrd0": bw_nrd0, "nrd": bw_nrd}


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
    bw_method="scott",
    bw_adjust: float = 1,
    gridsize: int = 200,
    cut: float = 3,
    clip: tuple[float | None, float | None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``gridsize`` points and a Gaussian kernel density estimate at
    each, by SciPy's :class:`~scipy.stats.gaussian_kde`, as seaborn's
    ``kdeplot()`` computes it.

    ``bw_method`` is as SciPy's, or one of R's rules, ``"nrd0"`` or
    ``"nrd"``, for the bandwidth itself. The grid runs ``cut`` bandwidths
    past the values at each end, within ``clip``, either of whose ends may
    be ``None``.
    """
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        msg = "x must be finite"
        raise ValueError(msg)
    if len(x) < 2 or np.ptp(x) == 0:
        msg = "a density needs at least two different values"
        raise ValueError(msg)
    gridsize = whole(gridsize, "gridsize", low=2)
    if not (np.isfinite(bw_adjust) and bw_adjust > 0):
        msg = f"bw_adjust must be positive and finite, not {bw_adjust}"
        raise ValueError(msg)
    if not (np.isfinite(cut) and cut >= 0):
        msg = f"cut must be at least 0 and finite, not {cut}"
        raise ValueError(msg)
    if weights is not None:
        weights = check_weights(weights)
    if isinstance(bw_method, str):
        names = ["scott", "silverman", *R_BANDWIDTHS]
        if bw_method not in names:
            msg = f"bw_method must be a number, a function or one of {names}, not {bw_method!r}"
            raise ValueError(msg)
        if bw_method in R_BANDWIDTHS:
            # SciPy takes a multiple of the values' standard deviation, as
            # it weighs them.
            sd = np.sqrt(np.cov(x, aweights=weights))
            bw_method = R_BANDWIDTHS[bw_method](x) / sd
    estimate = stats.gaussian_kde(x, bw_method, weights)
    estimate.set_bandwidth(estimate.factor * bw_adjust)
    bw = float(np.sqrt(estimate.covariance.squeeze()))
    # As seaborn's, either end of clip may be None, for none.
    lo, hi = (None, None) if clip is None else clip
    lo = -np.inf if lo is None else float(lo)
    hi = np.inf if hi is None else float(hi)
    grid = np.linspace(
        max(x.min() - bw * cut, lo), min(x.max() + bw * cut, hi), gridsize
    )
    return grid, estimate(grid)


@dataclass(frozen=True)
class Fit:
    """A smoothed line at ``x``, with a confidence band if one was asked for."""

    x: np.ndarray
    y: np.ndarray
    ymin: np.ndarray | None = None
    ymax: np.ndarray | None = None


def smooth_grid(x: np.ndarray, n: int = 100) -> np.ndarray:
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
            "or use method='linear'"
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


METHODS = {"linear": fit_lm, "loess": fit_loess}
