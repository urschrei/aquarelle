"""Statistics of charts, as ggplot2 computes them: counts, densities and
smoothed lines."""

from __future__ import annotations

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


def resolution(x: np.ndarray) -> float:
    """Return the smallest gap between distinct values, as ggplot2's
    ``resolution(x, zero = FALSE)``: gaps under ``sqrt(eps)`` are ignored,
    and integers, a single value or no gap give 1."""
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.integer):
        return 1.0
    x = np.unique(x[np.isfinite(x)].astype(np.float64))
    if len(x) == 0 or _zero_range(x[0], x[-1]):
        return 1.0
    gaps = np.diff(x)
    gaps = gaps[gaps > _TOLERANCE]
    # R's min() of no gaps is Inf, with a warning.
    return float(gaps.min()) if len(gaps) else 1.0


def counts(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the distinct finite values of ``x`` and how often each occurs."""
    x = np.asarray(x, dtype=np.float64)
    return np.unique(x[np.isfinite(x)], return_counts=True)


def _spread(x: np.ndarray) -> float:
    """Return ``min(sd, IQR / 1.34)`` as R's bandwidth rules take it."""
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


def kde(
    x: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    bw="nrd0",
    adjust: float = 1,
    n: int = 512,
    lo: float | None = None,
    hi: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``n`` points from ``lo`` to ``hi`` (the range of ``x`` by
    default) and a Gaussian kernel density estimate at each.

    The density is computed exactly; R's ``density()``, which ggplot2 calls,
    bins the data and convolves by FFT. Weights are normalised to sum to 1.
    """
    x = np.asarray(x, dtype=np.float64)
    if weights is None:
        weights = np.full(len(x), 1 / len(x))
    else:
        weights = np.asarray(weights, dtype=np.float64)
        weights = weights / weights.sum()
    sd = bandwidth(x, bw) * adjust
    # Under the smallest normal double, the density's peak overflows.
    if not sd >= np.finfo(np.float64).tiny:
        msg = f"the bandwidth, {sd}, is too small for a density"
        raise ValueError(msg)
    lo = float(np.min(x)) if lo is None else lo
    hi = float(np.max(x)) if hi is None else hi
    grid = np.linspace(lo, hi, n)
    density = np.zeros(n)
    # A block of the data at a time, to bound memory.
    step = max(1, 2**22 // n)
    for start in range(0, len(x), step):
        # Far from a narrow kernel, z * z overflows to inf, and exp() to 0.
        with np.errstate(over="ignore"):
            z = (grid[:, None] - x[None, start : start + step]) / sd
            density += np.exp(-0.5 * z * z) @ weights[start : start + step]
    return grid, density / (sd * np.sqrt(2 * np.pi))


@dataclass(frozen=True)
class Fit:
    """A smoothed line at ``x``, with a confidence band if one was asked for."""

    x: np.ndarray
    y: np.ndarray
    ymin: np.ndarray | None = None
    ymax: np.ndarray | None = None


def smooth_grid(x: np.ndarray, n: int = 80) -> np.ndarray:
    """Return where ggplot2 evaluates a smooth: each distinct value of
    integers, otherwise ``n`` points across the range."""
    if np.issubdtype(np.asarray(x).dtype, np.integer):
        return np.unique(x).astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    return np.linspace(np.min(x), np.max(x), n)


def fit_lm(x, y, at, *, se: bool = True, level: float = 0.95) -> Fit:
    """Fit ``y ~ x`` by least squares, as R's ``lm()``, and predict at
    ``at`` with a ``level`` confidence band."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    design = np.column_stack([np.ones_like(x), x])
    q, r = np.linalg.qr(design)
    coef = np.linalg.solve(r, q.T @ y)
    new = np.column_stack([np.ones_like(at), at])
    fit = new @ coef
    if not se:
        return Fit(at, fit)
    df = len(x) - 2
    if df <= 0:
        nan = np.full(len(at), np.nan)
        return Fit(at, fit, nan, nan)
    resid = y - design @ coef
    sigma = np.sqrt(resid @ resid / df)
    # sqrt(x0' (X'X)^-1 x0), through R's triangular factor.
    se_fit = sigma * np.linalg.norm(np.linalg.solve(r.T, new.T), axis=0)
    half = se_fit * stats.t.ppf(0.5 + level / 2, df)
    return Fit(at, fit, fit - half, fit + half)


def fit_loess(
    x, y, at, *, se: bool = True, level: float = 0.95, span: float = 0.75
) -> Fit:
    """Fit ``y ~ x`` by local regression, as R's ``loess()``, and predict at
    ``at`` with a ``level`` confidence band.

    Uses scikit-misc, which wraps the same Fortran as R.
    """
    try:
        from skmisc.loess import loess  # noqa: PLC0415 (an optional dependency)
    except ImportError as e:
        msg = (
            "method='loess' needs scikit-misc: install aquarelle[smooth], "
            "or use method='lm'"
        )
        raise ImportError(msg) from e
    model = loess(
        np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), span=span
    )
    model.fit()
    prediction = model.predict(np.asarray(at, dtype=np.float64), stderror=se)
    fit = np.asarray(prediction.values)
    if not se:
        return Fit(at, fit)
    half = np.asarray(prediction.stderr) * stats.t.ppf(0.5 + level / 2, prediction.df)
    return Fit(at, fit, fit - half, fit + half)


METHODS = {"lm": fit_lm, "loess": fit_loess}
