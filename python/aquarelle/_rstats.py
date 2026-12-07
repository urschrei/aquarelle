"""R's ``seq(from, to, by)``, ``approx()`` and ``spline()``, as ggwatercolor's
brush strokes use them.

``seq_by`` and, without tied ``x``, the spline match R's results exactly.
``approx`` uses NumPy's interpolation, and ties are averaged in double
precision, so those can differ from R's in the last bit.
"""

from __future__ import annotations

import math

import numpy as np

from aquarelle._core import fmm_spline

_INTEGER_MAX = 2_147_483_647
_EPS = 2.0**-52


def seq_by(start: float, stop: float, by: float) -> np.ndarray:
    """``seq(start, stop, by = by)`` for doubles, as ``seq.default()`` computes it."""
    start, stop, by = float(start), float(stop), float(by)
    if not (math.isfinite(start) and math.isfinite(stop)):
        msg = "start and stop must be finite"
        raise ValueError(msg)
    delta = stop - start
    if delta == 0 and stop == 0:
        return np.array([stop])
    finite_delta = math.isfinite(delta)
    with np.errstate(all="ignore"):
        n = (
            np.float64(delta) / by
            if finite_delta
            else np.float64(stop) / by - np.float64(start) / by
        )
    if not math.isfinite(n):
        if by == 0 and delta == 0:
            return np.array([start])
        msg = "invalid (stop - start) / by"
        raise ValueError(msg)
    if n < 0:
        msg = "wrong sign in by"
        raise ValueError(msg)
    if n > _INTEGER_MAX or n + 1e-10 >= _INTEGER_MAX + 1:
        msg = "by is much too small"
        raise ValueError(msg)
    if finite_delta and abs(delta) / max(abs(stop), abs(start)) < 100 * _EPS:
        return np.array([start])
    k = np.arange(int(n + 1e-10) + 1, dtype=np.float64)
    x = start + k * by if finite_delta else (start / 4 + k * (by / 4)) * 4
    return np.minimum(x, stop) if by > 0 else np.maximum(x, stop)


def regularize(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``regularize.values(x, y, mean)``: drop NaN pairs, sort, average ties."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.shape != y.shape:
        msg = "x and y must have the same length"
        raise ValueError(msg)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if np.any(x[1:] < x[:-1]):
        order = np.argsort(x, kind="stable")
        x, y = x[order], y[order]
    if len(x) > 1 and np.any(x[1:] == x[:-1]):
        # Ties are averaged, as R's ties = mean.
        x, first, counts = np.unique(x, return_index=True, return_counts=True)
        y = np.add.reduceat(y, first) / counts
    return x, y


def approx(x: np.ndarray, y: np.ndarray, xout: np.ndarray) -> np.ndarray:
    """``approx(x, y, xout)$y``: linear interpolation, NaN outside ``x``."""
    x, y = regularize(x, y)
    if len(x) < 2:
        msg = "need at least two non-NaN values to interpolate"
        raise ValueError(msg)
    v = np.asarray(xout, dtype=np.float64)
    return np.interp(v, x, y, left=np.nan, right=np.nan)


def spline(x: np.ndarray, y: np.ndarray, xout: np.ndarray) -> np.ndarray:
    """``spline(x, y, xout = xout)$y``, with R's default FMM end conditions."""
    x, y = regularize(x, y)
    if len(x) == 0:
        msg = "zero non-NaN points"
        raise ValueError(msg)
    return fmm_spline(x, y, np.ascontiguousarray(xout, dtype=np.float64))
