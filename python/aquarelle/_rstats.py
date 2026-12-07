"""R's arithmetic where ggwatercolor's results depend on it.

R accumulates ``sum()``, ``mean()``, ``cumsum()``, ``rowSums()`` and
``prod()`` in a C ``long double``: on x86-64, an 80-bit float with a 64-bit
significand. Each step rounds to 64 bits, and the result to a double; that
can differ from summing in doubles. Where NumPy's ``longdouble`` is that
same type (x86-64 Linux), it is used directly; elsewhere every step is
rounded exactly with :class:`fractions.Fraction`. Either way the results
are x86-64 R's.

Also here: ``seq(from, to, by)``, ``approx()`` and ``spline()`` as R
computes them.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from aquarelle._core import fmm_spline

_INTEGER_MAX = 2_147_483_647
_EPS = 2.0**-52

#: Whether NumPy's long double is x87 extended precision.
NATIVE_LONG_DOUBLE = np.finfo(np.longdouble).nmant == 63


def round_long_double(x: Fraction) -> Fraction:
    """Round an exact value to a 64-bit significand, half to even."""
    if x == 0:
        return x
    size = abs(x)
    e = size.numerator.bit_length() - size.denominator.bit_length()
    if size >= Fraction(2) ** e:
        e += 1
    scale = Fraction(2) ** (64 - e)
    rounded = Fraction(round(size * scale)) / scale
    return rounded if x > 0 else -rounded


def _to_double(x: Fraction) -> float:
    try:
        return float(x)
    except OverflowError:
        return math.inf if x > 0 else -math.inf


def long_double_product(a: float, b: float) -> float:
    """``prod(c(a, b))``: multiply in a long double, then round to a double."""
    if not (math.isfinite(a) and math.isfinite(b)) or a == 0 or b == 0:
        return a * b
    return _to_double(round_long_double(Fraction(a) * Fraction(b)))


def long_double_cumsum(x: np.ndarray) -> np.ndarray:
    """``cumsum(x)``: a running long double sum, each value rounded to a double."""
    x = np.asarray(x, dtype=np.float64)
    if NATIVE_LONG_DOUBLE:
        return np.cumsum(x.astype(np.longdouble)).astype(np.float64)
    out = np.empty_like(x)
    total: Fraction | float = Fraction(0)
    for i, term in enumerate(x.tolist()):
        if isinstance(total, float) or not math.isfinite(term):
            # Once infinite or NaN, the sum stays so, as in any precision.
            total = float(total) + term
        else:
            total = round_long_double(total + Fraction(term))
        out[i] = total if isinstance(total, float) else _to_double(total)
    return out


def long_double_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``rowSums(cbind(a, b))``: ``a + b`` in a long double, rounded to a double."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if NATIVE_LONG_DOUBLE:
        return (a.astype(np.longdouble) + b).astype(np.float64)
    out = a + b
    # The two roundings can only disagree near a tie between two doubles.
    error = (a - (out - (out - a))) + (b - (out - a))
    near = np.isfinite(out) & (np.abs(error) >= np.spacing(np.abs(out)) / 8)
    for k in np.flatnonzero(near):
        out[k] = _to_double(
            round_long_double(Fraction(float(a[k])) + Fraction(float(b[k])))
        )
    return out


def r_mean(x: np.ndarray) -> float:
    """``mean(x)`` for doubles: a long double sum, then a correction pass."""
    x = np.asarray(x, dtype=np.float64)
    if NATIVE_LONG_DOUBLE:
        return _mean_native(x)
    if not np.isfinite(x).all():
        return float(np.mean(x))
    return _mean_exact(x)


def _mean_native(x: np.ndarray) -> float:
    n = len(x)
    s = np.longdouble(0)
    for v in x.astype(np.longdouble):
        s += v
    finite = np.isfinite(np.float64(s))
    if finite:
        s /= n
    else:
        # R divides each term as a double here.
        s = np.longdouble(0)
        for v in x:
            s += np.longdouble(v / n)
    if finite and np.isfinite(np.float64(s)):
        t = np.longdouble(0)
        for v in x.astype(np.longdouble):
            t += v - s
        s += t / n
    return float(np.float64(s))


def _mean_exact(x: np.ndarray) -> float:
    n = len(x)
    terms = [Fraction(v) for v in x.tolist()]
    s = Fraction(0)
    for v in terms:
        s = round_long_double(s + v)
    finite = math.isfinite(_to_double(s))
    if finite:
        s = round_long_double(s / n)
    else:
        s = Fraction(0)
        for v in x.tolist():
            s = round_long_double(s + Fraction(v / n))
    if finite and math.isfinite(_to_double(s)):
        t = Fraction(0)
        for v in terms:
            t = round_long_double(t + round_long_double(v - s))
        s = round_long_double(s + round_long_double(t / n))
    return _to_double(s)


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
        # R's ties = mean, in order of first appearance.
        starts = np.flatnonzero(np.concatenate([[True], x[1:] != x[:-1]]))
        ends = np.append(starts[1:], len(x))
        y = np.array([r_mean(y[a:b]) for a, b in zip(starts, ends, strict=True)])
        x = x[starts]
    return x, y


def approx(x: np.ndarray, y: np.ndarray, xout: np.ndarray) -> np.ndarray:
    """``approx(x, y, xout)$y``: linear interpolation, NaN outside ``x``."""
    x, y = regularize(x, y)
    if len(x) < 2:
        msg = "need at least two non-NaN values to interpolate"
        raise ValueError(msg)
    v = np.asarray(xout, dtype=np.float64)
    n = len(x)
    # R bisects to i == j - 1 with x[i] <= v <= x[j].
    i = np.clip(np.searchsorted(x, v, side="right") - 1, 0, n - 2)
    j = i + 1
    with np.errstate(all="ignore"):
        out = y[i] + (y[j] - y[i]) * ((v - x[i]) / (x[j] - x[i]))
    out = np.where(v == x[i], y[i], out)
    out = np.where(v == x[j], y[j], out)
    out = np.where((v < x[0]) | (v > x[-1]), np.nan, out)
    return np.where(np.isnan(v), v, out)


def spline(x: np.ndarray, y: np.ndarray, xout: np.ndarray) -> np.ndarray:
    """``spline(x, y, xout = xout)$y``, with R's default FMM end conditions."""
    x, y = regularize(x, y)
    if len(x) == 0:
        msg = "zero non-NaN points"
        raise ValueError(msg)
    return fmm_spline(x, y, np.ascontiguousarray(xout, dtype=np.float64))
