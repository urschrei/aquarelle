"""Columns of data frames, through narwhals, and plain arrays."""

from __future__ import annotations

import narwhals as nw
import numpy as np


def _frame(data):
    """Return ``data`` as a narwhals data frame, or ``None`` if it is not one."""
    frame = nw.from_native(data, eager_only=True, pass_through=True)
    return frame if isinstance(frame, nw.DataFrame) else None


def has_column(data, name: str) -> bool:
    """Whether ``name`` is a column of ``data``."""
    frame = _frame(data)
    if frame is not None:
        return name in frame.columns
    try:
        return name in data
    except TypeError:
        return False


def column(values, data=None, name: str = "values") -> np.ndarray:
    """Return ``values`` as a 1-D NumPy array.

    ``values`` is a column name of ``data``, a Series, or anything NumPy
    reads. ``data`` is any data frame narwhals reads, such as pandas or
    polars, or, as for Matplotlib's ``data=``, anything indexed by name,
    such as a dict. Dates stay dates and strings stay strings, for
    Matplotlib's units to convert.
    """
    if isinstance(values, str) and data is not None:
        if not has_column(data, values):
            msg = f"{name}: no column {values!r} in data"
            raise KeyError(msg)
        frame = _frame(data)
        values = frame[values] if frame is not None else data[values]
    values = nw.from_native(values, series_only=True, pass_through=True)
    if isinstance(values, nw.Series):
        values = values.to_numpy()
    array = np.asarray(values)
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim != 1:
        msg = f"{name} must be one-dimensional, not of shape {array.shape}"
        raise ValueError(msg)
    return array


def _is_missing(value) -> bool:
    """Whether ``value`` is None, NaN, NaT or pandas' NA."""
    if value is None:
        return True
    try:
        return bool(value != value)  # noqa: PLR0124 (NaN and NaT)
    except TypeError:
        # pandas' NA, whose truth is ambiguous.
        return True


def positions(ax, values, axis: str) -> np.ndarray:
    """Return ``values`` as floats on ``ax``'s ``axis`` ("x" or "y").

    Categories, dates and other units go through Matplotlib's converters, as
    they do for ``ax.bar()``; missing values become NaN.
    """
    values = np.asarray(values)
    if values.dtype == object and values.ndim == 1 and len(values):
        missing = np.fromiter(map(_is_missing, values), bool, len(values))
        if missing.any():
            out = np.full(len(values), np.nan)
            if not missing.all():
                out[~missing] = positions(ax, values[~missing], axis)
            return out
    which = ax.xaxis if axis == "x" else ax.yaxis
    which.update_units(values)
    converted = ax.convert_xunits(values) if axis == "x" else ax.convert_yunits(values)
    return np.asarray(converted, dtype=np.float64)


def lengths(ax, values, starts, converted_starts, axis: str) -> np.ndarray:
    """Return ``values``, lengths from ``starts``, as floats on ``ax``'s
    ``axis``, as ``ax.bar()`` converts its widths and heights: a timedelta
    from a date is a number of days."""
    values = np.asarray(values)
    if values.dtype.kind in "iuf":
        # Numbers are lengths in data units, whatever the starts.
        return values.astype(np.float64).reshape(-1)
    which = ax.xaxis if axis == "x" else ax.yaxis
    convert = ax.convert_xunits if axis == "x" else ax.convert_yunits
    if not which.have_units():
        which.update_units(values)
    converted = _converted_lengths(
        values, starts, np.asarray(converted_starts), convert
    )
    return np.asarray(converted, dtype=np.float64).reshape(-1)


def _first_finite(values):
    """Return the first of ``values`` that is not None, NaN or NaT, or None."""
    for value in values:
        if value is None:
            continue
        try:
            if not np.isscalar(value) or np.isfinite(value):
                return value
        except TypeError:
            # Such as a datetime, which has no NaN.
            return value
    return None


def _converted_lengths(values, starts, converted_starts: np.ndarray, convert):
    """Return lengths that have units, from starts that have units, in the
    axis' units, as Matplotlib's ``bar`` converts them: the converted end
    less the converted start where a length adds to a start, as a
    timedelta to a date; else the length, converted."""
    if converted_starts.size == 0:
        return convert(values)
    try:
        start = _first_finite(np.atleast_1d(starts))
        converted = _first_finite(converted_starts)
        if np.iterable(values):
            return [convert(start + v) - converted for v in values]
        return convert(start + values) - converted
    except (ValueError, TypeError, AttributeError):
        return convert(values)
