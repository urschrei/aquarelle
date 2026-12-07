"""Columns of data frames, through narwhals, and plain arrays."""

from __future__ import annotations

import narwhals as nw
import numpy as np


def column(values, data=None, name: str = "values") -> np.ndarray:
    """Return ``values`` as a 1-D NumPy array.

    ``values`` is a column name of ``data`` (any data frame narwhals reads,
    such as pandas or polars), a Series, or anything NumPy reads. Dates stay
    dates and strings stay strings, for Matplotlib's units to convert.
    """
    if isinstance(values, str) and data is not None:
        frame = nw.from_native(data, eager_only=True)
        if values not in frame.columns:
            msg = f"{name}: no column {values!r} in data"
            raise KeyError(msg)
        values = frame[values]
    else:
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


def positions(ax, values, axis: str) -> np.ndarray:
    """Return ``values`` as floats on ``ax``'s ``axis`` ("x" or "y").

    Categories, dates and other units go through Matplotlib's converters, as
    they do for ``ax.bar()``; missing values become NaN.
    """
    which = ax.xaxis if axis == "x" else ax.yaxis
    which.update_units(values)
    converted = ax.convert_xunits(values) if axis == "x" else ax.convert_yunits(values)
    try:
        return np.asarray(converted, dtype=np.float64)
    except (TypeError, ValueError):
        # Object arrays with None.
        return np.array(
            [np.nan if v is None else v for v in converted], dtype=np.float64
        )
