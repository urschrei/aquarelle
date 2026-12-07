"""Noise fields for paint and washes (ggwatercolor's ``noise.R``)."""

from __future__ import annotations

import numpy as np

from aquarelle._r import RSession


def normalise(x: np.ndarray) -> np.ndarray:
    """Divide by the largest absolute value, so values lie in [-1, 1]."""
    peak = np.max(np.abs(x)) if x.size else 0.0
    return x if peak == 0 else x / peak


def _check_size(size: float) -> None:
    if not (np.isfinite(size) and size > 0):
        msg = f"size must be a positive finite number, not {size!r}"
        raise ValueError(msg)


def reach_field(r: RSession, dims: tuple[int, int], size: float) -> np.ndarray:
    """Smooth, low-frequency noise with features about ``size`` cells across."""
    _check_size(size)
    return normalise(r.noise_simplex(dims, 1 / size, fractal="fbm", octaves=4))


def grain_field(r: RSession, dims: tuple[int, int], size: float) -> np.ndarray:
    """Fine noise that imitates pigment settling into paper.

    Simplex noise cannot resolve features of a cell or smaller, so below
    that size the grain is uniform white noise.
    """
    _check_size(size)
    if size <= 1:
        values = r.runif(dims[0] * dims[1], -1, 1)
        if dims[0] == 0:
            # R's matrix(numeric(0), nrow = 0) has no columns either.
            return values.reshape(0, 0)
        # R fills a matrix by column.
        return values.reshape(dims, order="F")
    return normalise(r.noise_simplex(dims, 1 / size, fractal="none"))
