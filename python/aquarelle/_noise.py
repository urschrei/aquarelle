"""Noise fields for paint and washes (ggwatercolor's ``noise.R``)."""

from __future__ import annotations

import numpy as np

from aquarelle._r import RSession, simplex_grids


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
    return fields([reach_spec(r, dims, size)])[0]


def grain_field(r: RSession, dims: tuple[int, int], size: float) -> np.ndarray:
    """Fine noise that imitates pigment settling into paper.

    Simplex noise cannot resolve features of a cell or smaller, so below
    that size the grain is uniform white noise.
    """
    return fields([grain_spec(r, dims, size)])[0]


def reach_spec(r: RSession, dims: tuple[int, int], size: float) -> tuple:
    """Draw the seed of :func:`reach_field` now; :func:`fields` computes it."""
    _check_size(size)
    return r.simplex_spec(dims, 1 / size, fractal="fbm", octaves=4, normalise=True)


def grain_spec(r: RSession, dims: tuple[int, int], size: float) -> tuple | np.ndarray:
    """Draw the seed of :func:`grain_field` now, or the white noise itself;
    :func:`fields` computes the rest."""
    _check_size(size)
    if size <= 1:
        values = r.runif(dims[0] * dims[1], -1, 1)
        if dims[0] == 0:
            # R's matrix(numeric(0), nrow = 0) has no columns either.
            return values.reshape(0, 0)
        # R fills a matrix by column.
        return values.reshape(dims, order="F")
    return r.simplex_spec(dims, 1 / size, fractal="none", normalise=True)


def fields(specs: list) -> list[np.ndarray]:
    """Compute the fields of :func:`reach_spec` and :func:`grain_spec`
    together, on several threads; arrays are passed through."""
    grids = iter(simplex_grids([s for s in specs if isinstance(s, tuple)]))
    return [next(grids) if isinstance(s, tuple) else s for s in specs]
