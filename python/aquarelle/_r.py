"""R's random number streams, as ggwatercolor draws them.

ggwatercolor runs its noise inside ``withr::with_seed(seed, ...)``: R's
generator is reset with ``set.seed(seed)``, and each call to ambient's
``noise_simplex()`` draws its own seed with ``sample(.Machine$integer.max, 1)``.
:class:`RSession` replays that sequence, so a seed gives the same noise here
as in R.
"""

from __future__ import annotations

import secrets

import numpy as np

from aquarelle._core import RRandom, simplex_points
from aquarelle._core import simplex_grids as _simplex_grids

#: R's ``.Machine$integer.max``.
INTEGER_MAX = 2_147_483_647

#: The most threads noise and distances are computed on; ``None`` for as
#: many as the machine offers, up to 8. Results do not depend on it.
THREADS: int | None = None


def random_seed() -> int:
    """Draw a seed in R's integer range from the operating system."""
    return 1 + secrets.randbelow(INTEGER_MAX)


def unit_seed(seed: int, i: int) -> int:
    """Return the seed of the ``i``-th unit of paint (``i`` counts from 1).

    Equal to R's ``(seed + i - 1) %% .Machine$integer.max`` for R integer
    seeds and ``i`` below 2^52, where R's double arithmetic is exact.
    """
    return (seed + i - 1) % INTEGER_MAX


class RSession:
    """R's global random number generator after ``set.seed(seed)``."""

    def __init__(self, seed: int) -> None:
        self._rng = RRandom(int(seed))

    def runif(self, n: int, min: float = 0.0, max: float = 1.0) -> np.ndarray:
        """Emulate ``runif(n, min, max)``."""
        return self._rng.runif(n, min, max)

    def sample_seed(self) -> int:
        """Emulate ``sample(.Machine$integer.max, 1)``, which ambient uses to pick a seed."""
        return self._rng.sample_int(INTEGER_MAX)

    def noise_simplex(
        self,
        dims: tuple[int, int],
        frequency: float,
        *,
        fractal: str = "fbm",
        octaves: int = 3,
        lacunarity: float = 2.0,
        gain: float = 0.5,
    ) -> np.ndarray:
        """Emulate ambient's ``noise_simplex(dims, frequency, fractal, octaves, ...)``.

        :param fractal: ``"fbm"`` or ``"none"``
        """
        spec = self.simplex_spec(
            dims,
            frequency,
            fractal=fractal,
            octaves=octaves,
            lacunarity=lacunarity,
            gain=gain,
        )
        return simplex_grids([spec])[0]

    def simplex_spec(
        self,
        dims: tuple[int, int],
        frequency: float,
        *,
        fractal: str = "fbm",
        octaves: int = 3,
        lacunarity: float = 2.0,
        gain: float = 0.5,
        normalise: bool = False,
    ) -> tuple:
        """Draw the seed of :meth:`noise_simplex` now, and return the grid
        to compute later with :func:`simplex_grids`.

        :param normalise: divide the grid by its largest absolute value,
            unless that is 0
        """
        if fractal not in {"fbm", "none"}:
            msg = f"fractal must be 'fbm' or 'none', not {fractal!r}"
            raise ValueError(msg)
        rows, cols = dims
        return (
            rows,
            cols,
            self.sample_seed(),
            frequency,
            octaves if fractal == "fbm" else None,
            lacunarity,
            gain,
            normalise,
        )


def simplex_grids(specs: list[tuple]) -> list[np.ndarray]:
    """Compute grids of noise from :meth:`RSession.simplex_spec`, together,
    on up to :data:`THREADS` threads."""
    return _simplex_grids(specs, THREADS)


def gen_simplex(
    x: np.ndarray,
    y: np.ndarray | float | None = None,
    *,
    seed: float,
    frequency: float = 1.0,
) -> np.ndarray:
    """Emulate ambient's ``gen_simplex(x, y, frequency, seed)``.

    As in R, ``y=None`` means 0, a single ``x`` or ``y`` is repeated to the
    other's length, and a fractional seed is truncated toward zero.
    """
    x = np.atleast_1d(np.asarray(x, dtype=np.float64)).ravel()
    y = np.atleast_1d(np.asarray(0.0 if y is None else y, dtype=np.float64)).ravel()
    n = max(x.size, y.size)
    if x.size == 1:
        x = np.repeat(x, n)
    if y.size == 1:
        y = np.repeat(y, n)
    if x.size != y.size:
        msg = "x and y must have the same length, or length 1"
        raise ValueError(msg)
    return simplex_points(
        np.ascontiguousarray(x), np.ascontiguousarray(y), frequency, _as_integer(seed)
    )


def _as_integer(value: float) -> int:
    """Convert like R's ``as.integer()``: truncate, and refuse NA or overflow."""
    if not np.isfinite(value) or abs(value) >= INTEGER_MAX + 1:
        msg = f"{value!r} is not an R integer"
        raise ValueError(msg)
    return int(value)
