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

from aquarelle._core import RRandom, simplex_grid, simplex_points

#: R's ``.Machine$integer.max``.
INTEGER_MAX = 2_147_483_647


def random_seed() -> int:
    """Draw a seed in R's integer range from the operating system."""
    return 1 + secrets.randbelow(INTEGER_MAX)


def unit_seed(seed: int, i: int) -> int:
    """Return the seed of the ``i``-th unit of paint (``i`` counts from 1)."""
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
        if fractal not in {"fbm", "none"}:
            msg = f"fractal must be 'fbm' or 'none', not {fractal!r}"
            raise ValueError(msg)
        rows, cols = dims
        return simplex_grid(
            rows,
            cols,
            self.sample_seed(),
            frequency,
            octaves if fractal == "fbm" else None,
            lacunarity,
            gain,
        )


def gen_simplex(
    x: np.ndarray, y: np.ndarray, *, seed: int, frequency: float = 1.0
) -> np.ndarray:
    """Emulate ambient's ``gen_simplex(x, y, frequency, seed)``."""
    x = np.ascontiguousarray(x, dtype=np.float64).ravel()
    y = np.ascontiguousarray(y, dtype=np.float64).ravel()
    return simplex_points(x, y, frequency, seed)
