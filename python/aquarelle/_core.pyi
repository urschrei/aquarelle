"""Types of the extension module built from crates/py."""

import numpy as np
from numpy.typing import NDArray

_F64 = NDArray[np.float64]

class RRandom:
    """R's default random number generator after ``set.seed(seed)``."""

    def __init__(self, seed: int) -> None: ...
    def unif_rand(self, n: int) -> _F64: ...
    def runif(self, n: int, min: float = 0.0, max: float = 1.0) -> _F64: ...
    def sample_int(self, n: int) -> int: ...

def simplex_grid(
    rows: int,
    cols: int,
    seed: int,
    frequency: float,
    octaves: int | None = None,
    lacunarity: float = 2.0,
    gain: float = 0.5,
) -> _F64: ...
def simplex_grids(
    specs: list[tuple[int, int, int, float, int | None, float, float, bool]],
    threads: int | None = None,
) -> list[_F64]: ...
def distance_grids(
    masks: list[NDArray[np.bool_]], threads: int | None = None
) -> list[_F64]: ...
def composite_images(
    images: list[tuple[NDArray[np.uint8], int, int]],
    rows: int,
    cols: int,
    threads: int | None = None,
) -> NDArray[np.uint8]: ...
def simplex_points(x: _F64, y: _F64, frequency: float, seed: int) -> _F64: ...
def fmm_spline(x: _F64, y: _F64, xout: _F64) -> _F64: ...
def bilinear_resample(
    z: _F64,
    px: _F64,
    py_: _F64,
    scale_x: float,
    scale_y: float,
    threads: int | None = None,
) -> _F64: ...
def hachure_trace(
    slope: _F64,
    dx: _F64,
    dy: _F64,
    seeds_x: _F64,
    seeds_y: _F64,
    separation: float,
    step: float,
    max_steps: int,
    min_steps: int,
) -> tuple[_F64, _F64, _F64, _F64, _F64, NDArray[np.uint64]]: ...
