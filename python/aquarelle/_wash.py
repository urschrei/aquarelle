"""Washes around shapes (ggwatercolor's ``wash.R`` and ``wash-grob.R``).

All lengths are in cells, except where a frame gives millimetres.
"""

from __future__ import annotations

import numpy as np

from aquarelle._noise import grain_field, reach_field
from aquarelle._paint import check_mask, check_number, clamp, session
from aquarelle._raster import Frame, distance_field, rasterise

DIRECTIONS = ("out", "in", "both")


def wash_alpha(
    distance: np.ndarray,
    width: float,
    *,
    alpha: float = 0.75,
    fade: float = 1.6,
    roughness: float = 0.6,
    reach_size: float | None = None,
    granulation: float = 0.5,
    grain_size: float = 3,
    seed: int | None = None,
) -> np.ndarray:
    """Return a wash's opacity, between 0 and 1, from distances to a shape.

    The wash is strongest at distance 0 and fades out over about ``width``.

    :param width: nominal reach
    :param alpha: peak opacity, at the shape's edge
    :param fade: exponent of the fade; above 1 keeps pigment near the shape
    :param roughness: variation in reach, from 0 (an even band) to 1
    :param reach_size: feature size of that variation; ``1.75 * width`` by default
    :param granulation: strength of the grain; 0 is none
    :param grain_size: feature size of the grain
    :param seed: an ``int`` that fixes the noise, between -(2**31 - 1) and
        2**31 - 1: the same seed paints the same layer, as it does in
        ggwatercolor; or ``None`` for a random one
    """
    distance = np.asarray(distance, dtype=np.float64)
    if distance.ndim != 2:
        msg = "distance must be a 2-D array"
        raise TypeError(msg)
    if reach_size is None:
        reach_size = 1.75 * width
    check_number("width", width, open_low=True)
    check_number("alpha", alpha, high=1)
    check_number("fade", fade, open_low=True)
    check_number("roughness", roughness, high=1)
    check_number("reach_size", reach_size, open_low=True)
    check_number("granulation", granulation)
    check_number("grain_size", grain_size, open_low=True)

    r = session(seed)
    reach = reach_field(r, distance.shape, reach_size)
    grain = grain_field(r, distance.shape, grain_size)

    local = np.maximum(width * (1 + roughness * reach), np.finfo(np.float64).eps)
    strength = np.maximum(1 - distance / local, 0) ** fade
    return clamp(alpha * strength * (1 + granulation * grain))


def shape_wash_alpha(
    mask: np.ndarray,
    *,
    blocked: np.ndarray | None = None,
    dry: np.ndarray | None = None,
    direction: str = "out",
    **kwargs,
) -> np.ndarray:
    """Return the opacity of a wash around a rasterised shape.

    :param blocked: cells an outward wash must leave bare; the shape by default
    :param dry: land outside the shape; an inward wash is not painted along
        an edge the shape shares with it
    :param direction: ``"out"`` (outside the shape), ``"in"`` or ``"both"``
    :param kwargs: passed to :func:`wash_alpha`
    """
    mask = check_mask(mask)
    if direction not in DIRECTIONS:
        msg = f"direction must be one of {DIRECTIONS}, not {direction!r}"
        raise ValueError(msg)
    blocked = mask if blocked is None else check_mask(blocked)
    land = mask if dry is None else mask | check_mask(dry)
    if direction == "out":
        return _outer(mask, blocked, **kwargs)
    if direction == "in":
        return _inner(mask, land, **kwargs)
    return np.maximum(_outer(mask, blocked, **kwargs), _inner(mask, land, **kwargs))


def _outer(mask: np.ndarray, blocked: np.ndarray, **kwargs) -> np.ndarray:
    alpha = wash_alpha(distance_field(mask), **kwargs)
    alpha[blocked] = 0
    return alpha


def _inner(mask: np.ndarray, land: np.ndarray, **kwargs) -> np.ndarray:
    # The wash fades with the distance from the nearest cell that is not land.
    alpha = wash_alpha(distance_field(~land), **kwargs)
    alpha[~mask] = 0
    return alpha


def dry_cells(
    land: np.ndarray, frame: Frame, tolerance: float = 0.0
) -> np.ndarray | None:
    """Mark the cells of ``frame`` on ``land`` (shapes in mm), or within ``tolerance`` mm of it."""
    land = np.asarray(land, dtype=object).ravel()
    if land.size == 0:
        return None
    dry = rasterise(land, frame)
    if tolerance > 0 and dry.any():
        dry = distance_field(dry) <= tolerance / frame.cell
    return dry
