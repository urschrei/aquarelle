"""Painted fills (ggwatercolor's ``paint.R`` and ``paint-grob.R``).

All lengths are in cells.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from aquarelle._colour import colour_bytes
from aquarelle._noise import grain_field, reach_field
from aquarelle._r import RSession, random_seed
from aquarelle._raster import Frame, distance_field


def clamp(x: np.ndarray, lower: float = 0.0, upper: float = 1.0) -> np.ndarray:
    """Limit values to ``[lower, upper]``, keeping NaN, as R's ``pmax(pmin(x, upper), lower)``."""
    return np.maximum(np.minimum(x, upper), lower)


def check_number(
    name: str,
    value: float,
    *,
    low: float = 0.0,
    high: float = np.inf,
    open_low: bool = False,
) -> None:
    """Refuse a value that is not a finite number in range."""
    ok = (
        np.isfinite(value)
        and (value > low if open_low else value >= low)
        and value <= high
    )
    if not ok:
        bound = f"greater than {low}" if open_low else f"at least {low}"
        upper = "" if np.isinf(high) else f" and at most {high}"
        msg = f"{name} must be a finite number {bound}{upper}, not {value!r}"
        raise ValueError(msg)


def check_mask(mask: np.ndarray) -> np.ndarray:
    """Return ``mask`` as a 2-D boolean array, or refuse it."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != bool:
        msg = "mask must be a 2-D boolean array"
        raise TypeError(msg)
    return mask


def session(seed: int | None) -> RSession:
    """Start R's generator from ``seed``, or from a random seed if it is ``None``."""
    return RSession(random_seed() if seed is None else seed)


def paint_alpha(
    mask: np.ndarray,
    *,
    alpha: float = 0.5,
    pooling: float = 0.25,
    pooling_size: float = 120,
    rim: float = 0.25,
    rim_width: float = 5,
    wobble: float = 4,
    wobble_size: float = 25,
    granulation: float = 0.35,
    grain_size: float = 3,
    seed: int | None = None,
) -> np.ndarray:
    """Return the opacity of a painted fill of ``mask``, between 0 and 1.

    Low-frequency noise moves the paint's edge off the shape's edge and
    varies how much pigment pools; a rim of extra pigment lines the edge,
    and fine noise adds grain.

    :param alpha: typical opacity
    :param pooling: variation in opacity across the fill; 0 is flat
    :param pooling_size: feature size of that variation
    :param rim: extra opacity at the edge
    :param rim_width: distance over which the rim fades
    :param wobble: how far the paint's edge strays from the shape's
    :param wobble_size: feature size of the strays
    :param granulation: strength of the grain; 0 is none
    :param grain_size: feature size of the grain
    :param seed: an R integer seed, or ``None`` for a random one
    """
    mask = check_mask(mask)
    check_number("alpha", alpha, high=1)
    check_number("pooling", pooling)
    check_number("pooling_size", pooling_size, open_low=True)
    check_number("rim", rim)
    check_number("rim_width", rim_width, open_low=True)
    check_number("wobble", wobble)
    check_number("wobble_size", wobble_size, open_low=True)
    check_number("granulation", granulation)
    check_number("grain_size", grain_size, open_low=True)

    r = session(seed)
    edge = reach_field(r, mask.shape, wobble_size)
    pool = reach_field(r, mask.shape, pooling_size)
    grain = grain_field(r, mask.shape, grain_size)

    # The signed distance is negative inside the paint; its edge is softened
    # over about two cells, and a rim of pigment fades in from it.
    signed = distance_field(mask) - distance_field(~mask) + wobble * edge
    coverage = clamp(0.5 - signed / 2)
    body = alpha * (1 + pooling * pool)
    rim_alpha = rim * np.exp(-np.maximum(-signed, 0) / rim_width)
    return clamp(coverage * (body + rim_alpha) * (1 + granulation * grain))


@dataclass(frozen=True)
class Layer:
    """Opacities to paint in one colour, over the cells of ``window``."""

    alpha: np.ndarray
    colour: object
    window: Frame


@dataclass(frozen=True)
class Blend:
    """Layers multiplied together: RGBA values in [0, 1] over a block of cells.

    ``rows`` and ``cols`` are the block's ``[start, stop)`` in the frame.
    """

    rgba: np.ndarray
    rows: tuple[int, int]
    cols: tuple[int, int]


def multiply_layers(layers: Sequence[Layer]) -> Blend:
    """Blend layers as transparent paint: each lets through a share of light.

    The result has one opacity, as much as its darkest channel needs, and the
    colour that gives the same result over white.
    """
    if not layers:
        msg = "multiply_layers needs at least one layer"
        raise ValueError(msg)
    row0 = min(layer.window.row_start for layer in layers)
    row1 = max(layer.window.row_start + layer.window.rows for layer in layers)
    col0 = min(layer.window.col_start for layer in layers)
    col1 = max(layer.window.col_start + layer.window.cols for layer in layers)

    through = np.ones((row1 - row0, col1 - col0, 3))
    for layer in layers:
        w = layer.window
        alpha = np.asarray(layer.alpha, dtype=np.float64)
        if alpha.shape != w.shape:
            msg = f"layer alpha has shape {alpha.shape}, but its window is {w.shape}"
            raise ValueError(msg)
        rows = slice(w.row_start - row0, w.row_start - row0 + w.rows)
        cols = slice(w.col_start - col0, w.col_start - col0 + w.cols)
        channels = colour_bytes([layer.colour])[0] / 255
        for c in range(3):
            through[rows, cols, c] *= 1 - alpha * (1 - channels[c])

    clear = np.minimum(np.minimum(through[..., 0], through[..., 1]), through[..., 2])
    opacity = 1 - clear
    painted = opacity > 0
    colour = np.zeros_like(through)
    for c in range(3):
        colour[..., c][painted] = (through[..., c][painted] - clear[painted]) / opacity[
            painted
        ]
    rgba = np.concatenate([clamp(colour), clamp(opacity)[..., None]], axis=2)
    return Blend(rgba=rgba, rows=(row0, row1), cols=(col0, col1))


def paint_units(fill: Sequence, alpha: Sequence[float], by: str) -> list[list[int]]:
    """Group shapes (0-based indices) into units painted together, in order.

    :param by: ``"feature"`` paints each shape on its own; ``"fill"`` paints
        shapes that share a colour and opacity together
    """
    if by == "feature":
        return [[i] for i in range(len(fill))]
    if by != "fill":
        msg = f"by must be 'feature' or 'fill', not {by!r}"
        raise ValueError(msg)
    units: dict[tuple, list[int]] = {}
    for i, (colour, a) in enumerate(zip(fill, alpha, strict=True)):
        # R keys units by paste(fill, alpha), which writes alpha to 15
        # significant digits (and -0 as 0).
        units.setdefault((colour, f"{float(a) + 0.0:.15g}"), []).append(i)
    return list(units.values())
