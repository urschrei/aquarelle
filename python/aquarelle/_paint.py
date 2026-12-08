"""Painted fills (ggwatercolor's ``paint.R`` and ``paint-grob.R``).

All lengths are in cells.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from aquarelle._colour import colour_bytes
from aquarelle._noise import fields, grain_spec, reach_spec
from aquarelle._r import INTEGER_MAX, RSession, random_seed, unit_seed
from aquarelle._raster import Frame, distance_fields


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


def check_seed(seed) -> int:
    """Return ``seed`` as an int, or a random seed if it is ``None``."""
    if seed is None:
        return random_seed()
    if (
        isinstance(seed, bool)
        or not float(seed).is_integer()
        or abs(seed) > INTEGER_MAX
    ):
        msg = f"seed must be a whole number between -{INTEGER_MAX} and {INTEGER_MAX}, not {seed!r}"
        raise ValueError(msg)
    return int(seed)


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
    :param seed: an ``int`` that fixes the noise, between -(2**31 - 1) and
        2**31 - 1: the same seed paints the same layer, as it does in
        ggwatercolor; or ``None`` for a random one
    """
    mask = check_mask(mask)
    check_number("alpha", alpha, high=1)
    (opacity,) = paint_alphas(
        [mask],
        [alpha],
        [seed],
        pooling=pooling,
        pooling_size=pooling_size,
        rim=rim,
        rim_width=rim_width,
        wobble=wobble,
        wobble_size=wobble_size,
        granulation=granulation,
        grain_size=grain_size,
    )
    return opacity


#: The most cells of fills computed at once: about 50 bytes each.
BATCH_CELLS = 1 << 20


def paint_alphas(
    masks: Sequence[np.ndarray],
    alphas: Sequence[float],
    seeds: Sequence[int | None],
    *,
    pooling: float,
    pooling_size: float,
    rim: float,
    rim_width: float,
    wobble: float,
    wobble_size: float,
    granulation: float,
    grain_size: float,
    edges: Sequence[np.ndarray] | None = None,
) -> Iterator[np.ndarray]:
    """Yield :func:`paint_alpha` of each mask, with its own opacity and seed.

    Fills are computed in batches, the noise and distances of a batch
    together on several threads; the opacities are the same.

    :param edges: a field per mask, of its shape, that moves the edge in
        place of the mask's own noise; the other noise stays as it is
    """
    check_number("pooling", pooling)
    check_number("pooling_size", pooling_size, open_low=True)
    check_number("rim", rim)
    check_number("rim_width", rim_width, open_low=True)
    check_number("wobble", wobble)
    check_number("wobble_size", wobble_size, open_low=True)
    check_number("granulation", granulation)
    check_number("grain_size", grain_size, open_low=True)
    look = {
        "pooling": pooling,
        "rim": rim,
        "rim_width": rim_width,
        "wobble": wobble,
        "granulation": granulation,
    }
    if edges is not None and len(edges) != len(masks):
        msg = f"edges has {len(edges)} fields for {len(masks)} masks"
        raise ValueError(msg)
    batch, cells = [], 0
    for i, (unit, alpha, seed) in enumerate(zip(masks, alphas, seeds, strict=True)):
        mask = check_mask(unit)
        check_number("alpha", alpha, high=1)
        if batch and cells + mask.size > BATCH_CELLS:
            yield from _paint_batch(batch, look)
            batch, cells = [], 0
        # The draws, in R's order. The edge is drawn when it is given, too,
        # so that the other draws stay the same.
        r = session(seed)
        edge = reach_spec(r, mask.shape, wobble_size)
        if edges is not None:
            edge = np.asarray(edges[i], dtype=np.float64)
            if edge.shape != mask.shape:
                msg = f"edge field has shape {edge.shape}, but its mask is {mask.shape}"
                raise ValueError(msg)
        noise = [
            edge,
            reach_spec(r, mask.shape, pooling_size),
            grain_spec(r, mask.shape, grain_size),
        ]
        batch.append((mask, alpha, noise))
        cells += mask.size
    yield from _paint_batch(batch, look)


def band_edges(
    windows: Sequence[Frame], firsts: Sequence[int], seed: int, size: float
) -> list[np.ndarray]:
    """Return the edge noise of contour bands, one field per window.

    All bands take one field, cut to each window. Its sign alternates with
    the index of the band (``firsts``): neighbouring bands, which meet at
    one level, move the contour between them together, and no paper shows
    between them, nor do they overlap.

    :param windows: the windows of the bands, cut from one frame
    :param firsts: the index of each band, or of the first band of a unit
    :param seed: the layer's seed; the field takes the seed before its first
        unit's
    :param size: feature size of the strays
    """
    if not windows:
        return []
    row0 = min(w.row_start for w in windows)
    row1 = max(w.row_start + w.rows for w in windows)
    col0 = min(w.col_start for w in windows)
    col1 = max(w.col_start + w.cols for w in windows)
    (field,) = fields(
        [reach_spec(session(unit_seed(seed, 0)), (row1 - row0, col1 - col0), size)]
    )
    return [
        (-1.0 if first % 2 else 1.0)
        * field[
            w.row_start - row0 : w.row_start - row0 + w.rows,
            w.col_start - col0 : w.col_start - col0 + w.cols,
        ]
        for w, first in zip(windows, firsts, strict=True)
    ]


def _paint_batch(batch: list, look: dict) -> Iterator[np.ndarray]:
    """Yield the opacities of fills, each ``(mask, alpha, noise)``."""
    noise = iter(fields([spec for _, _, specs in batch for spec in specs]))
    distances = iter(
        distance_fields([m for mask, _, _ in batch for m in (mask, ~mask)])
    )
    for mask, alpha, _ in batch:
        edge, pool, grain = next(noise), next(noise), next(noise)
        inside, outside = next(distances), next(distances)
        yield _paint(inside, outside, edge, pool, grain, alpha=alpha, **look)


def _paint(
    inside: np.ndarray,
    outside: np.ndarray,
    edge: np.ndarray,
    pool: np.ndarray,
    grain: np.ndarray,
    *,
    alpha: float,
    pooling: float,
    rim: float,
    rim_width: float,
    wobble: float,
    granulation: float,
) -> np.ndarray:
    """Return a fill's opacity from the distances to its mask and to the
    cells outside it, and its noise."""
    # The signed distance is negative inside the paint; its edge is softened
    # over about two cells, and a rim of pigment fades in from it.
    signed = inside - outside + wobble * edge
    coverage = clamp(0.5 - signed / 2)
    body = alpha * (1 + pooling * pool)
    rim_alpha = rim * np.exp(-np.maximum(-signed, 0) / rim_width)
    return clamp(coverage * (body + rim_alpha) * (1 + granulation * grain))


@dataclass(frozen=True)
class Layer:
    """Opacities to paint in one colour, over the cells of ``window``."""

    alpha: np.ndarray
    colour: str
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
    colour that gives the same result over white. A clear cell in a layer's
    window has the colour that layer's paint has alone, of the layer whose
    centre is nearest, as in composited images: a resampler that does not
    premultiply by opacity, as Matplotlib's before 3.11, mixes it into the
    paint beside it.
    """
    if not layers:
        msg = "multiply_layers needs at least one layer"
        raise ValueError(msg)
    row0 = min(layer.window.row_start for layer in layers)
    row1 = max(layer.window.row_start + layer.window.rows for layer in layers)
    col0 = min(layer.window.col_start for layer in layers)
    col1 = max(layer.window.col_start + layer.window.cols for layer in layers)

    through = np.ones((row1 - row0, col1 - col0, 3))
    colour = np.zeros_like(through)
    near = np.full(through.shape[:2], np.inf)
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
        # White paint lets all light through, and has no colour of its own.
        low = channels.min()
        if low < 1:
            dy = (np.arange(w.rows) + 0.5) / w.rows - 0.5
            dx = (np.arange(w.cols) + 0.5) / w.cols - 0.5
            distance = np.add.outer(dy * dy, dx * dx)
            nearer = distance <= near[rows, cols]
            near[rows, cols][nearer] = distance[nearer]
            colour[rows, cols][nearer] = (channels - low) / (1 - low)

    clear = np.minimum(np.minimum(through[..., 0], through[..., 1]), through[..., 2])
    opacity = 1 - clear
    painted = opacity > 0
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
