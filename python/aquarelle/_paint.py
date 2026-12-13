"""Painted fills (ggwatercolor's ``paint.R`` and ``paint-grob.R``).

All lengths are in cells.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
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


#: Marks the end of the given edge fields, which may hold ``None``.
_END = object()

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
    edges: Iterable[np.ndarray | None] | None = None,
) -> Iterator[np.ndarray]:
    """Yield :func:`paint_alpha` of each mask, with its own opacity and seed.

    Fills are computed in batches, the noise and distances of a batch
    together on several threads; the opacities are the same.

    :param edges: a field per mask, in order and of its shape, that moves
        the edge in place of the mask's own noise, or ``None`` to keep its
        own; the other noise stays as it is. The fields are taken one at a
        time, as the masks are painted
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
    given = None if edges is None else iter(edges)
    batch, cells = [], 0
    for unit, alpha, seed in zip(masks, alphas, seeds, strict=True):
        mask = check_mask(unit)
        check_number("alpha", alpha, high=1)
        if batch and cells + mask.size > BATCH_CELLS:
            yield from _paint_batch(batch, look)
            batch, cells = [], 0
        # The draws, in R's order. The edge is drawn when it is given, too,
        # so that the other draws stay the same.
        r = session(seed)
        edge = reach_spec(r, mask.shape, wobble_size)
        if given is not None:
            field = next(given, _END)
            if field is _END:
                msg = "edges has fewer fields than there are masks"
                raise ValueError(msg)
        if given is not None and field is not None:
            edge = np.asarray(field, dtype=np.float64)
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
    if given is not None and next(given, _END) is not _END:
        msg = "edges has more fields than there are masks"
        raise ValueError(msg)
    yield from _paint_batch(batch, look)


def alternate_edges(
    windows: Sequence[Frame], parities: Sequence[int], seed: int, size: float
) -> Iterator[np.ndarray]:
    """Yield the edge noise of shapes whose neighbours have the opposite
    parity, one field per window.

    All shapes take one field, cut to each window: an even shape takes the
    field, an odd shape its negative. Where an even and an odd shape meet,
    both sides of the border move together, and no paper shows between
    them, nor do they overlap. Contour bands, numbered from the lowest, and
    the cells of a grid, coloured as a checkerboard, are such shapes; in a
    grid, the four cells at a corner also meet with no paper between them.

    :param windows: the windows of the shapes, cut from one frame
    :param parities: an integer for each shape, whose parity gives its sign
    :param seed: the layer's seed; the field takes the seed before its first
        unit's
    :param size: feature size of the strays
    """
    if not windows:
        return
    span = _Span.of(windows)
    (field,) = fields([reach_spec(session(unit_seed(seed, 0)), span.shape, size)])
    for w, parity in zip(windows, parities, strict=True):
        yield (-1.0 if parity % 2 else 1.0) * field[span.cut(w)]


def shared_edges(
    windows: Sequence[Frame],
    masks: Sequence[np.ndarray],
    seed: int,
    size: float,
    turn: float,
) -> Iterator[np.ndarray | None]:
    """Yield the edge noise of shapes that share borders, one field per
    window, or ``None`` for a shape with no other shape in its window,
    which keeps its own noise.

    Along the border of shapes ``i`` and ``j``, ``i`` before ``j``, ``i``
    takes a field and ``j`` its negative, so that both sides of the border
    move together: no paper shows between them, nor do they overlap. A cell
    takes the sign that the nearer of the shapes before and after its own
    calls for. Where the two are about as near, within ``turn``, the field
    turns from one sign to the other through a second field, so that the
    edge strays as far there as elsewhere. Where three shapes meet, the
    borders move together from about ``turn`` away from the point.

    Each shape's sign comes from two distances in its own window, to the
    shapes before it and to those after it, found on a grid of which shape
    covers each cell. The work grows with the cells of the windows, not
    with the number of pairs of shapes.

    :param windows: the windows of the shapes, cut from one frame
    :param masks: the cells of each window that its shape covers
    :param seed: the layer's seed; the fields take the seed before its first
        unit's
    :param size: feature size of the strays
    :param turn: distance over which the field turns from one sign to the
        other, in cells
    """
    if not windows:
        return
    span = _Span.of(windows)
    # Which shape covers each cell, or -1; a later shape covers an earlier.
    owner = np.full(span.shape, -1, dtype=np.int32)
    for i, (w, mask) in enumerate(zip(windows, masks, strict=True)):
        owner[span.cut(w)][mask] = i
    # Whether another shape covers any cell of each shape's window.
    near = []
    for i, w in enumerate(windows):
        covered = owner[span.cut(w)]
        near.append(bool(((covered >= 0) & (covered != i)).any()))
    shared = [w for w, n in zip(windows, near, strict=True) if n]
    if not shared:
        yield from (None for _ in windows)
        return
    # The fields cover only the shapes that have neighbours.
    reach = _Span.of(shared)
    r = session(unit_seed(seed, 0))
    toward, across = fields(
        [reach_spec(r, reach.shape, size), reach_spec(r, reach.shape, size)]
    )
    batch, cells = [], 0
    for i, (w, n) in enumerate(zip(windows, near, strict=True)):
        if batch and cells + w.rows * w.cols > BATCH_CELLS:
            yield from _shared_batch(batch, owner, span, toward, across, reach, turn)
            batch, cells = [], 0
        batch.append((i, w, n))
        if n:
            cells += w.rows * w.cols
    yield from _shared_batch(batch, owner, span, toward, across, reach, turn)


def _shared_batch(
    batch, owner, span, toward, across, reach, turn
) -> Iterator[np.ndarray | None]:
    """Yield the edge noise of a batch of ``(index, window, near)``, the
    distances of those near another shape computed together."""
    grids = []
    for i, w, n in batch:
        if n:
            covered = owner[span.cut(w)]
            grids += [covered > i, (covered >= 0) & (covered < i)]
    distances = iter(distance_fields(grids))
    for _, w, n in batch:
        if not n:
            yield None
            continue
        after, before = next(distances), next(distances)
        # +1 where a later shape is nearer, -1 where an earlier one is.
        with np.errstate(invalid="ignore"):
            lean = np.clip((before - after) / turn, -1, 1)
        lean[np.isnan(lean)] = 1
        # The field turns through a half circle, from +toward to -toward;
        # the sine from the cosine is exactly 0 at both ends.
        cos = np.cos(np.pi / 2 * (1 - lean))
        sin = np.sqrt(np.maximum(1 - cos * cos, 0))
        cut = reach.cut(w)
        yield cos * toward[cut] + sin * across[cut]


@dataclass(frozen=True)
class _Span:
    """The block of cells that a set of windows cut from one frame covers."""

    row0: int
    row1: int
    col0: int
    col1: int

    @classmethod
    def of(cls, windows: Sequence[Frame]) -> _Span:
        return cls(
            min(w.row_start for w in windows),
            max(w.row_start + w.rows for w in windows),
            min(w.col_start for w in windows),
            max(w.col_start + w.cols for w in windows),
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (self.row1 - self.row0, self.col1 - self.col0)

    def cut(self, w: Frame) -> tuple[slice, slice]:
        """Return the cells of window ``w`` in the block."""
        return (
            slice(w.row_start - self.row0, w.row_start - self.row0 + w.rows),
            slice(w.col_start - self.col0, w.col_start - self.col0 + w.cols),
        )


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
    premultiply by opacity mixes it into the paint beside it.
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
