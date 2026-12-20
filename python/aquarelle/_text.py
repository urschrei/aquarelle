"""Text painted in watercolour.

Each label is set in points about an anchor in data coordinates, and laid
out as Matplotlib lays out one line of :class:`~matplotlib.text.Text`.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from numbers import Real
from typing import Literal

import numpy as np
import shapely
from shapely import affinity
from matplotlib import cbook, rcParams
from matplotlib.axes import Axes
from matplotlib.font_manager import FontProperties, findfont, get_font
from matplotlib.textpath import TextPath, text_to_path
from matplotlib.transforms import Bbox
from numpy.typing import ArrayLike

from aquarelle.typing import (
    Blend,
    Colors,
    Dpi,
    HorizontalAlignment,
    Opacities,
    RotationMode,
    VerticalAlignment,
)
from aquarelle._artist import (
    Paint,
    _add,
    _PageArtist,
    _per_shape,
    check_axes,
    with_coordinates,
)
from aquarelle._marks import Anchored
from aquarelle._paint import check_number, check_seed
from aquarelle._properties import arguments
from aquarelle._raster import MAX_CELLS
from aquarelle._shapes import shape_from_path

#: Millimetres in a point.
MM_PER_POINT = 25.4 / 72

#: The ink of :func:`~aquarelle.paper_style`.
INK = "#4A3B2E"

HORIZONTAL = ("left", "center", "right")
VERTICAL = ("bottom", "baseline", "center", "center_baseline", "top")
ROTATION_MODES = ("default", "anchor")

#: The font size in points at and above which ``"auto"`` edges stray
#: fully, and how far and how coarsely they stray then: a quarter of a
#: fill's, so that letters keep clean shapes.
FULL_SIZE = 36
EDGES = {"wobble": 0.1, "wobble_size": 0.625}


def edge_settings(args: dict, sizes: list[float]) -> dict:
    """Return ``wobble`` and ``wobble_size``, with ``"auto"`` scaled from
    :data:`EDGES` by the smallest of ``sizes``, in points, to the full size."""
    scale = min([*sizes, FULL_SIZE]) / FULL_SIZE
    out = {}
    for name, full in EDGES.items():
        value = args[name]
        if isinstance(value, str):
            if value != "auto":
                msg = f"{name} must be a number of mm or 'auto', not {value!r}"
                raise ValueError(msg)
            value = full * scale
        out[name] = value
    return out


def _choice(name: str, value, choices: tuple[str, ...]) -> str:
    if value not in choices:
        msg = f"{name} must be one of {choices}, not {value!r}"
        raise ValueError(msg)
    return value


def _rotation(value) -> float:
    """Return a rotation in degrees from 0 to 360, as Matplotlib's
    :meth:`~matplotlib.text.Text.set_rotation` takes it."""
    if isinstance(value, str):
        if value == "horizontal":
            return 0.0
        if value == "vertical":
            return 90.0
        msg = f"rotation must be a number, 'horizontal' or 'vertical', not {value!r}"
        raise ValueError(msg)
    if not isinstance(value, Real) or not math.isfinite(value):
        msg = f"rotation must be a finite number of degrees, not {value!r}"
        raise ValueError(msg)
    return float(value) % 360


def _font(properties, family, weight, style) -> FontProperties:
    """Return the font given, with the family, weight and style given."""
    if properties is None:
        font = FontProperties()
    elif isinstance(properties, FontProperties):
        font = properties.copy()
    elif isinstance(properties, str):
        font = FontProperties(properties)
    else:
        msg = (
            "fontproperties must be a FontProperties or a fontconfig pattern, "
            f"not {type(properties).__name__}"
        )
        raise TypeError(msg)
    if family is not None:
        font.set_family(family)
    if weight is not None:
        font.set_weight(weight)
    if style is not None:
        font.set_style(style)
    return font


def _sized(font: FontProperties, size) -> FontProperties:
    if isinstance(size, Real):
        # Matplotlib takes sizes below 1 point as 1 point.
        check_number("fontsize", size, open_low=True)
    sized = font.copy()
    try:
        sized.set_size(size)
    except ValueError as error:
        msg = f"fontsize must be a number of points or a name such as 'small', not {size!r}"
        raise ValueError(msg) from error
    return sized


def _line_extent(font: FontProperties) -> tuple[float, float]:
    """Return the least ascent and descent of a line in ``font``, in
    points, as Matplotlib takes them from the font's tables."""
    face = get_font(findfont(font))
    head = face.get_sfnt_table("head")
    if head is not None:
        scale = font.get_size_in_points() / head["unitsPerEm"]
        os2 = face.get_sfnt_table("OS/2")
        if os2 is not None:
            return os2["sTypoAscender"] * scale, -os2["sTypoDescender"] * scale
        hhea = face.get_sfnt_table("hhea")
        if hhea is not None:
            return hhea["ascent"] * scale, -hhea["descent"] * scale
    # Fonts without the tables, such as Type 1 fonts, as Matplotlib measures them.
    _, height, descent = text_to_path.get_text_width_height_descent(
        "lp", font, ismath=False
    )
    return height - descent, descent


def _rotate(angle: float, x: float, y: float) -> tuple[float, float]:
    theta = math.radians(angle)
    c, s = math.cos(theta), math.sin(theta)
    return c * x - s * y, s * x + c * y


@functools.lru_cache(maxsize=4096)
def glyphs(
    text: str,
    font: FontProperties,
    ha: str,
    va: str,
    rotation: float,
    rotation_mode: str,
) -> shapely.MultiPolygon:
    """Return the letters of one line of text, in mm from its anchor.

    The line is aligned to the anchor and rotated about it as Matplotlib's
    :class:`~matplotlib.text.Text` is, with ``linespacing="normal"``.
    """
    ismath = cbook.is_math_text(text)
    plain = text if ismath else text.replace(r"\$", "$")
    if not plain.strip():
        # No ink; Matplotlib's TextPath fails on a string of spaces.
        return shapely.MultiPolygon()
    width, height, descent = text_to_path.get_text_width_height_descent(
        plain, font, ismath=ismath
    )
    least_ascent, least_descent = _line_extent(font)
    ascent = max(height - descent, least_ascent)
    descent = max(descent, least_descent)
    # Matplotlib's box: the top at 0, the baseline at -ascent.
    bottom = -ascent - descent
    if rotation_mode == "anchor":
        x = {"left": 0.0, "right": width, "center": width / 2}[ha]
        y = {
            "bottom": bottom,
            "top": 0.0,
            "center": bottom / 2,
            "baseline": -ascent,
            "center_baseline": -ascent / 2,
        }[va]
        offset = _rotate(rotation, x, y)
    else:
        corners = [
            _rotate(rotation, x, y)
            for x, y in ((0, bottom), (0, 0), (width, 0), (width, bottom))
        ]
        xs, ys = zip(*corners, strict=True)
        xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
        offset = (
            {"left": xmin, "right": xmax, "center": (xmin + xmax) / 2}[ha],
            {
                "bottom": ymin,
                "top": ymax,
                "center": (ymin + ymax) / 2,
                "baseline": ymin + descent,
                "center_baseline": ymax - ascent / 2,
            }[va],
        )
    start = _rotate(rotation, 0.0, -ascent)
    x0, y0 = start[0] - offset[0], start[1] - offset[1]
    letters = shape_from_path(TextPath((0, 0), text, prop=font))
    theta = math.radians(rotation)
    c, s = math.cos(theta) * MM_PER_POINT, math.sin(theta) * MM_PER_POINT
    return affinity.affine_transform(
        letters, [c, -s, s, c, x0 * MM_PER_POINT, y0 * MM_PER_POINT]
    )


class Lettering(Anchored, Paint):
    """Text painted in watercolour, when drawn.

    Each label is one line, set at ``fontsize`` points about its anchor
    wherever the axes' limits are, and aligned and rotated as
    :meth:`matplotlib.axes.Axes.text` aligns and rotates text. Text
    between ``$`` signs is set as Matplotlib's mathtext. Labels leave the
    axes' limits alone, as Matplotlib's text does.

    :param x, y: anchors in data coordinates, or in those of ``transform``;
        labels at NaN are dropped
    :param text: one string, or one per anchor; an empty one paints nothing
    :param color: one colour, or one per label
    :param opacity: typical opacity, one value or one per label
    :param fontsize: size in points, or a name such as ``"small"``; one
        value or one per label. ``None`` for the font's size
    :param fontfamily: a font's name or a generic family, such as
        ``"serif"``, or a list of them, in place of the font's
    :param fontweight: a weight, such as ``"bold"`` or 700, in place of
        the font's
    :param fontstyle: ``"normal"``, ``"italic"`` or ``"oblique"``, in place
        of the font's
    :param fontproperties: a :class:`~matplotlib.font_manager.FontProperties`
        or a fontconfig pattern; ``None`` for Matplotlib's default font
    :param ha: which side of the text its anchor is on: ``"left"``,
        ``"center"`` or ``"right"``; one value or one per label
    :param va: which line of the text its anchor is on: ``"baseline"``,
        ``"bottom"``, ``"center"``, ``"center_baseline"`` or ``"top"``; one
        value or one per label
    :param rotation: degrees anticlockwise, or ``"horizontal"`` or
        ``"vertical"``; one value or one per label
    :param rotation_mode: ``"default"`` rotates the text, then aligns the
        box round it; ``"anchor"`` aligns the text, then rotates it about
        its anchor, as labels that radiate from a centre need
    :param wobble: how far the paint's edge strays from the letters';
        ``"auto"`` for 0.1 mm, a quarter of a fill's, at 36 points and
        above, and less in proportion for smaller text, so that letters
        keep clean shapes. The smallest label sets it for the layer
    :param wobble_size: feature size of the strays; ``"auto"`` for
        0.625 mm at 36 points and above, and less in proportion
    :param kwargs: the other arguments of :class:`Paint`. Paint is only
        computed within the axes: leave room for labels within the
        axes' limits. Colours mapped from values take ``array``, one value
        per label, with ``cmap``, ``norm`` and ``clim``.
    """

    zorder = 3

    _settable = (
        "text",
        "color",
        "fontsize",
        "fontfamily",
        "fontweight",
        "fontstyle",
        "fontproperties",
        "ha",
        "va",
        "rotation",
        "rotation_mode",
    )
    # Labels are placed at anchors, not given as shapes: set them with
    # set_offsets().
    set_shapes = get_shapes = None
    # Letters do not share borders.
    set_shared_edges = get_shared_edges = None

    # Set by _check() from the arguments: each painted label's letters, in
    # mm from its anchor.
    _glyphs: np.ndarray

    def __init__(
        self,
        x: ArrayLike,
        y: ArrayLike,
        text: str | ArrayLike,
        color: Colors = INK,
        opacity: Opacities = 0.85,
        *,
        fontsize: float | str | ArrayLike | None = None,
        fontfamily: str | list[str] | None = None,
        fontweight: str | float | None = None,
        fontstyle: str | None = None,
        fontproperties: FontProperties | str | None = None,
        ha: HorizontalAlignment | Sequence[HorizontalAlignment] = "left",
        va: VerticalAlignment | Sequence[VerticalAlignment] = "baseline",
        rotation: float | str | ArrayLike = 0,
        rotation_mode: RotationMode = "default",
        merge: bool = False,
        blend: Blend = "over",
        monochrome: bool = False,
        pooling: float = 0.25,
        pooling_size: float = 12,
        rim: float = 0.25,
        rim_width: float = 0.5,
        wobble: float | Literal["auto"] = "auto",
        wobble_size: float | Literal["auto"] = "auto",
        granulation: float = 0.35,
        grain_size: float = 0.25,
        dpi: Dpi = 300,
        max_cells: float = MAX_CELLS,
        seed: int | None = None,
        **kwargs,
    ) -> None:
        _PageArtist.__init__(self, arguments(locals()), kwargs)

    def _check(self, args: dict) -> dict:
        args["x"] = x = np.asarray(args["x"], dtype=np.float64).ravel()
        args["y"] = y = np.asarray(args["y"], dtype=np.float64).ravel()
        if len(x) != len(y):
            msg = f"x and y must have the same length, not {len(x)} and {len(y)}"
            raise ValueError(msg)
        n = len(x)
        texts = _per_shape(args["text"], n, "text")
        for text in texts:
            if not isinstance(text, str):
                msg = f"text must be strings, not {type(text).__name__}"
                raise TypeError(msg)
            if "\n" in text:
                msg = "text must be one line: place each line as a label of its own"
                raise ValueError(msg)
        font = _font(
            args["fontproperties"],
            args["fontfamily"],
            args["fontweight"],
            args["fontstyle"],
        )
        fonts = [
            _sized(font, size) for size in _per_shape(args["fontsize"], n, "fontsize")
        ]
        rotations = [_rotation(r) for r in _per_shape(args["rotation"], n, "rotation")]
        has = [_choice("ha", h, HORIZONTAL) for h in _per_shape(args["ha"], n, "ha")]
        vas = [_choice("va", v, VERTICAL) for v in _per_shape(args["va"], n, "va")]
        mode = _choice("rotation_mode", args["rotation_mode"], ROTATION_MODES)
        colours, alphas, shown, values = self._mapped(
            args, args["color"], args["opacity"], n, "label"
        )
        letters = np.empty(n, dtype=object)
        letters[:] = [
            glyphs(text, f, ha, va, r, mode)
            for text, f, ha, va, r in zip(
                texts, fonts, has, vas, rotations, strict=True
            )
        ]
        keep = np.isfinite(x) & np.isfinite(y) & ~shapely.is_empty(letters)
        if shown is not None:
            keep &= shown
        sizes = [f.get_size_in_points() for f, k in zip(fonts, keep, strict=True) if k]
        # The paint's settings, with the edges' worked out. The seed is
        # drawn here, so that the getters give the one painted.
        args["seed"] = check_seed(args["seed"])
        settings = {**args, **edge_settings(args, sizes)}
        return {
            **self._mapped_state(values, args["opacity"]),
            "_glyphs": letters[keep],
            **self._painted(
                settings,
                shapely.points(x[keep], y[keep]),
                [c for c, k in zip(colours, keep, strict=True) if k],
                [a for a, k in zip(alphas, keep, strict=True) if k],
            ),
        }

    def get_datalim(self, transData=None):  # noqa: N803 (Matplotlib's name)
        """Return a null box: text leaves the axes' limits alone, as
        Matplotlib's does."""
        return Bbox.null()

    def _to_mm(self, shapes, panel_mm):
        anchors = super()._to_mm(shapes, panel_mm)
        at = np.column_stack([shapely.get_x(anchors), shapely.get_y(anchors)])
        xy, owner = shapely.get_coordinates(self._glyphs, return_index=True)
        return with_coordinates(self._glyphs, xy + at[owner])


def text(
    ax: Axes,
    x: float | ArrayLike,
    y: float | ArrayLike,
    s: str | ArrayLike,
    color: Colors | None = None,
    opacity: Opacities = 0.85,
    **kwargs,
) -> Lettering:
    """Paint text on ``ax``, set as :meth:`matplotlib.axes.Axes.text` sets it.

    Each label is one line. Labels leave the axes' limits alone, and have no
    legend entry, as Matplotlib's text does.

    :param x, y: anchors in data coordinates, one or one per label; with
        ``transform=ax.transAxes``, fractions of the axes
    :param s: one string, or one per anchor
    :param color: one colour, or one per label; ``rcParams["text.color"]``
        by default, as for Matplotlib's text
    :param opacity: typical opacity, one value or one per label
    :param kwargs: the arguments of :class:`Lettering`, such as
        ``fontsize``, ``ha``, ``va`` and ``rotation``
    """
    check_axes(ax, "text")
    color = rcParams["text.color"] if color is None else color
    return _add(ax, Lettering(x, y, s, color, opacity, **kwargs), keys=[])
