"""Marks sized on the page: painted dots and smoothed lines.

Their shapes are made once the axes' size is known: a dot is a disc of a
diameter in mm about a point in data coordinates, and a smoothed line is
painted as a stroke a width in mm wide, as ggwatercolor's ``page_discs()``
and ``page_strokes()`` are.
"""

from __future__ import annotations


import numpy as np
import shapely

from matplotlib.typing import ColorType
from numpy.typing import ArrayLike
from aquarelle.typing import Blend, Colors, Dpi, Opacities
from aquarelle._artist import (
    PAINT_SETTINGS,
    Paint,
    _colours,
    _PageArtist,
    _page_state,
    _per_shape,
    paint_images,
    paint_settings,
)
from aquarelle._paint import check_number
from aquarelle._properties import Settable, arguments
from aquarelle._r import unit_seed
from aquarelle._raster import MAX_CELLS

#: Points in sf's buffers: 30 segments to each quarter circle.
QUAD_SEGS = 30

#: The diameter in mm of ggplot2's default point (``size = 3.5``): three
#: quarters of its font size.
POINT_SIZE = 3.5 * 0.75

#: The noise of paint at the scale of a point or a stroke.
SMALL_PAINT = {
    "pooling": 0.2,
    "pooling_size": 3,
    "rim": 0.35,
    "rim_width": 0.3,
    "wobble": 0.15,
    "wobble_size": 1.2,
}


def _finite_or_empty(shapes: np.ndarray) -> np.ndarray:
    """Return shapes, with those that a scale sent off the plane emptied."""
    parts = shapely.get_parts(shapes, return_index=True)
    coords, owner = shapely.get_coordinates(parts[0], return_index=True)
    bad = np.zeros(len(shapes), dtype=bool)
    bad[parts[1][owner[~np.isfinite(coords).all(axis=1)]]] = True
    out = shapes.copy()
    out[bad] = shapely.Polygon()
    return out


class Anchored(Settable):
    """Paint at points given as ``x`` and ``y``, which ``set_offsets()``
    changes, as Matplotlib's scatter plots take them."""

    def set_offsets(self, offsets) -> None:
        """Set the points' positions: an ``(n, 2)`` array of x and y, as
        :meth:`matplotlib.collections.Collection.set_offsets` takes them.
        With a value per point, such as a colour, a different number of
        points needs as many values: set them together, as
        ``layer.set(offsets=xy, color=colours)``."""
        xy = np.asanyarray(offsets, dtype=np.float64)
        if xy.shape == (2,):
            xy = xy[None, :]
        if xy.ndim != 2 or xy.shape[1] != 2:
            msg = f"offsets must be an array of shape (n, 2), not {xy.shape}"
            raise ValueError(msg)
        self._configure({"x": xy[:, 0], "y": xy[:, 1]})

    def get_offsets(self) -> np.ndarray:
        """Return the points' positions, as an ``(n, 2)`` array."""
        return np.column_stack([self._args["x"], self._args["y"]])


class Dots(Anchored, Paint):
    """Points painted as discs, when drawn.

    Each disc is ``size`` mm across on the page, wherever the axes' limits
    are, as ggwatercolor's ``geom_point_watercolor()``.

    :param x, y: positions in data coordinates, or in those of
        ``transform``; points with NaN are dropped
    :param color: one colour, or one per point
    :param opacity: typical opacity, one value or one per point
    :param size: diameter in mm, one value or one per point
    :param kwargs: the other arguments of :class:`Paint`, whose defaults here
        suit paint at the scale of a point. Colours mapped from values take
        ``array``, one value per point, with ``cmap``, ``norm`` and
        ``clim``, as Matplotlib's scatter plots do.
    """

    zorder = 2

    _settable = ("color", "size")
    # Dots paint points, not shapes: set them with set_offsets().
    set_shapes = get_shapes = None
    # Dots do not share borders.
    set_shared_edges = get_shared_edges = None

    # Set by _check() from the arguments.
    _radii: np.ndarray

    def __init__(
        self,
        x: ArrayLike,
        y: ArrayLike,
        color: Colors = "#B9794F",
        opacity: Opacities = 0.55,
        *,
        size: float | ArrayLike = POINT_SIZE,
        pooling: float = 0.2,
        pooling_size: float = 3,
        rim: float = 0.35,
        rim_width: float = 0.3,
        wobble: float = 0.15,
        wobble_size: float = 1.2,
        merge: bool = False,
        blend: Blend = "over",
        monochrome: bool = False,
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
        colours, alphas, shown, values = self._mapped(
            args, args["color"], args["opacity"], n, "point"
        )
        sizes = np.asarray(_per_shape(args["size"], n, "size"), dtype=np.float64)
        keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(sizes)
        for value in sizes[keep]:
            check_number("size", value, open_low=True)
        if shown is not None:
            keep &= shown
        return {
            **self._mapped_state(values, args["opacity"]),
            "_radii": sizes[keep] / 2,
            **self._painted(
                args,
                shapely.points(x[keep], y[keep]),
                [c for c, k in zip(colours, keep, strict=True) if k],
                [a for a, k in zip(alphas, keep, strict=True) if k],
            ),
        }

    def _to_mm(self, shapes, panel_mm):
        centres = super()._to_mm(shapes, panel_mm)
        discs = shapely.buffer(centres, self._radii, quad_segs=QUAD_SEGS)
        return _finite_or_empty(discs)

    def _legend_key(
        self, width: float, height: float, *, color=None, opacity=None
    ) -> Dots:
        """Return a key for a legend box: the first dot, or one of ``color``,
        in its middle."""
        return Dots(
            [width / 2],
            [height / 2],
            self._colours[0] if color is None else color,
            self._alphas[0] if opacity is None else opacity,
            size=2 * self._radii[0],
            monochrome=self._monochrome,
            dpi=self._dpi,
            max_cells=self._max_cells,
            seed=self._seed,
            **self._settings,
        )


class Smooth(_PageArtist):
    """A smoothed line painted as a stroke, over a painted band, when drawn.

    The band, such as a confidence interval, is painted as a fill; the line
    as a stroke ``width`` mm wide, with the noise of paint at that scale, as
    ggwatercolor's ``geom_smooth_watercolor()``.

    :param line: the line, an ``(n, 2)`` array in data coordinates, or in
        those of ``transform``
    :param band: a polygon in the same coordinates, or ``None`` for no band
    :param color: colour of the line, and of the band unless ``band_color``
        is given
    :param opacity: typical opacity of the line
    :param width: width of the line
    :param band_color: colour of the band; ``color`` by default
    :param band_opacity: typical opacity of the band
    :param key_band: whether the legend key shows the band, as ggplot2's key
        for a smooth with ``se = TRUE``; by default, whether there is a band
    :param kwargs: the band's paint, as for :class:`Paint`, and ``blend``,
        ``monochrome``, ``granulation``, ``grain_size``, ``dpi``,
        ``max_cells`` and ``seed``, which the line shares
    """

    zorder = 2

    _settable = (
        "line",
        "band",
        "color",
        "width",
        "band_color",
        "band_opacity",
        "key_band",
        *(name for name in PAINT_SETTINGS if name != "merge"),
        "monochrome",
        "dpi",
        "max_cells",
        "seed",
    )
    _described_by = (Paint,)
    _uncached = frozenset({"_keys", "_has_band", "_key_band"})

    # Set by _check() from the arguments.
    _blend: str
    _width: float
    _has_band: bool
    _key_band: bool
    _band_style: tuple[str, float]
    _stroke_style: tuple[str, float]

    def __init__(
        self,
        line: ArrayLike,
        band: shapely.Geometry | None = None,
        color: ColorType = "#4E9DB5",
        opacity: float = 0.7,
        *,
        width: float = 1.2,
        band_color: ColorType | None = None,
        band_opacity: float = 0.3,
        key_band: bool | None = None,
        blend: Blend = "over",
        monochrome: bool = False,
        pooling: float = 0.25,
        pooling_size: float = 12,
        rim: float = 0.1,
        rim_width: float = 0.5,
        wobble: float = 0.25,
        wobble_size: float = 2.5,
        granulation: float = 0.35,
        grain_size: float = 0.25,
        dpi: Dpi = 300,
        max_cells: float = MAX_CELLS,
        seed: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(arguments(locals()), kwargs)

    def _check(self, args: dict) -> dict:
        check_number("band_opacity", args["band_opacity"], high=1)
        check_number("width", args["width"], open_low=True)
        settings = paint_settings(
            **{name: args[name] for name in PAINT_SETTINGS if name != "merge"},
            merge=False,
        )
        args["line"] = line = np.asarray(args["line"], dtype=np.float64)
        if line.ndim != 2 or line.shape[1] != 2:
            msg = f"line must be an array of shape (n, 2), not {line.shape}"
            raise ValueError(msg)
        line = line[np.isfinite(line).all(axis=1)]
        stroke = shapely.linestrings(line) if len(line) >= 2 else shapely.LineString()
        band = args["band"]
        if band is None:
            band = shapely.Polygon()
        color, opacity, band_opacity = (
            args["color"],
            args["opacity"],
            args["band_opacity"],
        )
        band_color = color if args["band_color"] is None else args["band_color"]
        attrs = _page_state(
            args,
            [band, stroke],
            [_colours(band_color, 1)[0], _colours(color, 1)[0]],
            [band_opacity, opacity],
        )
        has_band = not shapely.is_empty(band)
        return {
            **attrs,
            "_blend": args["blend"],
            "_settings": settings,
            "_width": float(args["width"]),
            "_has_band": has_band,
            "_key_band": has_band
            if args["key_band"] is None
            else bool(args["key_band"]),
            "_band_style": (_colours(band_color, 1)[0], float(band_opacity)),
            "_stroke_style": (_colours(color, 1)[0], float(opacity)),
        }

    def _parts(self) -> tuple[list[int], list[int]]:
        """Return the indices of the band and the stroke among the shapes."""
        kinds = shapely.get_type_id(self._shapes)
        band = [i for i, k in enumerate(kinds) if k in (3, 6)]
        stroke = [i for i, k in enumerate(kinds) if k in (1, 5)]
        return band, stroke

    def _to_mm(self, shapes, panel_mm):
        shapes = super()._to_mm(shapes, panel_mm).copy()
        _, stroke = self._parts()
        shapes[stroke] = shapely.buffer(
            shapes[stroke],
            self._width / 2,
            quad_segs=QUAD_SEGS,
            cap_style="round",
            join_style="round",
        )
        return _finite_or_empty(shapes)

    def _images(self, panel_mm, shapes, mask, dpi=None):
        dpi = self._grid_dpi() if dpi is None else dpi
        band, stroke = self._parts()
        colours = [self._colour(c) for c in self._colours]
        images = []
        if band:
            images += paint_images(
                panel_mm,
                shapes[band],
                [colours[i] for i in band],
                [self._alphas[i] for i in band],
                self._settings,
                by="feature",
                blend=self._blend,
                seed=self._seed,
                dpi=dpi,
                max_cells=self._max_cells,
            )
        if stroke:
            images += paint_images(
                panel_mm,
                shapes[stroke],
                [colours[i] for i in stroke],
                [self._alphas[i] for i in stroke],
                {**self._settings, **SMALL_PAINT},
                by="feature",
                blend=self._blend,
                seed=unit_seed(self._seed, 1000),
                dpi=dpi,
                max_cells=self._max_cells,
            )
        return images

    def _legend_key(self, width: float, height: float) -> Smooth:
        """Return a key for a legend box: a stroke across it, over the band's
        square if the key shows the band."""
        inset = 0.08
        band = None
        if self._key_band:
            band = shapely.box(
                inset * width, inset * height, (1 - inset) * width, (1 - inset) * height
            )
        colour, opacity = self._stroke_style
        band_colour, band_opacity = self._band_style
        return Smooth(
            [[0.1 * width, height / 2], [0.9 * width, height / 2]],
            band,
            colour,
            opacity,
            width=self._width,
            band_color=band_colour,
            band_opacity=band_opacity,
            blend="over",
            monochrome=self._monochrome,
            dpi=self._dpi,
            max_cells=self._max_cells,
            seed=self._seed,
            **{k: v for k, v in self._settings.items()},
        )
