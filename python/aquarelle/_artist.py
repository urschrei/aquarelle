"""Matplotlib artists that paint when they are drawn.

Paint is computed at draw time, once the size of the axes on the page is
known, so that lengths such as ``wobble`` and ``width`` are millimetres on
the page, as in ggwatercolor. Results are cached until the axes' size,
limits or scales change.
"""

from __future__ import annotations

import numpy as np
import shapely
from matplotlib.artist import Artist, allow_rasterization
from matplotlib.colors import to_hex
from matplotlib.image import BboxImage
from matplotlib.transforms import Bbox

from aquarelle._colour import colour_bytes, r_bytes, to_grey
from aquarelle._paint import (
    Layer,
    check_number,
    clamp,
    multiply_layers,
    paint_alpha,
    paint_units,
)
from aquarelle._r import INTEGER_MAX, random_seed, unit_seed
from aquarelle._raster import (
    MAX_CELLS,
    MM_PER_INCH,
    Frame,
    rasterise,
    sub_frame,
    wash_frame,
    window_frame,
)
from aquarelle._wash import DIRECTIONS, dry_cells, shape_wash_alpha


def as_shapes(shapes) -> np.ndarray:
    """Return polygons as a 1-D array of shapely geometries.

    Takes a shapely geometry or array of them, a GeoSeries, or a
    GeoDataFrame (its active geometry).
    """
    shapes = getattr(shapes, "geometry", shapes)
    if isinstance(shapes, shapely.Geometry):
        shapes = [shapes]
    return np.asarray(shapes, dtype=object).ravel()


def _per_shape(values, n: int, name: str) -> list:
    """Repeat a single value for every shape, or check there is one per shape."""
    if isinstance(values, str) or np.ndim(values) == 0:
        return [values] * n
    values = list(values)
    if len(values) != n:
        msg = f"{name} needs one value per shape ({n}), or a single value, not {len(values)}"
        raise ValueError(msg)
    return values


def _colours(colour, n: int) -> list[str]:
    # A single colour may be an RGB(A) tuple; a list of them is one per shape.
    is_single = isinstance(colour, str) or (
        np.ndim(colour) == 1
        and len(colour) in (3, 4)
        and not isinstance(colour[0], str)
    )
    colours = [colour] * n if is_single else _per_shape(colour, n, "color")
    return [to_hex(c) for c in colours]


def _seed(seed) -> int:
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


def colour_raster(alpha: np.ndarray, colour: str) -> np.ndarray:
    """Return ``(rows, cols, 4)`` RGBA bytes: one colour at varying opacity."""
    rgb = colour_bytes([colour])[0]
    rgba = np.empty((*alpha.shape, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = r_bytes(clamp(alpha))
    return rgba


class _PageArtist(Artist):
    """Shapes in data coordinates, painted on a grid of page millimetres."""

    zorder = 1

    def __init__(
        self, shapes, color, alpha, *, monochrome, dpi, max_cells, seed, **kwargs
    ):
        super().__init__()
        shapes = as_shapes(shapes)
        keep = ~(shapely.is_missing(shapes) | shapely.is_empty(shapes))
        n = len(shapes)
        colours = _colours(color, n)
        alphas = _per_shape(alpha, n, "alpha")
        for a in alphas:
            check_number("alpha", a, high=1)
        check_number("dpi", dpi, open_low=True)
        check_number("max_cells", max_cells, low=1)
        self._shapes = shapes[keep]
        self._colours = [c for c, k in zip(colours, keep, strict=True) if k]
        self._alphas = [float(a) for a, k in zip(alphas, keep, strict=True) if k]
        self._monochrome = bool(monochrome)
        self._dpi = float(dpi)
        self._max_cells = float(max_cells)
        self._seed = _seed(seed)
        self._cache: tuple[object, list] = (None, [])
        self._internal_update(kwargs)

    @property
    def seed(self) -> int:
        """The seed the noise is drawn from."""
        return self._seed

    def get_datalim(self, transData=None) -> Bbox:  # noqa: N803 (Matplotlib's name)
        """Return the shapes' bounds in data coordinates."""
        if len(self._shapes) == 0:
            return Bbox.null()
        x0, y0, x1, y1 = shapely.total_bounds(self._shapes)
        return Bbox.from_extents(x0, y0, x1, y1)

    def _colour(self, colour: str) -> str:
        return to_grey([colour])[0] if self._monochrome else colour

    def _page(self, renderer) -> tuple[tuple[float, float], Bbox, float]:
        """Return the axes' size in mm, its box in display units, and units per mm."""
        bbox = self.axes.bbox
        per_mm = renderer.points_to_pixels(72.0) / MM_PER_INCH
        return (bbox.width / per_mm, bbox.height / per_mm), bbox, per_mm

    def _to_mm(self, shapes: np.ndarray, panel_mm: tuple[float, float]) -> np.ndarray:
        """Move shapes from data coordinates to mm from the axes' bottom left."""
        ax = self.axes
        to_axes = ax.transData + ax.transAxes.inverted()
        scale = np.array(panel_mm)
        return shapely.transform(shapes, lambda xy: to_axes.transform(xy) * scale)

    def _images(
        self, panel_mm: tuple[float, float], shapes: np.ndarray, mask: np.ndarray | None
    ) -> list[tuple[np.ndarray, Frame]]:
        """Return RGBA images and their frames, for shapes and mask in mm."""
        raise NotImplementedError

    def _cache_key(self, renderer) -> tuple:
        ax = self.axes
        return (
            renderer.points_to_pixels(72.0),
            tuple(ax.bbox.bounds),
            tuple(ax.viewLim.bounds),
            ax.get_xscale(),
            ax.get_yscale(),
        )

    @allow_rasterization
    def draw(self, renderer) -> None:
        """Compute the paint for the axes' current size, then draw it."""
        if not self.get_visible() or self.axes is None or len(self._shapes) == 0:
            return
        panel_mm, bbox, per_mm = self._page(renderer)
        key = self._cache_key(renderer)
        if self._cache[0] != key:
            shapes = self._to_mm(self._shapes, panel_mm)
            mask = getattr(self, "_mask", None)
            if mask is not None:
                mask = self._to_mm(mask, panel_mm)
            self._cache = (key, self._images(panel_mm, shapes, mask))
        renderer.open_group(type(self).__name__, gid=self.get_gid())
        for rgba, frame in self._cache[1]:
            extent = Bbox.from_extents(
                bbox.x0 + frame.xmin * per_mm,
                bbox.y0 + frame.ymin * per_mm,
                bbox.x0 + frame.xmax * per_mm,
                bbox.y0 + frame.ymax * per_mm,
            )
            image = BboxImage(extent, interpolation="bilinear", origin="upper")
            image.set_figure(self.figure)
            image.set_data(rgba)
            image.set_clip_on(self.get_clip_on())
            image.set_clip_box(self.get_clip_box())
            image.set_clip_path(self.get_clip_path())
            image.set_alpha(self.get_alpha())
            image.draw(renderer)
        renderer.close_group(type(self).__name__)
        self.stale = False


class Paint(_PageArtist):
    """Watercolour fills of polygons, painted when drawn.

    Lengths are millimetres on the page. Each shape, or each group of shapes
    with ``by="fill"``, is painted with its own noise.

    :param shapes: polygons in data coordinates: shapely geometries, a
        GeoSeries or a GeoDataFrame
    :param color: one colour, or one per shape
    :param alpha: typical opacity, one value or one per shape
    :param by: ``"feature"`` paints each shape on its own; ``"fill"`` paints
        shapes of the same colour and opacity together
    :param blend: ``"over"`` lays paint over earlier paint; ``"multiply"``
        multiplies overlapping paint, like layers of transparent pigment
    :param monochrome: paint in greys of the same lightness
    :param pooling: variation in opacity across a fill; 0 is flat
    :param pooling_size: feature size of that variation
    :param rim: extra opacity at the edge of a fill
    :param rim_width: distance over which the rim fades
    :param wobble: how far the paint's edge strays from the shape's
    :param wobble_size: feature size of the strays
    :param granulation: strength of the pigment grain; 0 is none
    :param grain_size: feature size of the grain
    :param dpi: cells per inch of the grid paint is computed on
    :param max_cells: the most cells in one grid; ``dpi`` is lowered, with a
        warning, to stay within it
    :param seed: an R integer seed, or ``None`` for a random one
    :param kwargs: :class:`~matplotlib.artist.Artist` properties, such as
        ``zorder`` or ``label``
    """

    def __init__(
        self,
        shapes,
        color="#B9794F",
        alpha=0.5,
        *,
        by: str = "feature",
        blend: str = "over",
        monochrome: bool = False,
        pooling: float = 0.25,
        pooling_size: float = 12,
        rim: float = 0.25,
        rim_width: float = 0.5,
        wobble: float = 0.4,
        wobble_size: float = 2.5,
        granulation: float = 0.35,
        grain_size: float = 0.25,
        dpi: float = 300,
        max_cells: float = MAX_CELLS,
        seed: int | None = None,
        **kwargs,
    ) -> None:
        if by not in ("feature", "fill"):
            msg = f"by must be 'feature' or 'fill', not {by!r}"
            raise ValueError(msg)
        if blend not in ("over", "multiply"):
            msg = f"blend must be 'over' or 'multiply', not {blend!r}"
            raise ValueError(msg)
        lengths = {
            "pooling_size": pooling_size,
            "rim_width": rim_width,
            "wobble_size": wobble_size,
            "grain_size": grain_size,
        }
        for name, value in lengths.items():
            check_number(name, value, open_low=True)
        for name, value in {
            "pooling": pooling,
            "rim": rim,
            "wobble": wobble,
            "granulation": granulation,
        }.items():
            check_number(name, value)
        self._by, self._blend = by, blend
        self._settings = {
            "pooling": pooling,
            "rim": rim,
            "granulation": granulation,
            "wobble": wobble,
            **lengths,
        }
        super().__init__(
            shapes,
            color,
            alpha,
            monochrome=monochrome,
            dpi=dpi,
            max_cells=max_cells,
            seed=seed,
            **kwargs,
        )

    def _images(self, panel_mm, shapes, mask):
        s = self._settings
        pad = s["wobble"] + 1
        frame = wash_frame(panel_mm, pad=pad, dpi=self._dpi, max_cells=self._max_cells)
        cell = frame.cell
        layers = []
        units = paint_units(self._colours, self._alphas, self._by)
        for i, members in enumerate(units, start=1):
            window = window_frame(frame, shapely.total_bounds(shapes[members]), pad=pad)
            if window is None:
                continue
            first = members[0]
            alpha = paint_alpha(
                rasterise(shapes[members], window),
                alpha=self._alphas[first],
                pooling=s["pooling"],
                pooling_size=s["pooling_size"] / cell,
                rim=s["rim"],
                rim_width=s["rim_width"] / cell,
                wobble=s["wobble"] / cell,
                wobble_size=s["wobble_size"] / cell,
                granulation=s["granulation"],
                grain_size=s["grain_size"] / cell,
                seed=unit_seed(self._seed, i),
            )
            layers.append(Layer(alpha, self._colour(self._colours[first]), window))

        if self._blend == "multiply" and len(layers) > 1:
            blend = multiply_layers(layers)
            return [(r_bytes(blend.rgba), sub_frame(frame, blend.rows, blend.cols))]
        return [
            (colour_raster(layer.alpha, layer.colour), layer.window) for layer in layers
        ]


class Wash(_PageArtist):
    """Washes of colour around polygons, painted when drawn.

    A wash is strongest at a shape's edge and fades out over ``width``.
    Lengths are millimetres on the page. Shapes of the same colour and
    opacity share a wash, and no wash is painted over any shape.

    :param shapes: polygons in data coordinates: shapely geometries, a
        GeoSeries or a GeoDataFrame
    :param color: one colour, or one per shape
    :param alpha: peak opacity, one value or one per shape
    :param width: nominal reach of the wash
    :param direction: ``"out"`` (around the shapes), ``"in"`` (inside them,
        along their edges) or ``"both"``
    :param mask: land, as polygons in data coordinates, that no wash is
        painted on, and along whose edges no inward wash runs
    :param mask_tolerance: distance the mask is grown by, to close narrow
        gaps between it and the shapes
    :param monochrome: paint in greys of the same lightness
    :param fade: exponent of the fade; above 1 keeps pigment near the shapes
    :param roughness: variation in reach, from 0 (an even band) to 1
    :param reach_size: feature size of that variation; ``1.75 * width`` by default
    :param granulation: strength of the pigment grain; 0 is none
    :param grain_size: feature size of the grain
    :param dpi: cells per inch of the grid the wash is computed on
    :param max_cells: the most cells in the grid; ``dpi`` is lowered, with a
        warning, to stay within it
    :param seed: an R integer seed, or ``None`` for a random one
    :param kwargs: :class:`~matplotlib.artist.Artist` properties
    """

    def __init__(
        self,
        shapes,
        color="#4E9DB5",
        alpha=0.75,
        *,
        width: float = 4,
        direction: str = "out",
        mask=None,
        mask_tolerance: float = 0.5,
        monochrome: bool = False,
        fade: float = 1.6,
        roughness: float = 0.6,
        reach_size: float | None = None,
        granulation: float = 0.5,
        grain_size: float = 0.25,
        dpi: float = 300,
        max_cells: float = MAX_CELLS,
        seed: int | None = None,
        **kwargs,
    ) -> None:
        if direction not in DIRECTIONS:
            msg = f"direction must be one of {DIRECTIONS}, not {direction!r}"
            raise ValueError(msg)
        if reach_size is None:
            reach_size = 1.75 * width
        check_number("width", width, open_low=True)
        check_number("fade", fade, open_low=True)
        check_number("roughness", roughness, high=1)
        check_number("reach_size", reach_size, open_low=True)
        check_number("granulation", granulation)
        check_number("grain_size", grain_size, open_low=True)
        check_number("mask_tolerance", mask_tolerance)
        self._direction = direction
        self._mask = None if mask is None else as_shapes(mask)
        self._settings = {
            "width": width,
            "fade": fade,
            "roughness": roughness,
            "reach_size": reach_size,
            "granulation": granulation,
            "grain_size": grain_size,
            "mask_tolerance": mask_tolerance,
        }
        super().__init__(
            shapes,
            color,
            alpha,
            monochrome=monochrome,
            dpi=dpi,
            max_cells=max_cells,
            seed=seed,
            **kwargs,
        )

    def _images(self, panel_mm, shapes, mask):
        s = self._settings
        frame = wash_frame(
            panel_mm,
            pad=s["width"] * (1 + s["roughness"]),
            dpi=self._dpi,
            max_cells=self._max_cells,
        )
        cell = frame.cell
        groups: dict[tuple[str, float], list[int]] = {}
        for i, key in enumerate(zip(self._colours, self._alphas, strict=True)):
            groups.setdefault(key, []).append(i)
        masks = [rasterise(shapes[members], frame) for members in groups.values()]
        dry = None
        if mask is not None and len(mask):
            dry = dry_cells(mask, frame, s["mask_tolerance"])
        blocked = np.logical_or.reduce(masks)
        if dry is not None:
            blocked = blocked | dry

        images = []
        for (colour, alpha), covered in zip(groups, masks, strict=True):
            wash = shape_wash_alpha(
                covered,
                blocked=blocked,
                dry=dry,
                direction=self._direction,
                width=s["width"] / cell,
                alpha=alpha,
                fade=s["fade"],
                roughness=s["roughness"],
                reach_size=s["reach_size"] / cell,
                granulation=s["granulation"],
                grain_size=s["grain_size"] / cell,
                seed=self._seed,
            )
            images.append((colour_raster(wash, self._colour(colour)), frame))
        return images


def _add(ax, artist: _PageArtist) -> _PageArtist:
    ax.add_artist(artist)
    limits = artist.get_datalim()
    if np.isfinite(limits.bounds).all():
        ax.update_datalim(limits.get_points())
        ax.autoscale_view()
    return artist


def fill(ax, shapes, color="#B9794F", alpha=0.5, **kwargs) -> Paint:
    """Paint polygons on ``ax`` in watercolour, and fit the axes' limits to them.

    Takes the arguments of :class:`Paint`.
    """
    return _add(ax, Paint(shapes, color, alpha, **kwargs))


def wash(ax, shapes, color="#4E9DB5", alpha=0.75, **kwargs) -> Wash:
    """Paint washes around polygons on ``ax``, and fit the axes' limits to them.

    Takes the arguments of :class:`Wash`.
    """
    return _add(ax, Wash(shapes, color, alpha, **kwargs))
