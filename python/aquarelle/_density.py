"""The density of points on the page, painted, as heat maps of points show it.

The density follows MapLibre's heatmap layer: each point adds its weight
times a Gaussian of peak ``GAUSS_COEF``, which falls to ``exp(-4.5)`` at
``radius``. The radius is a length on the page, as MapLibre's is in screen
pixels, so the same points are denser in a smaller figure.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import shapely
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Colormap, Normalize, to_hex
from scipy import ndimage

from numpy.typing import ArrayLike
from aquarelle.typing import Dpi
from aquarelle._artist import Paint, _page_state, _PageArtist
from aquarelle._colour import faded_cmap, r_bytes
from aquarelle._data import column
from aquarelle._noise import fields, grain_spec, reach_spec
from aquarelle._paint import check_number, clamp, session
from aquarelle._properties import arguments
from aquarelle._raster import MAX_CELLS, Frame, distance_fields, wash_frame

#: The peak of a point of weight 1: MapLibre's, 1 / sqrt(2 pi).
GAUSS_COEF = 0.3989422804014327

#: The share of the density's greatest value above which cells count as
#: painted, for :func:`auto_vmax`.
_PAINTED = 0.01

#: The percentile of the painted cells' density that :func:`auto_vmax` takes.
_PERCENTILE = 99


def _kernel(radius: float) -> np.ndarray:
    """Return MapLibre's Gaussian along one axis, in cells: 1 at 0, and
    ``exp(-4.5)`` at ``radius``, where it is cut off."""
    # A cell's centre at the radius is in, whatever the rounding of the
    # radius in cells.
    reach = int(np.floor(radius + 1e-9))
    x = np.arange(-reach, reach + 1) / radius
    return np.exp(-4.5 * x * x)


def density_grid(
    frame: Frame, xy: np.ndarray, weights: np.ndarray, radius: float
) -> np.ndarray:
    """Return the density of weighted points on the cells of ``frame``.

    Each point is counted in the cell it lies in, and adds its weight times
    ``GAUSS_COEF * exp(-4.5 * (d / radius) ** 2)`` at a distance ``d`` from
    that cell, out to ``radius`` along each axis.

    :param xy: the points, in mm, as ``(n, 2)``; those outside the frame,
        or with a coordinate that is not finite, add nothing
    :param weights: a weight for each point, 0 or more
    :param radius: radius of a point's influence, in mm
    """
    check_number("radius", radius, open_low=True)
    cell = frame.cell
    col = np.floor((xy[:, 0] - frame.xmin) / cell)
    row = np.floor((frame.ymax - xy[:, 1]) / cell)
    inside = (row >= 0) & (row < frame.rows) & (col >= 0) & (col < frame.cols)
    flat = row[inside].astype(np.int64) * frame.cols + col[inside].astype(np.int64)
    counts = np.bincount(
        flat, weights=weights[inside], minlength=frame.rows * frame.cols
    )
    counts = counts.reshape(frame.shape) * GAUSS_COEF
    kernel = _kernel(radius / cell)
    counts = ndimage.correlate1d(counts, kernel, axis=0, mode="constant")
    return ndimage.correlate1d(counts, kernel, axis=1, mode="constant")


def displaced(field: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Return ``field`` read at each cell moved by ``(dx, dy)`` cells, ``dy``
    down the rows, interpolated linearly; 0 past its edges."""
    rows, cols = np.indices(field.shape, dtype=np.float64)
    return ndimage.map_coordinates(
        field, [rows + dy, cols + dx], order=1, mode="constant", cval=0.0
    )


def auto_vmax(density: np.ndarray) -> float:
    """Return the density at the top of the colormap when none is given: the
    99th percentile of the painted cells, those above a hundredth of the
    greatest density; 1 if no cell has any."""
    peak = float(density.max(initial=0.0))
    if not peak > 0:
        return 1.0
    return float(np.percentile(density[density > _PAINTED * peak], _PERCENTILE))


def density_paint(
    density: np.ndarray,
    colours: Callable[[np.ndarray], np.ndarray],
    *,
    vmax: float,
    opacity: float,
    fade: float,
    pooling: float,
    pooling_size: float,
    wobble: float,
    wobble_size: float,
    granulation: float,
    grain_size: float,
    seed: int | None,
    edge: float | None = None,
    rim: float = 0.0,
    rim_width: float = 1.0,
) -> np.ndarray:
    """Return the RGBA paint, in [0, 1], of a density on a grid of cells.

    Low-frequency noise moves the density before it is coloured, so that
    its contours stray as the edge of paint does, and empty cells stay
    empty. The density, as a share of ``vmax`` and at most 1, takes its
    colour from ``colours``; that colour's opacity, times ``opacity``,
    sets the paint's. Pigment pools, and grain settles, as in a fill.

    :param colours: maps shares of ``vmax``, from 0 to 1, to RGBA colours,
        as a colormap does
    :param vmax: the density at the top of the colours
    :param opacity: the paint's opacity where the colour is opaque
    :param fade: the share of ``vmax`` over which the paint fades in from
        clear, whatever the colours; 0 for none
    :param pooling: variation in opacity; 0 is flat
    :param pooling_size: feature size of that variation, in cells
    :param wobble: how far the contours stray, in cells
    :param wobble_size: feature size of the strays, in cells
    :param granulation: strength of the pigment grain; 0 is none
    :param grain_size: feature size of the grain, in cells
    :param seed: fixes the noise; ``None`` for a random one
    :param edge: ``None`` for paint that fades in over ``fade``; or the
        share of ``vmax`` at which the paint ends in an edge, softened over
        about a cell, as a fill's is, in place of the fade
    :param rim: with ``edge``, extra opacity at the edge
    :param rim_width: distance over which the rim fades, in cells
    """
    check_number("vmax", vmax, open_low=True)
    check_number("opacity", opacity, high=1)
    check_number("fade", fade, high=1)
    check_number("pooling", pooling)
    check_number("pooling_size", pooling_size, open_low=True)
    check_number("wobble", wobble)
    check_number("wobble_size", wobble_size, open_low=True)
    check_number("granulation", granulation)
    check_number("grain_size", grain_size, open_low=True)
    if edge is not None:
        check_number("edge", edge, high=1)
    check_number("rim", rim)
    check_number("rim_width", rim_width, open_low=True)
    r = session(seed)
    dx, dy, pool, grain = fields(
        [
            reach_spec(r, density.shape, wobble_size),
            reach_spec(r, density.shape, wobble_size),
            reach_spec(r, density.shape, pooling_size),
            grain_spec(r, density.shape, grain_size),
        ]
    )
    level = clamp(displaced(density, wobble * dx, wobble * dy) / vmax)
    rgba = np.asarray(colours(level), dtype=np.float64)
    alpha = opacity * rgba[..., 3] * (1 + pooling * pool)
    if edge is not None:
        # The paint ends where the density falls below the edge, as a fill
        # ends at its shape's edge, with a rim of pigment inside it.
        inside, outside = distance_fields([level > edge, level <= edge])
        signed = inside - outside
        coverage = clamp(0.5 - signed / 2)
        alpha = coverage * (alpha + rim * np.exp(-np.maximum(-signed, 0) / rim_width))
    elif fade > 0:
        alpha = alpha * clamp(level / fade)
    rgba[..., 3] = clamp(alpha * (1 + granulation * grain))
    return rgba


def _values(values, name: str) -> np.ndarray:
    """Return ``values`` as a 1-D array of floats."""
    try:
        return column(values, name=name).astype(np.float64)
    except (TypeError, ValueError) as error:
        msg = f"{name} must be numbers, one per point: {error}"
        raise TypeError(msg) from None


class DensityPaint(_PageArtist, ScalarMappable):
    """The density of points, painted when drawn, as the heat maps of web
    maps show it.

    Each point adds its weight times a Gaussian, as MapLibre's heatmap
    layer adds it: of peak 0.399 at the point, and 0.0044 at ``radius``,
    where it ends. The radius is a length on the page, as MapLibre's is in
    screen pixels, so the same points are denser in a smaller figure. The
    density, as a share of ``vmax`` and at most 1, takes its colour from
    ``cmap``, and that colour's opacity, times ``opacity``, sets the
    paint's. A colormap that starts clear fades the paint out as MapLibre's
    does; ``fade`` fades it in from clear with any colormap. With ``edge``,
    the paint ends in an edge where the density falls below that share of
    ``vmax``, as a fill ends at its shape's, with a rim of pigment inside
    it. The density's contours stray, as the edge of paint does.

    A colorbar drawn for it, ``fig.colorbar(layer)``, shows the colours
    as they are painted, from 0 to ``vmax``, or from 0 to 1 of the
    greatest density with ``vmax="auto"``. :attr:`cmap` is that colormap;
    the paint takes its colours from the one given, which :meth:`get_cmap`
    returns.

    :param x, y: the points, in data coordinates or in those of
        ``transform``. Points with a coordinate that is not finite are left
        out
    :param weights: a weight for each point, 0 or more; 1 each by default.
        A point of weight 10 adds as much as 10 points of weight 1
    :param radius: how far a point's influence reaches, in mm
    :param vmax: the density at the top of ``cmap``; or ``"auto"`` for the
        99th percentile of the painted cells, whatever the figure's size
    :param opacity: the paint's opacity where the colour is opaque
    :param fade: the share of ``vmax`` over which the paint fades in from
        clear, whatever the colormap; 0 for none, as MapLibre's. Not used
        with ``edge``
    :param edge: the share of ``vmax`` at which the paint ends in an edge;
        ``None`` for paint that fades in
    :param rim: with ``edge``, extra opacity at the edge
    :param rim_width: distance over which the rim fades, inside the edge
    :param pooling: variation in opacity; 0 is flat
    :param pooling_size: feature size of that variation
    :param wobble: how far the density's contours stray
    :param wobble_size: feature size of the strays
    :param granulation: strength of the pigment grain; 0 is none
    :param grain_size: feature size of the grain
    :param monochrome: paint in greys of the same lightness
    :param dpi: cells per inch of the grid paint is computed on, or
        ``"figure"`` for the resolution the figure is drawn at
    :param max_cells: the most cells in the grid; ``dpi`` is lowered, with
        a warning, to stay within it
    :param seed: an ``int`` that fixes the noise, between -(2**31 - 1) and
        2**31 - 1; or ``None`` for a random one
    :param kwargs: :class:`~matplotlib.artist.Artist` properties, such as
        ``zorder``, ``label`` or ``transform``, and ``cmap``, the colormap
        or its name; ``rcParams["image.cmap"]`` by default
    """

    _settable = (
        "x",
        "y",
        "weights",
        "radius",
        "vmax",
        "fade",
        "edge",
        "rim",
        "rim_width",
        "pooling",
        "pooling_size",
        "wobble",
        "wobble_size",
        "granulation",
        "grain_size",
        "monochrome",
        "dpi",
        "max_cells",
        "seed",
    )
    _reaches = True
    # The density is scaled by vmax alone.
    set_norm = set_clim = None

    # Set by _check() from the arguments.
    _weights: np.ndarray
    _look: dict
    _vmax: float | Literal["auto"]
    _edge: float | None
    _opacity: float
    _norm: Normalize

    def __init__(
        self,
        x: ArrayLike,
        y: ArrayLike,
        weights: ArrayLike | None = None,
        *,
        radius: float = 6,
        vmax: float | Literal["auto"] = "auto",
        opacity: float = 0.8,
        fade: float = 0.1,
        edge: float | None = None,
        rim: float = 0.4,
        rim_width: float = 1,
        pooling: float = 0.25,
        pooling_size: float = 12,
        wobble: float = 0.8,
        wobble_size: float = 5,
        granulation: float = 0.35,
        grain_size: float = 0.25,
        monochrome: bool = False,
        dpi: Dpi = 300,
        max_cells: float = MAX_CELLS,
        seed: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(arguments(locals()), kwargs)

    def _check(self, args: dict) -> dict:
        x, y = _values(args["x"], "x"), _values(args["y"], "y")
        if len(x) != len(y):
            msg = f"x and y must have the same length, not {len(x)} and {len(y)}"
            raise ValueError(msg)
        weights = args["weights"]
        w = np.ones_like(x) if weights is None else _values(weights, "weights")
        if len(w) != len(x):
            msg = f"weights needs one value per point ({len(x)}), not {len(w)}"
            raise ValueError(msg)
        if (w < 0).any():
            msg = "weights must be 0 or more"
            raise ValueError(msg)
        vmax = args["vmax"]
        if isinstance(vmax, str):
            if vmax != "auto":
                msg = f"vmax must be a positive number or 'auto', not {vmax!r}"
                raise ValueError(msg)
        else:
            check_number("vmax", vmax, open_low=True)
            vmax = float(vmax)
        check_number("radius", args["radius"], open_low=True)
        check_number("opacity", args["opacity"], high=1)
        check_number("fade", args["fade"], high=1)
        edge = args["edge"]
        if edge is not None:
            check_number("edge", edge, high=1)
            edge = float(edge)
        look = {
            name: float(args[name])
            for name in (
                "radius",
                "fade",
                "rim",
                "rim_width",
                "pooling",
                "pooling_size",
                "wobble",
                "wobble_size",
                "granulation",
                "grain_size",
            )
        }
        for name in ("rim", "pooling", "wobble", "granulation"):
            check_number(name, look[name])
        for name in ("rim_width", "pooling_size", "wobble_size", "grain_size"):
            check_number(name, look[name], open_low=True)
        good = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
        points = shapely.points(x[good], y[good])
        return {
            **_page_state(args, points, "#000000", 1),
            "_weights": w[good],
            "_look": look,
            "_vmax": vmax,
            "_edge": edge,
            "_opacity": float(args["opacity"]),
            "_norm": Normalize(0, 1 if vmax == "auto" else vmax),
        }

    def _changed(self, changed: set[str]) -> None:
        super()._changed(changed)
        if self._fitted is not None and self.axes is not None and "_look" in changed:
            # The room in the limits follows the radius; see make_room().
            self.axes.autoscale(enable=None)  # ty: ignore[invalid-argument-type]
        if changed & {"_look", "_edge", "_norm", "_opacity", "_monochrome"}:
            # A colorbar drawn for the paint takes its new look.
            self.callbacks.process("changed", self)

    def changed(self) -> None:
        """Paint anew with a new colormap, and tell the layer's colorbar."""
        self._cache = self._spare = (None, [])
        super().changed()

    @property
    def cmap(self) -> Colormap:
        """The colormap a colorbar draws: the colours of :meth:`get_cmap` as
        painted, faded in over ``fade`` or clear below ``edge``, at
        ``opacity``, in greys if ``monochrome``."""
        return faded_cmap(
            self.get_cmap(),
            self._opacity,
            grey=self._monochrome,
            fade=0.0 if self._edge is not None else self._look["fade"],
            clear_below=self._edge,
        )

    @cmap.setter
    def cmap(self, cmap) -> None:
        # Matplotlib's own setter, which ty reads as the colormap it holds.
        ScalarMappable.cmap.fset(self, cmap)  # ty: ignore[missing-attribute]

    @property
    def norm(self) -> Normalize:  # ty: ignore[incompatible-property-override]
        """The densities at the ends of :attr:`cmap`: 0 and ``vmax``, or 0
        and 1 of the greatest density with ``vmax="auto"``."""
        return self._norm

    def get_array(self) -> None:
        """Return ``None``: the density is computed when drawn, as a
        colorbar needs to know."""
        return

    def _reach(self) -> float:
        return self._look["radius"] + self._look["wobble"]

    def _legend_key(self, width: float, height: float) -> Paint:
        """Return a key for a legend box ``width`` by ``height`` mm: a
        square of the colour at the top of the colormap, as painted."""
        inset = 0.08
        square = shapely.box(
            inset * width, inset * height, (1 - inset) * width, (1 - inset) * height
        )
        top = self.get_cmap()(1.0)
        s = self._look
        return Paint(
            square,
            to_hex(top),
            self._opacity * top[3],
            monochrome=self._monochrome,
            pooling=s["pooling"],
            granulation=s["granulation"],
            grain_size=s["grain_size"],
            dpi=self._dpi,
            max_cells=self._max_cells,
            seed=self._seed,
        )

    def _images(self, panel_mm, shapes, mask, dpi=None):
        s = self._look
        frame = wash_frame(
            panel_mm,
            pad=self._reach() + 1,
            dpi=self._grid_dpi() if dpi is None else dpi,
            max_cells=self._max_cells,
        )
        cell = frame.cell
        # Points sent off the plane are empty, and have no coordinates.
        xy = np.column_stack([shapely.get_x(shapes), shapely.get_y(shapes)])
        density = density_grid(frame, xy, self._weights, s["radius"])
        vmax = auto_vmax(density) if self._vmax == "auto" else self._vmax
        cmap = self.get_cmap()
        colours = faded_cmap(cmap, 1.0, grey=True) if self._monochrome else cmap
        rgba = density_paint(
            density,
            colours,
            vmax=vmax,
            opacity=self._opacity,
            fade=s["fade"],
            pooling=s["pooling"],
            pooling_size=s["pooling_size"] / cell,
            wobble=s["wobble"] / cell,
            wobble_size=s["wobble_size"] / cell,
            granulation=s["granulation"],
            grain_size=s["grain_size"] / cell,
            seed=self._seed,
            edge=self._edge,
            rim=s["rim"],
            rim_width=s["rim_width"] / cell,
        )
        return [(r_bytes(rgba), frame)]
