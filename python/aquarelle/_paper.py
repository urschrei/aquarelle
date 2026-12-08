"""Paper: a textured figure background and a matching style.

After ggwatercolor's ``theme_paper()`` and ``element_paper()``.
"""

from __future__ import annotations

import numpy as np
from cycler import cycler
from matplotlib.artist import Artist, allow_rasterization
from matplotlib.colors import to_hex, to_rgb
from matplotlib.figure import Figure, SubFigure
from matplotlib.image import BboxImage

from matplotlib.typing import ColorType
from aquarelle._colour import colour_bytes, r_bytes
from aquarelle._noise import grain_field
from aquarelle._paint import check_number, check_seed, clamp, session
from aquarelle._properties import Antialiased, Settable, arguments, drawn_dpi
from aquarelle._raster import MAX_CELLS, MM_PER_INCH, Frame, capped_dpi

#: Named paper colours.
PAPERS = {"neutral": "#F4F3ED", "warm": "#F4F1E4"}

#: The default ink: text and lines.
INK = "#4A3B2E"

#: The colours of :func:`paper_style`'s cycle: burnt sienna, cerulean, yellow
#: ochre (ggwatercolor's), indigo, violet and viridian. Every pair stays
#: distinct, and distinct from the ink, under simulated protanopia,
#: deuteranopia and tritanopia.
PIGMENTS = ("#B9794F", "#4E9DB5", "#D9B25A", "#253171", "#7259A8", "#28706B")


def paper_colour(paper: str) -> str:
    """Return the colour of a named paper, or ``paper`` itself."""
    return PAPERS.get(paper, paper)


def paper_raster(
    dims: tuple[int, int],
    colour,
    texture: float,
    grain_size: float,
    seed: int | None = None,
) -> np.ndarray:
    """Return ``(rows, cols, 4)`` RGBA bytes of textured paper.

    :param texture: strength of the texture, from 0 (flat) to 1
    :param grain_size: feature size of the texture, in cells
    """
    relief = grain_field(session(seed), dims, grain_size)
    shade = 1 + texture * relief
    channels = colour_bytes([colour])[0] / 255
    rgba = np.full((*relief.shape, 4), 255, dtype=np.uint8)
    for c in range(3):
        rgba[..., c] = r_bytes(clamp(channels[c] * shade))
    return rgba


class Paper(Settable, Antialiased, Artist):
    """Textured paper behind a figure, drawn at the figure's size.

    :param color: a paper name (``"neutral"`` or ``"warm"``) or a colour
    :param texture: strength of the texture, from 0 (flat) to 1
    :param grain_size: feature size of the texture, in mm
    :param dpi: cells per inch of the texture
    :param seed: an ``int`` that fixes the noise, between -(2**31 - 1) and
        2**31 - 1: the same seed paints the same layer, as it does in
        ggwatercolor; or ``None`` for a random one
    """

    zorder = -1

    _settable = ("texture", "grain_size", "dpi", "seed")

    # Set by _check() from the arguments.
    _colour: str
    _texture: float
    _grain_size: float
    _dpi: float
    _seed: int

    def __init__(
        self,
        color: ColorType = "neutral",
        *,
        texture: float = 0.05,
        grain_size: float = 0.35,
        dpi: float = 200,
        seed: int | None = 1,
        **kwargs,
    ) -> None:
        args = arguments(locals())
        super().__init__()
        # The sheet and its frame, and the sheet as drawn: averaged into
        # pixels, or not.
        self._cache: tuple[object, list[tuple[np.ndarray, Frame]]] = (None, [])
        self._drawn: tuple[object, list[tuple[np.ndarray, Frame]]] = (None, [])
        self._apply(args)
        self.set(**kwargs)

    def _check(self, args: dict) -> dict:
        args["seed"] = seed = check_seed(args["seed"])
        check_number("texture", args["texture"], high=1)
        check_number("grain_size", args["grain_size"], open_low=True)
        check_number("dpi", args["dpi"], open_low=True)
        return {
            "_colour": to_hex(to_rgb(paper_colour(args["color"]))),
            "_texture": args["texture"],
            "_grain_size": args["grain_size"],
            "_dpi": args["dpi"],
            "_seed": seed,
        }

    def _changed(self, changed: set[str]) -> None:
        self._cache = self._drawn = (None, [])

    def set_color(self, color) -> None:
        """Set the paper's colour: a paper name (``"neutral"`` or
        ``"warm"``) or a colour. :func:`add_paper` also gives the figure's
        background the paper's colour; change that with
        ``fig.set_facecolor()``."""
        self._configure({"color": color})

    def get_color(self) -> str:
        """Return the paper's colour, a paper name or a colour."""
        return self._args["color"]

    @allow_rasterization
    def draw(self, renderer) -> None:
        """Draw the paper over the whole figure."""
        if not self.get_visible() or self.figure is None:
            return
        bbox = self.figure.bbox
        ppi = renderer.points_to_pixels(72.0)
        size_in = (bbox.width / ppi, bbox.height / ppi)
        if self._cache[0] != size_in:
            dpi = capped_dpi(
                (size_in[0] * MM_PER_INCH, size_in[1] * MM_PER_INCH),
                self._dpi,
                MAX_CELLS,
            )
            dims = (
                max(1, int(np.ceil(size_in[1] * dpi))),
                max(1, int(np.ceil(size_in[0] * dpi))),
            )
            sheet = paper_raster(
                dims,
                self._colour,
                self._texture,
                self._grain_size * dpi / MM_PER_INCH,
                self._seed,
            )
            cell = MM_PER_INCH / dpi
            rows, cols = dims
            frame = Frame(cell, rows, cols, 0.0, cols * cell, 0.0, rows * cell)
            self._cache = (size_in, [(sheet, frame)])
        key = (self._cache[0], self._antialiased, drawn_dpi(renderer))
        if self._drawn[0] != key:
            self._drawn = (key, self._averaged(self._cache[1], renderer))
        image = BboxImage(bbox, interpolation="bilinear", origin="upper")
        image.set_figure(self.figure)
        image.set_data(self._drawn[1][0][0])
        image.draw(renderer)
        self.stale = False


def paper_style(paper: str = "neutral", ink: str = INK, base_size: float = 11) -> dict:
    """Return Matplotlib settings for plots on paper, after ``theme_paper()``.

    Use with :func:`matplotlib.pyplot.style.context` or
    :func:`matplotlib.pyplot.style.use`. The paper fills the figure; the axes
    have no background or frame, light grid lines and no tick marks, and
    layers take their colours in turn from :data:`PIGMENTS`.
    """
    paper = to_hex(to_rgb(paper_colour(paper)))
    ink = to_hex(to_rgb(ink))
    grid = to_hex(0.85 * np.array(to_rgb(paper)) + 0.15 * np.array(to_rgb(ink)))
    return {
        "figure.facecolor": paper,
        "savefig.facecolor": paper,
        "axes.facecolor": "none",
        "axes.edgecolor": "none",
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "grid.color": grid,
        "grid.linewidth": 0.6,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "legend.frameon": False,
        "font.size": base_size,
        "axes.prop_cycle": cycler(color=PIGMENTS),
    }


def check_figure(figure) -> None:
    """Refuse ``figure`` if it is not a Matplotlib Figure or SubFigure."""
    if not isinstance(figure, (Figure, SubFigure)):
        msg = (
            "add_paper() takes the figure first: figure must be a Matplotlib "
            f"Figure, such as one from plt.figure(), not {type(figure).__name__}"
        )
        raise TypeError(msg)


def add_paper(
    figure: Figure | SubFigure, color: ColorType = "neutral", **kwargs
) -> Paper:
    """Lay textured paper behind ``figure``. Takes the arguments of :class:`Paper`."""
    check_figure(figure)
    paper = Paper(color, **kwargs)
    figure.add_artist(paper)
    figure.patch.set_facecolor(paper._colour)
    return paper
