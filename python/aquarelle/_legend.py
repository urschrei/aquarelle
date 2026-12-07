"""Legend keys for painted artists, drawn as ggwatercolor draws them.

A key is a painted swatch, disc or stroke with the artist's own settings,
or a flat rectangle for a wash. The handlers are registered with
Matplotlib's legends when aquarelle is imported.
"""

from __future__ import annotations

from matplotlib.legend import Legend
from matplotlib.patches import Rectangle

from aquarelle._artist import Painted, Wash, _PageArtist
from aquarelle._raster import MM_PER_INCH

_MM_PER_POINT = MM_PER_INCH / 72


class HandlerPainted:
    """Draws the key of a painted artist, the size of the legend's handle box."""

    def legend_artist(self, legend, orig_handle, fontsize, handlebox):
        """Add the key to ``handlebox`` and return it."""
        artist = orig_handle.artist if isinstance(orig_handle, Painted) else orig_handle
        x0, y0 = -handlebox.xdescent, -handlebox.ydescent
        width, height = handlebox.width, handlebox.height
        if not len(artist._colours):
            # Nothing painted: a blank key.
            key = Rectangle((x0, y0), width, height, visible=False)
        elif isinstance(artist, Wash):
            key = Rectangle(
                (x0, y0),
                width,
                height,
                facecolor=artist._colour(artist._colours[0]),
                alpha=artist._alphas[0],
                edgecolor="none",
            )
        else:
            key = artist._legend_key(
                width * _MM_PER_POINT, height * _MM_PER_POINT
            ).in_box((x0, y0, width, height))
        key.set_transform(handlebox.get_transform())
        handlebox.add_artist(key)
        return key


Legend.update_default_handler_map(
    {Painted: HandlerPainted(), _PageArtist: HandlerPainted()}
)
