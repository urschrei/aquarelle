Paint on the page
=================

Watercolour has a physical scale. A rim of pigment is about half a millimetre wide whether the painting is a postcard or a poster. aquarelle, like ggwatercolor, gives every length in millimetres on the page, not in data units.

So paint can't be computed when you call :func:`aquarelle.fill`: the size of the axes on the page isn't known until the figure is drawn. :class:`aquarelle.Paint`, :class:`aquarelle.Wash` and :class:`aquarelle.Brush` are Matplotlib artists that compute their paint in ``draw()``. At that point they:

1. measure the axes in millimetres
2. lay a grid of square cells over them, ``dpi`` cells to the inch, with a margin for paint that strays past the edge
3. move the shapes to millimetres on the grid, through the artist's ``transform``: from data coordinates by default
4. compute opacities on the grid, lay the layers over one another, and draw the result as one image, or a few

A brush stroke is computed on the part of the grid that covers it, so a short stroke is cheap. :class:`aquarelle.Hachure` lays its own grid, two cells to each gap between lines, resamples the heights onto it, and traces lines in ``draw()`` as well.

Paint keeps its look at any size. Resize the figure and the grid grows; the rim stays half a millimetre wide. Paint doesn't depend on the resolution you save at, either: ``savefig(dpi=...)`` changes how finely the images are resampled, not the grid they were computed on. ``dpi="figure"`` is the exception you can ask for: the grid then has as many cells to the inch as the figure is drawn with, so paint on screen is computed at the figure's ``dpi``, coarse and quick, and ``savefig()`` computes it again at the resolution it saves at. Paint drawn this way looks a little different on screen and in the file, as noise of the same size lands on a finer grid; use a number to keep the two the same.

Where a figure is drawn at a lower resolution than the grid, as on screen, each pixel is the mean of the cells it covers, with colour weighted by opacity, so the grain on screen is the grain in the file, seen from further away. The averaged cells start on a pixel's edge, so that Matplotlib draws each on one pixel. ``antialiased=False``, or ``set_antialiased(False)``, gives the cells to Matplotlib as they are: it samples them at the centre of each pixel and does not average the cells between, so the grain looks rougher than it does at the grid's resolution: about one and a half times as rough at 100 to 150 dpi. The texture of :class:`aquarelle.Paper` is averaged in the same way.

Each paint is computed once for a given size of axes, and kept until the axes' size, limits or scales, the result of the artist's transform, or the resolution the figure is drawn at, change. The paint for the limits before is kept as well, so going back a step in Matplotlib's toolbar, or saving a figure and going on drawing it on screen, costs nothing. Saving with ``bbox_inches="tight"`` draws a figure twice, but paints it once.

Millimetres, not points
-----------------------

Matplotlib gives line widths and marker sizes in points, 72 to the inch. aquarelle gives every length in millimetres, its line widths and dot sizes included, so that the strokes, dots and hachures of a painting are measured in the same unit as the wobble, rim and grain of its paint. A point is about 0.35 mm, and a millimetre about 2.83 points: a brush stroke with ``width=1`` is about as wide as a Matplotlib line with ``linewidth=2.8``. A dot's ``size`` is its diameter in millimetres, not an area in points squared as for :meth:`~matplotlib.axes.Axes.scatter`. ``dpi`` is not a length but a resolution: cells to the inch, as Matplotlib's ``dpi`` is.

Room for paint
--------------

The axes' limits are in data units, but a wash reaches past its shapes in millimetres. :func:`aquarelle.wash` makes room for it. When Matplotlib autoscales the limits, aquarelle works out how many data units the wash's reach takes at the axes' size and aspect, the room itself included, and grows the data limits by that much. Matplotlib's margins are added beyond, and limits you set yourself are kept. The data limits only grow, so later layers keep the room.

The room fits the axes as they are when the limits are autoscaled, which is usually when the figure is first drawn. A layout engine sizes the axes after that, usually larger, and resizing the figure or changing the aspect afterwards changes the scale too; the room is then more or less than the reach. ``ax.autoscale_view()`` works it out again, and adds room where there is too little. It takes none away, because the data limits only grow. Where the reach is more than about a third of the axes, the room stops at the shapes' own width, so that they stay in view, and the faint outer edge of the wash can be cut off. Fills, dots and brush strokes stray from their shapes by much less, usually within Matplotlib's margins, and get no room.

How paint is computed
---------------------

Fills are computed in batches of about a million cells. The noise fields and the distances to each shape's edge in a batch are computed together in Rust, on as many threads as the process may use, at most eight; little work stays on one thread. Threads last for one call, so none are left running, and none are carried into a process forked later. Each thread computes its own part of the grid, so the result doesn't depend on how many there are. The opacities are then computed in NumPy, a fill at a time.

The layers of an artist are laid over one another before Matplotlib sees them, so it resamples one image, not one per mark. Layers far apart, such as two dots in opposite corners, are kept as separate images where one image covering both would cost more than the two, and layers are merged only up to about 8 million cells. Paint with ``blend="multiply"`` is multiplied into one image in any case.

``dpi`` sets the cost. The grid for an A4 page at 300 cells to the inch has about 9 million cells. Noise and distances take most of the time, in proportion to the cells, and a fill computes them on the part of the grid around its shape, so 5,000 small dots cost about as much as a page of large fills. Memory is about 50 bytes a cell for a batch of fills, and four bytes a cell, twice, for the images kept. If a grid would have more than ``max_cells`` (25 million by default), aquarelle lowers ``dpi`` to fit and issues a :class:`~aquarelle.ResolutionWarning`.
