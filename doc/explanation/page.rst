Paint on the page
=================

Watercolour has a physical scale. A rim of pigment is about half a millimetre wide whether the painting is a postcard or a poster. aquarelle, like ggwatercolor, gives every length in millimetres on the page, not in data units.

So paint can't be computed when you call :func:`aquarelle.fill`: the size of the axes on the page isn't known until the figure is drawn. :class:`aquarelle.Paint`, :class:`aquarelle.Wash` and :class:`aquarelle.Brush` are Matplotlib artists that compute their paint in ``draw()``. At that point they:

1. measure the axes in millimetres
2. lay a grid of square cells over them, ``dpi`` cells to the inch, with a margin for paint that strays past the edge
3. move the shapes to millimetres on the grid, through the artist's ``transform``: from data coordinates by default
4. compute opacities on the grid, and draw them as images

A brush stroke is computed on the part of the grid that covers it, so a short stroke is cheap. :class:`aquarelle.Hachure` lays its own grid, two cells to each gap between lines, resamples the heights onto it, and traces lines in ``draw()`` as well.

Paint keeps its look at any size. Resize the figure and the grid grows; the rim stays half a millimetre wide. Paint doesn't depend on the resolution you save at, either: ``savefig(dpi=...)`` changes how finely the images are resampled, not the grid they were computed on.

Each paint is computed once for a given size of axes, and kept until the axes' size, limits or scales, or the result of the artist's transform, change. Saving with ``bbox_inches="tight"`` draws a figure twice, but paints it once.

``dpi`` sets the cost. The grid for an A4 page at 300 cells to the inch has about 9 million cells. If a grid would have more than ``max_cells`` (25 million by default), aquarelle lowers ``dpi`` to fit and issues a :class:`~aquarelle.ResolutionWarning`.
