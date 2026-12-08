Paint your first map
====================

In this tutorial you'll paint the Aran Islands, wash the sea around them, outline their coasts, and put the map on paper with its relief. You'll need aquarelle with its ``geo`` extra, which brings GeoPandas and pyproj: ``uv add "aquarelle[geo]"`` or ``pip install "aquarelle[geo]"``.

Load the islands
----------------

aquarelle comes with a small map of the Aran Islands (Oileáin Árann), at the mouth of Galway Bay, and the coast of County Clare beside them. Read it with geopandas, then project it to Irish Transverse Mercator so that distances are metres. Set Matplotlib's style to :func:`aquarelle.paper_style`, which gives figures a paper colour and quiet axes:

.. plot::
   :context: reset
   :include-source:
   :nofigs:

   import geopandas as gpd
   import matplotlib.pyplot as plt

   import aquarelle
   from aquarelle.datasets import aran_islands

   plt.style.use(aquarelle.paper_style("warm"))
   aran = gpd.read_file(aran_islands()).to_crs("EPSG:2157")
   islands = aran[aran["kind"] == "island"]
   clare = aran[aran["kind"] == "mainland"]

Paint them
----------

:func:`aquarelle.fill` paints shapes onto an axes and fits its limits to them:

.. plot::
   :context: close-figs
   :include-source:

   fig, ax = plt.subplots(figsize=(7, 3.5))
   aquarelle.fill(ax, islands, color="#B9794F", seed=1929)
   ax.set_aspect("equal")
   ax.set_axis_off()

The paint pools, strays a little from each coast, and gathers in a rim. Each island is painted with its own noise. Using ``seed`` fixes that noise, allowing it to be reproduced exactly.

Wash the sea
------------

:func:`aquarelle.wash` lays a band of colour around shapes that fades away from them. Draw it first, so the paint sits on top:

.. plot::
   :context: close-figs
   :include-source:

   fig, ax = plt.subplots(figsize=(7, 3.5))
   aquarelle.wash(ax, islands, width=3, seed=1929)
   aquarelle.fill(ax, islands, color="#B9794F", seed=1929)
   ax.set_aspect("equal")
   ax.set_axis_off()

``width`` is in millimetres on the page, not metres on the ground: see :doc:`../explanation/page`.

Outline the coasts
------------------

:func:`aquarelle.brush` paints lines as brush strokes. Each line is a single stroke which swells and narrows along its length and tapers at its ends. Polygons are not lines, so pass the islands' outlines, their ``boundary``:

.. plot::
   :context: close-figs
   :include-source:

   fig, ax = plt.subplots(figsize=(7, 3.5))
   aquarelle.fill(ax, islands, color="#B9794F", seed=1929)
   aquarelle.brush(ax, islands.boundary, color="#6B4A33", width=0.5, seed=1929)
   ax.set_aspect("equal")
   ax.set_axis_off()

``width`` is in millimetres too. Strokes sit **above** fills, as Matplotlib's lines do.

Put it on paper
---------------

:func:`aquarelle.add_paper` lays textured paper behind the figure; a light texture keeps the map easy to read. Here the Clare coast joins the map, and the axes fill the figure:

.. plot::
   :context: close-figs
   :include-source:

   x0, x1, y0, y1 = 473_500, 517_000, 691_500, 716_200

   fig = plt.figure(figsize=(7, 7 * (y1 - y0) / (x1 - x0)))
   ax = fig.add_axes((0, 0, 1, 1))
   aquarelle.add_paper(fig, "warm", texture=0.05)
   aquarelle.wash(ax, islands, width=3, mask=clare, seed=1929)
   aquarelle.fill(ax, islands, color="#B9794F", seed=1929)
   aquarelle.fill(ax, clare, color="#D9B25A", seed=1929)
   aquarelle.brush(ax, islands.boundary, color="#6B4A33", width=0.5, seed=1929)
   ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
   ax.set_axis_off()

Show the relief
---------------

:func:`aquarelle.datasets.aran_elevation` holds heights of the same land, from the Copernicus DEM. :func:`aquarelle.hachure` draws lines down each slope, heavier where the ground is steeper. The heights are in longitude and latitude, so ``crs`` gives the map's system, and they are resampled onto it. ``light=315`` lights the land from the north-west:

.. plot::
   :context: close-figs
   :include-source:

   from aquarelle.datasets import aran_elevation

   fig = plt.figure(figsize=(7, 7 * (y1 - y0) / (x1 - x0)))
   ax = fig.add_axes((0, 0, 1, 1))
   aquarelle.add_paper(fig, "warm", texture=0.05)
   aquarelle.wash(ax, islands, width=3, mask=clare, seed=1929)
   aquarelle.fill(ax, islands, color="#B9794F", seed=1929)
   aquarelle.fill(ax, clare, color="#D9B25A", seed=1929)
   aquarelle.hachure(ax, aran_elevation(), crs="EPSG:2157", light=315, seed=1929)
   aquarelle.brush(ax, islands.boundary, color="#6B4A33", width=0.5, seed=1929)
   ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
   ax.set_axis_off()

Hachures sit between fills and brush strokes. The cliffs on the west of Inis Mór and the terraces of the Burren get the heaviest lines.

.. note::

   Heights produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. Coastlines © Tailte Éireann, CC BY 4.0.

Next steps
----------

* :doc:`../how-to/wash-coastline` shows how to keep washes off land
* :doc:`../how-to/colour-shapes` colours shapes from data and blends overlapping paint
* :doc:`../how-to/brush-lines` paints lines from data, and dry-brush strokes
* :doc:`../how-to/hachure-relief` shows the relief of the land with hachures
* :doc:`../how-to/paint-settings` makes the paint flatter or stronger
* :doc:`../explanation/page` explains why lengths are millimetres on the page
