Paint your first map
====================

In this tutorial you'll paint some islands, wash the sea around them, and put the result on paper. You'll need aquarelle installed; everything else comes with it.

Make some shapes
----------------

aquarelle paints polygons: shapely geometries, a GeoSeries, or a GeoDataFrame. Make three islands:

.. plot::
   :context: reset
   :include-source:
   :nofigs:

   import matplotlib.pyplot as plt
   import numpy as np
   import shapely

   import aquarelle


   def island(x, y, r, phase):
       t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
       rr = r * (1 + 0.25 * np.sin(3 * t + phase) + 0.1 * np.sin(7 * t + 2 * phase))
       return shapely.Polygon(np.column_stack([x + rr * np.cos(t), y + rr * np.sin(t)]))


   islands = [island(14, 15, 9, 0.3), island(31, 11, 5, 2.1), island(30, 24, 4, 0.7)]

Paint them
----------

:func:`aquarelle.fill` paints shapes onto an axes and fits its limits to them:

.. plot::
   :context: close-figs
   :include-source:

   fig, ax = plt.subplots(figsize=(6, 4))
   aquarelle.fill(ax, islands, color=["#B9794F", "#D9B25A", "#B9794F"], seed=1929)
   ax.set_aspect("equal")

The paint pools, strays a little from each edge, and gathers in a rim. The ``seed`` fixes the noise: run this again and you'll get the same picture.

Wash the sea
------------

:func:`aquarelle.wash` lays a band of colour around shapes that fades away from them. Draw it first, so the paint sits on top:

.. plot::
   :context: close-figs
   :include-source:

   fig, ax = plt.subplots(figsize=(6, 4))
   aquarelle.wash(ax, islands, width=4, seed=1929)
   aquarelle.fill(ax, islands, color=["#B9794F", "#D9B25A", "#B9794F"], seed=1929)
   ax.set_aspect("equal")

Put it on paper
---------------

:func:`aquarelle.paper_style` gives the figure a paper colour and quiet axes; :func:`aquarelle.add_paper` adds texture:

.. plot::
   :context: close-figs
   :include-source:

   with plt.style.context(aquarelle.paper_style("warm")):
       fig, ax = plt.subplots(figsize=(6, 4))
       aquarelle.add_paper(fig, "warm", texture=0.3)
       aquarelle.wash(ax, islands, width=4, seed=1929)
       aquarelle.fill(ax, islands, color=["#B9794F", "#D9B25A", "#B9794F"], seed=1929)
       ax.set_aspect("equal")

Next steps
----------

* :doc:`../how-to/wash-coastline` shows how to keep washes off land
* :doc:`../how-to/colour-shapes` colours shapes from data and blends overlapping paint
* :doc:`../explanation/page` explains why lengths are millimetres on the page
