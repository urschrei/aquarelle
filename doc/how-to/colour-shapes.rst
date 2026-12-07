Colour and blend shapes
=======================

Colour shapes from a column
---------------------------

``color`` and ``alpha`` take one value, or one per shape. Map a column of a GeoDataFrame to colours with a colormap:

.. plot::
   :include-source:

   import geopandas as gpd
   import matplotlib.pyplot as plt
   import shapely

   import aquarelle

   cells = gpd.GeoDataFrame(
       {"value": [0.1, 0.4, 0.7, 1.0]},
       geometry=[shapely.box(x, 0, x + 0.9, 1) for x in range(4)],
   )
   colours = plt.get_cmap("YlOrBr")(cells["value"])

   fig, ax = plt.subplots(figsize=(6, 2))
   aquarelle.fill(ax, cells, color=colours, alpha=0.7, seed=1)
   ax.set_aspect("equal")

Paint shapes together
---------------------

Each shape is painted with its own noise. ``by="fill"`` paints shapes of the same colour and opacity as one, so that, for example, the parts of a country share a pattern.

Blend overlapping paint
-----------------------

By default, later shapes are painted over earlier ones. ``blend="multiply"`` mixes overlapping paint like layers of transparent pigment:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import shapely

   import aquarelle

   discs = [shapely.Point(x, 0).buffer(1) for x in (0, 1.2)]

   fig, ax = plt.subplots(figsize=(5, 3))
   aquarelle.fill(ax, discs, color=["#B9794F", "#4E9DB5"], alpha=0.6, blend="multiply", seed=2)
   ax.set_aspect("equal")

Paint in grey
-------------

``monochrome=True`` swaps each colour for a grey of the same lightness, for print output.
