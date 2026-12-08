Paint lines with a brush
========================

:func:`aquarelle.brush` paints each line as one stroke. Lengths, ``width`` included, are millimetres on the page.

Paint rivers
------------

Pass LineStrings, MultiLineStrings or a GeoSeries of them; each part of a MultiLineString is a stroke of its own. ``color``, ``opacity`` and ``width`` take one value, or one per line. Here are Ireland's larger rivers, the Shannon widest, and its lakes, from the data that comes with aquarelle:

.. plot::
   :include-source:
   :scale: 50
   :align: center

   import geopandas as gpd
   import matplotlib.pyplot as plt

   import aquarelle
   from aquarelle.datasets import ireland, ireland_water

   plt.style.use(aquarelle.paper_style())
   island = gpd.read_file(ireland()).to_crs("EPSG:2157").union_all()
   water = gpd.read_file(ireland_water()).to_crs("EPSG:2157")
   lakes = water[water["kind"] == "lake"]
   rivers = water[water["kind"] == "river"]

   fig, ax = plt.subplots(figsize=(3.5, 4.5), layout="compressed")
   aquarelle.fill(ax, island, color="#D9B25A", opacity=0.3, seed=1)
   aquarelle.fill(ax, lakes, color="#4E9DB5", opacity=0.7, seed=1)
   aquarelle.brush(ax, rivers, color="#4E9DB5", width=(rivers["name"] == "Shannon") * 0.6 + 0.8, seed=1)
   gpd.GeoSeries([island]).boundary.plot(ax=ax, color="#5E4A36", linewidth=0.3)
   ax.set_axis_off()

Strokes sit above fills, as Matplotlib's lines do.

Paint lines from data
---------------------

Pass a line as an ``(n, 2)`` array of x and y, or several lines as a list of them:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   plt.style.use(aquarelle.paper_style())
   x = np.linspace(0, 10, 200)
   lines = [np.column_stack([x, np.sin(x + k) + 2 * k]) for k in range(3)]

   fig, ax = plt.subplots(figsize=(7, 4.5))
   aquarelle.brush(
       ax, lines, color=["#4E9DB5", "#B9794F", "#28706B"], width=[1, 1.5, 2], seed=7
   )

A row with NaN is dropped, and the stroke joins the points either side of it.

Shape the stroke
----------------

``width_variation`` sets how much the width changes along a stroke, and ``variation_size`` how quickly. ``taper`` is the distance from each end over which the stroke narrows. For a line of constant width with square ends, set both to 0:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   plt.style.use(aquarelle.paper_style())
   x = np.linspace(0, 10, 200)
   fig, ax = plt.subplots(figsize=(7, 3))
   aquarelle.brush(ax, np.column_stack([x, np.sin(x)]), width=2, seed=7)
   aquarelle.brush(
       ax,
       np.column_stack([x, np.sin(x) - 3]),
       width=2,
       width_variation=0,
       taper=0,
       seed=7,
   )

Paint with a dry brush
----------------------

``pigment_variation`` lets the paint run thin along the stroke, as a brush does when it runs low. ``dry_brush`` breaks the thin passages into streaks:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   plt.style.use(aquarelle.paper_style())
   x = np.linspace(0, 10, 200)
   fig, ax = plt.subplots(figsize=(7, 3))
   aquarelle.brush(
       ax,
       np.column_stack([x, np.sin(x)]),
       width=4,
       pigment_variation=0.6,
       dry_brush=0.8,
       seed=7,
   )

The thin passages fall at random, so on a chart they don't reflect the data. You should use them with care.
