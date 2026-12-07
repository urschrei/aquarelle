Show relief with hachures
=========================

:func:`aquarelle.hachure` draws fine lines down each slope, as on engraved maps. Lines are heavier where the ground is steeper, and level ground stays bare. ``separation``, ``smoothing`` and ``min_length`` are millimetres on the page, so the lines keep their spacing at any map scale.

Draw hachures from a grid of heights
------------------------------------

Wrap the heights, in metres, in an :class:`aquarelle.Elevation` with the outer edges of the grid. The first row is the top. NaN marks unknown heights, such as the sea, which get no lines:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   # An island 8 km across, on a 50 m grid.
   x = np.linspace(0, 8000, 160)
   y = np.linspace(6000, 0, 120)
   xx, yy = np.meshgrid(x, y)
   z = 320 * np.exp(-((xx - 3000) ** 2 + (yy - 3300) ** 2) / 2e6)
   z += 180 * np.exp(-((xx - 5800) ** 2 + (yy - 2500) ** 2) / 1.5e6)
   z[z < 15] = np.nan
   island = aquarelle.Elevation(z, bounds=(0, 0, 8000, 6000))

   fig, ax = plt.subplots(figsize=(6, 4.5))
   aquarelle.hachure(ax, island, seed=1)
   ax.set_aspect("equal")

With no coordinate reference system, the grid's coordinates are taken to be metres in the axes' coordinates.

Light the land from one side
----------------------------

``light`` is the compass bearing the light comes from. Lines are thinner on slopes that face the light and heavier on slopes that face away. Mapmakers usually light from the north-west:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   x = np.linspace(0, 8000, 160)
   y = np.linspace(6000, 0, 120)
   xx, yy = np.meshgrid(x, y)
   z = 320 * np.exp(-((xx - 3000) ** 2 + (yy - 3300) ** 2) / 2e6)
   z += 180 * np.exp(-((xx - 5800) ** 2 + (yy - 2500) ** 2) / 1.5e6)
   z[z < 15] = np.nan
   island = aquarelle.Elevation(z, bounds=(0, 0, 8000, 6000))

   fig, ax = plt.subplots(figsize=(6, 4.5))
   aquarelle.hachure(ax, island, light=315, seed=1)
   ax.set_aspect("equal")

Keep lines off some of the land
-------------------------------

``mask`` takes polygons that get no lines; ``clip`` takes the only polygons that get them. Both are in the axes' coordinates. Use ``clip`` when the sea in your heights has values, not NaN: smoothing spreads the heights of the coast into the sea, and a clip keeps the lines on the land.

Draw on a map in another coordinate system
------------------------------------------

Give the elevation's coordinate reference system as ``crs`` of the :class:`~aquarelle.Elevation`, and the axes' as ``crs`` of :func:`~aquarelle.hachure`. The heights are resampled onto the axes' grid as GDAL's bilinear warper does. This needs pyproj: ``pip install aquarelle[geo]``.

.. code-block:: python

   elevation = aquarelle.Elevation(heights, bounds, crs="EPSG:2157")
   aquarelle.hachure(ax, elevation, crs="EPSG:4326")

Map a large area
----------------

``min_slope`` and ``steep_slope`` are slopes of the ground, measured at the resolution of the page. On a map of a large area one millimetre covers kilometres, slopes across that distance are gentle, and few lines are drawn. ``exaggeration`` multiplies the heights before the slopes are measured; ``exaggeration="auto"`` brings the steepest ground in view to ``steep_slope``. A large area also wants more ``smoothing``, about 1 mm, to keep the lines long.
