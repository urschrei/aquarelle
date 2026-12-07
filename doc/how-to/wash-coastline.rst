Wash a coastline
================

A wash fades out over ``width`` millimetres from its shapes. Pass land as ``mask`` to keep the wash off it.

Keep a wash off land
--------------------

Here the sea is washed around one island, but not over the mainland beside it:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import shapely

   import aquarelle

   island = shapely.Point(0, 0).buffer(2)
   mainland = shapely.box(2.6, -4, 8, 4)

   fig, ax = plt.subplots(figsize=(6, 3.5))
   aquarelle.wash(ax, island, width=5, mask=mainland, seed=3)
   aquarelle.fill(ax, [island, mainland], color=["#B9794F", "#D9B25A"], seed=3)
   ax.set_aspect("equal")

``mask_tolerance`` grows the mask by that many millimetres, which closes narrow gaps between it and the shapes. It's 0.5 by default.

Wash inside a shape
-------------------

``direction="in"`` washes the inside of the shapes, along their edges, for lakes or seas drawn as polygons. ``direction="both"`` washes both sides. An inward wash doesn't run along an edge that a shape shares with the mask:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import shapely

   import aquarelle

   sea = shapely.box(0, 0, 7, 6)
   land = shapely.box(7, 0, 12, 6)

   fig, ax = plt.subplots(figsize=(6, 3.5))
   aquarelle.wash(ax, sea, direction="in", width=6, mask=land, seed=3)
   aquarelle.fill(ax, land, color="#D9B25A", seed=3)
   ax.set_aspect("equal")
