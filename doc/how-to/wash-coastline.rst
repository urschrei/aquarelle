Wash a coastline
================

:func:`aquarelle.wash` lays a band of colour along the edges of shapes that fades out over ``width`` millimetres, as mapmakers once washed the sea along a coast. The examples use the counties of Ireland that come with aquarelle, projected to Irish Transverse Mercator:

.. plot::
   :context: reset
   :include-source:
   :nofigs:

   import geopandas as gpd
   import matplotlib.pyplot as plt

   import aquarelle
   from aquarelle.datasets import ireland

   plt.style.use(aquarelle.paper_style())
   counties = gpd.read_file(ireland()).to_crs("EPSG:2157")
   island = counties.union_all()
   republic = counties[counties["jurisdiction"] == "Ireland"]
   north = counties[counties["jurisdiction"] == "Northern Ireland"]

Wash the sea along a coast
--------------------------

Draw the wash first, so that the paint of the land sits on top. The wash runs on under its own shapes for ``tuck`` millimetres, 0.3 by default, so that where the paint of the land strays inside the coast, the wash shows instead of bare paper:

.. plot::
   :context: close-figs
   :include-source:
   :scale: 50
   :align: center

   fig, ax = plt.subplots(figsize=(3.5, 4.5), layout="compressed")
   aquarelle.wash(ax, island, width=6, seed=1)
   aquarelle.fill(ax, island, color="#D9B25A", opacity=0.4, seed=1)
   counties.boundary.plot(ax=ax, color="#5E4A36", linewidth=0.3)
   ax.set_axis_off()

Autoscaling expands the limits to fit an outward wash, which reaches up to ``width * (1 + roughness)`` mm past its shapes; ``ax.margins(0)`` removes Matplotlib's extra margin beyond that reach. Layout engines such as ``layout="compressed"`` resize the axes after autoscaling and can leave extra space, as above; for an exact fit, position the axes with ``fig.subplots_adjust()``.

If you set the axes' limits yourself, the wash is clipped at the axes' edges; ``clip_on=False`` lets it extend past them.

Keep a wash off land
--------------------

A wash runs along every edge of its shapes, land borders included. Pass the land beside them as ``mask`` to keep the wash off it. Here the Republic is washed along its coast, but not over Northern Ireland:

.. plot::
   :context: close-figs
   :include-source:

   fig, axs = plt.subplots(1, 2, figsize=(7, 4.5), layout="compressed")
   for ax, mask in zip(axs, [None, north]):
       aquarelle.wash(ax, republic, width=6, mask=mask, seed=2)
       aquarelle.fill(ax, republic, color="#D9B25A", merge=True, seed=2)
       aquarelle.fill(ax, north, color="#B9794F", seed=2)
       counties.boundary.plot(ax=ax, color="#5E4A36", linewidth=0.3)
       ax.set_axis_off()
   axs[0].set_title("no mask")
   axs[1].set_title("mask=north")

``mask_tolerance`` (0.5 mm by default) expands the mask to close narrow gaps between it and the shapes.

Tint inside the borders
-----------------------

``direction="in"`` washes the inside of the shapes, along their edges, as old atlases tinted their countries. ``direction="both"`` washes both sides. Shapes of the same colour share a wash, so a tint runs along the border of each province, not of each county:

.. plot::
   :context: close-figs
   :include-source:
   :scale: 50
   :align: center

   provinces = {"Connacht": "#B9794F", "Leinster": "#4E9DB5", "Munster": "#D9B25A", "Ulster": "#7259A8"}

   fig, ax = plt.subplots(figsize=(3.5, 4.5), layout="compressed")
   aquarelle.wash(ax, counties, color=counties["province"].map(provinces), direction="in", width=3, seed=3)
   counties.boundary.plot(ax=ax, color="#5E4A36", linewidth=0.3)
   ax.set_axis_off()

An inward wash doesn't run along an edge that a shape shares with the mask.

Change the wash
---------------

``width`` sets how far the wash reaches, ``roughness`` how much that reach varies along the edge, from 0 (an even band) to 1, and ``granulation`` the grain of the pigment. ``fade`` above 1 keeps the pigment near the edge. These washes have no paint over the island, so ``tuck=0`` stops them at the coast:

.. plot::
   :context: close-figs
   :include-source:

   settings = [
       {"width": 2},
       {"width": 4},
       {"width": 4, "roughness": 0, "granulation": 0},
       {"width": 4, "roughness": 1, "granulation": 1},
   ]
   coast = gpd.GeoSeries([island]).boundary

   fig, axs = plt.subplots(1, 4, figsize=(7, 2.3), sharex=True, sharey=True)
   fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9, wspace=0)
   for ax, setting in zip(axs, settings):
       aquarelle.wash(ax, island, tuck=0, seed=4, **setting)
       coast.plot(ax=ax, color="#5E4A36", linewidth=0.3)
       ax.set_title(", ".join(f"{k}={v}" for k, v in setting.items()), fontsize=6)
       ax.set_axis_off()
