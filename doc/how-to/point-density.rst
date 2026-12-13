Paint a heat map of points
==========================

On a web map, a heat map shows where points cluster: it is hot where there are many and clear where there are none, as MapLibre's and Leaflet's heatmap layers draw it. :func:`aquarelle.point_density` paints that kind of heat map. In Matplotlib and seaborn, "heat map" usually means a grid of cells, each in the colour of its value: for that, see :doc:`heat-maps`.

You'll need aquarelle with its ``geo`` extra for the maps on this page: ``uv add "aquarelle[geo]"`` or ``pip install "aquarelle[geo]"``.

Paint points on a map
---------------------

Each point adds a smooth bump of density around it, and the colormap colours the sum. Here the points are the small census areas of the island of Ireland, from the population data that comes with aquarelle, and each is weighted by the people who live there:

.. plot::
   :context: reset
   :include-source:

   import geopandas as gpd
   import matplotlib.pyplot as plt
   import pandas as pd
   from matplotlib.colors import LinearSegmentedColormap

   import aquarelle
   from aquarelle.datasets import ireland, ireland_population

   plt.style.use(aquarelle.paper_style())
   land = gpd.read_file(ireland()).to_crs("EPSG:2157").dissolve()

   people = pd.read_csv(ireland_population(), dtype={"code": str})
   places = gpd.points_from_xy(people["lon"], people["lat"], crs="EPSG:4326")
   places = gpd.GeoSeries(places).to_crs("EPSG:2157")
   people["x"], people["y"] = places.x, places.y

   # MapLibre's example ramp: clear at no density, red at the most.
   heat = LinearSegmentedColormap.from_list(
       "heat",
       [
           (0.0, (0.13, 0.4, 0.67, 0.0)),
           (0.2, "#67A9CF"),
           (0.4, "#D1E5F0"),
           (0.6, "#FDDBC7"),
           (0.8, "#EF8A62"),
           (1.0, "#B2182B"),
       ],
   )

   fig, ax = plt.subplots(figsize=(5, 6), layout="constrained")
   aquarelle.fill(ax, land, color="#D9CDB4", opacity=0.6, seed=7)
   heatmap = aquarelle.point_density(
       ax, "x", "y", data=people, weights="population", cmap=heat, seed=7
   )
   fig.colorbar(heatmap, ax=ax, shrink=0.5, label="Density of people")
   ax.set_aspect("equal")
   ax.set_axis_off()

Paint the land first, so that the heat map sits on top of it. Pass the points as ``x`` and ``y`` in the axes' coordinates, here metres of Irish Transverse Mercator, or as names of columns of ``data``, as here.

The first colour of this ramp is clear, so the paint fades out where the density falls, as MapLibre's does. A colormap with no clear colours, such as ``"viridis"``, fades in over the lowest tenth of its colours: set ``fade`` to change that share.

Set the radius
--------------

``radius`` is how far each point reaches, in millimetres on the page. A larger radius joins nearby points into one area of heat; a smaller one shows each cluster apart. The axes' limits leave room for the radius: share them, as here, to compare maps at the same scale. Because the radius is on the page and not on the ground, the same points are denser on a smaller map, as a web map's heat is when you zoom out: see :doc:`../explanation/page`.

.. plot::
   :context: close-figs
   :include-source:

   fig, axs = plt.subplots(
       1, 2, figsize=(7, 4.5), layout="constrained", sharex=True, sharey=True
   )
   for ax, radius in zip(axs, (3, 10), strict=True):
       aquarelle.fill(ax, land, color="#D9CDB4", opacity=0.6, seed=7)
       aquarelle.point_density(
           ax, "x", "y", data=people, weights="population", radius=radius, cmap=heat, seed=7
       )
       ax.set(aspect="equal", title=f"radius={radius}")
       ax.set_axis_off()

Weight the points
-----------------

``weights`` gives each point a weight, 0 or more: a point of weight 10 adds as much as 10 points of weight 1. Points with no weight, or a missing coordinate, are left out. Leave ``weights`` out to count each point once: here, that would paint the density of census areas, not of people.

End the paint in an edge
------------------------

``edge`` ends the paint where the density falls below that share of the top of the colormap, in a wobbled edge with a rim of pigment inside it, as a filled shape has. It replaces the fade:

.. plot::
   :context: close-figs
   :include-source:

   fig, ax = plt.subplots(figsize=(5, 6), layout="constrained")
   aquarelle.fill(ax, land, color="#D9CDB4", opacity=0.6, seed=7)
   heatmap = aquarelle.point_density(
       ax, "x", "y", data=people, weights="population", cmap=heat, edge=0.1, seed=7
   )
   fig.colorbar(heatmap, ax=ax, shrink=0.5, label="Density of people")
   ax.set_aspect("equal")
   ax.set_axis_off()

``rim`` sets how much darker the paint is along the edge, and ``rim_width`` how far into the paint the rim reaches, in millimetres. Set ``rim=0`` for no rim.

Compare maps
------------

By default, the top of the colormap is the density of the densest painted places: ``vmax="auto"`` takes the 99th percentile of the painted cells, and the colorbar runs from 0 to 1 of it. Two maps painted this way each use the whole colormap, and their colours don't compare. To compare maps, give them the same ``vmax``, a density: a point of weight 1 adds about 0.4 where it lies. The colorbar then shows densities from 0 to ``vmax``.
