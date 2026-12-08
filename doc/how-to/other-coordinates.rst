Paint in other coordinates
==========================

Every layer takes Matplotlib's ``transform``, which says what coordinates its shapes are in, as it does for Matplotlib's own artists. By default they are the axes' data coordinates. Lengths on the page, such as ``width`` and ``wobble``, stay in millimetres whatever the transform.

Paint on a Cartopy map
----------------------

On a `Cartopy <https://scitools.org.uk/cartopy/>`_ map, give the coordinate reference system the shapes are in as ``transform``, as for Cartopy's own layers. The counties of Ireland that come with aquarelle are in longitude and latitude, so ``ccrs.PlateCarree()`` places them on a map in any projection:

.. plot::
   :include-source:
   :scale: 50
   :align: center

   import cartopy.crs as ccrs
   import geopandas as gpd
   import matplotlib.pyplot as plt

   import aquarelle
   from aquarelle.datasets import ireland, ireland_elevation

   plt.style.use(aquarelle.paper_style())
   counties = gpd.read_file(ireland())
   lonlat = ccrs.PlateCarree()

   fig, ax = plt.subplots(figsize=(3.5, 4.5), layout="compressed", subplot_kw={"projection": ccrs.LambertConformal(-8, 53.5)})
   aquarelle.wash(ax, counties.union_all(), width=5, transform=lonlat, seed=1)
   aquarelle.fill(ax, counties, color="#D9B25A", opacity=0.4, transform=lonlat, seed=1)
   aquarelle.hachure(ax, ireland_elevation(), opacity=0.6, light=315, exaggeration="auto", smoothing=1, min_slope=10, seed=1)
   ax.add_geometries(counties.geometry, lonlat, facecolor="none", edgecolor="#5E4A36", linewidth=0.3)
   ax.gridlines(color="#5E4A36", alpha=0.3)

Cartopy reprojects paint as it reprojects its own paths: shapes are cut at the edge of the map, and long edges bend with the projection. Lines given with ``transform=ccrs.Geodetic()`` follow great circles. The axes' limits fit the paint, as they fit Matplotlib's patches.

Hachures need no ``transform`` here: on a Cartopy map, ``crs`` is the map's projection by default, and the heights are reprojected from the elevation's own coordinate reference system. Given a coordinate reference system as ``transform``, hachures take that as ``crs`` instead. Either way this needs pyproj, which Cartopy installs.

You can also reproject the shapes yourself, with GeoPandas, and leave the transform alone:

.. code-block:: python

   aquarelle.fill(ax, counties.to_crs(ax.projection), seed=1)

Paint in axes coordinates
-------------------------

With ``transform=ax.transAxes``, shapes are in fractions of the axes, from (0, 0) at the bottom left to (1, 1) at the top right. Such paint doesn't change the axes' limits, as Matplotlib's patches in axes coordinates don't.

``ax.get_xaxis_transform()`` takes x in data coordinates and y in fractions of the axes, as ``ax.axvspan()`` does. Paint a span the height of the axes with it; only x changes the limits. Here is the recession of 2008 behind unemployment in the United States:

.. plot::
   :include-source:

   import matplotlib.dates as mdates
   import matplotlib.pyplot as plt
   import pandas as pd
   import shapely

   import aquarelle
   from aquarelle.datasets import economics

   plt.style.use(aquarelle.paper_style())
   data = pd.read_csv(economics(), parse_dates=["date"])
   start, end = mdates.date2num(pd.to_datetime(["2007-12-01", "2009-06-01"]))

   fig, ax = plt.subplots(figsize=(7, 4.5))
   aquarelle.line(ax, data["date"], data["unemploy"] / 1000, seed=1)
   aquarelle.fill(ax, shapely.box(start, 0, end, 1), color="#9A9A9A", transform=ax.get_xaxis_transform(), seed=1)
   ax.set(ylabel="Unemployed (millions)")

Paint is only computed within the axes, whatever the transform: shapes beyond them are cut off at their edges.

Draw a layer in your own coordinates
------------------------------------

A transform can be any of Matplotlib's. Add one to ``ax.transData`` to move, scale or rotate the shapes before they reach the axes' data coordinates. Here the shapes are in kilometres and the axes in metres:

.. code-block:: python

   from matplotlib.transforms import Affine2D

   to_metres = Affine2D().scale(1000) + ax.transData
   aquarelle.fill(ax, shapes_in_km, transform=to_metres, seed=1)

Paint is computed again when the result of the transform changes, as it is when the axes' limits change.
