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

   plt.style.use(aquarelle.paper_style())
   # An island 8 km across, on a 50 m grid.
   x = np.linspace(0, 8000, 160)
   y = np.linspace(6000, 0, 120)
   xx, yy = np.meshgrid(x, y)
   z = 320 * np.exp(-((xx - 3000) ** 2 + (yy - 3300) ** 2) / 2e6)
   z += 180 * np.exp(-((xx - 5800) ** 2 + (yy - 2500) ** 2) / 1.5e6)
   z[z < 15] = np.nan
   island = aquarelle.Elevation(z, bounds=(0, 0, 8000, 6000))

   fig, ax = plt.subplots(figsize=(7, 4.5))
   aquarelle.hachure(ax, island, seed=1)
   ax.set_aspect("equal")
   ax.set_axis_off()

With no coordinate reference system, the grid's coordinates are taken to be metres in the axes' coordinates.

Light the land from one side
----------------------------

``light`` is the compass bearing the light comes from. Lines are thinner on slopes that face the light and heavier on slopes that face away. Mapmakers usually light from the north-west. Here is Inis Mór, the largest of the Aran Islands, whose cliffs face the Atlantic, from the heights that come with aquarelle:

.. plot::
   :include-source:

   import geopandas as gpd
   import matplotlib.pyplot as plt

   import aquarelle
   from aquarelle.datasets import aran_elevation, aran_islands

   plt.style.use(aquarelle.paper_style())
   land = gpd.read_file(aran_islands()).to_crs("EPSG:2157")
   heights = aran_elevation()

   fig, axs = plt.subplots(2, 1, figsize=(7, 7), layout="compressed")
   for ax, light in zip(axs, [None, 315]):
       aquarelle.hachure(ax, heights, crs="EPSG:2157", light=light, seed=1)
       land.boundary.plot(ax=ax, color="#5E4A36", linewidth=0.3)
       # Inis Mór, the largest island.
       ax.set(xlim=(476_500, 491_500), ylim=(704_500, 713_500), title=f"light={light}")
       ax.set_axis_off()

Keep lines off some of the land
-------------------------------

``mask`` takes polygons that get no lines; ``clip`` takes the only polygons that get them. Both are in the axes' data coordinates, or in those of the layer's ``transform``. Use ``clip`` when the sea in your heights has values, not NaN: smoothing spreads the heights of the coast into the sea, and a clip keeps the lines on the land.

Draw on a map in another coordinate system
------------------------------------------

Give the elevation's coordinate reference system as ``crs`` of the :class:`~aquarelle.Elevation`, and the axes' as ``crs`` of :func:`~aquarelle.hachure`. The heights are resampled onto the axes' grid as GDAL's bilinear warper does. This needs pyproj: ``uv add "aquarelle[geo]"`` or ``pip install "aquarelle[geo]"``.

.. code-block:: python

   elevation = aquarelle.Elevation(heights, bounds, crs="EPSG:2157")
   aquarelle.hachure(ax, elevation, crs="EPSG:4326")

On a Cartopy map, ``crs`` is the map's projection by default. See :doc:`other-coordinates`.

Read heights with xarray
------------------------

:func:`~aquarelle.hachure` takes a ``DataArray`` of heights, as xarray opens them from a NetCDF file, and works out the rest: which dimensions are x and y, the outer bounds of the cells from their centres, which row is the top, and unknown heights. aquarelle doesn't depend on xarray; open the file with xarray and whatever engine you have:

.. code-block:: python

   import xarray as xr

   ds = xr.open_dataset("heights.nc", decode_coords="all")
   aquarelle.hachure(ax, ds["elevation"], seed=1)

The cells must be evenly spaced; uneven grids are refused, not resampled. Missing values, masked values and the ``_FillValue`` become NaN. Dimensions named ``x`` and ``y``, ``lon`` and ``lat``, ``longitude`` and ``latitude``, or ``easting`` and ``northing`` are found by their names. To name others, or to give the coordinate reference system, make an :class:`~aquarelle.Elevation` with :meth:`Elevation.from_xarray <aquarelle.Elevation.from_xarray>`, which takes ``x=``, ``y=`` and ``crs=``; use one, too, for :func:`~aquarelle.contourf`, which takes a ``DataArray`` as Matplotlib's does, as an array of values:

.. code-block:: python

   elevation = aquarelle.Elevation.from_xarray(ds["elevation"], x="col", y="row", crs="EPSG:2157")

The coordinate reference system comes from the file's CF grid mapping, such as the ``spatial_ref`` that GDAL writes. xarray keeps it with the heights only with ``decode_coords="all"``. Longitude and latitude with no grid mapping are taken to be WGS 84. A ``crs=`` you give to :meth:`~aquarelle.Elevation.from_xarray` wins.

Map a large area
----------------

``min_slope`` and ``steep_slope`` are slopes of the ground, measured at the resolution of the page. On a map of a large area one millimetre covers kilometres, slopes across that distance are gentle, and few lines are drawn. ``exaggeration`` multiplies the heights before the slopes are measured; ``exaggeration="auto"`` brings the steepest ground in view to ``steep_slope``. A large area also wants more ``smoothing``, about 1 mm, to keep the lines long, and a higher ``min_slope``, to keep the lowlands bare.

Here is the island of Ireland, from the heights that come with aquarelle, with its lakes masked:

.. plot::
   :include-source:

   import geopandas as gpd
   import matplotlib.pyplot as plt

   import aquarelle
   from aquarelle.datasets import ireland, ireland_elevation, ireland_water

   plt.style.use(aquarelle.paper_style())
   island = gpd.read_file(ireland()).to_crs("EPSG:2157").union_all()
   water = gpd.read_file(ireland_water()).to_crs("EPSG:2157")
   lakes = water[water["kind"] == "lake"]
   coast = gpd.GeoSeries([island]).boundary

   settings = [{}, {"exaggeration": "auto", "smoothing": 1, "min_slope": 10}]
   fig, axs = plt.subplots(1, 2, figsize=(7, 4.5), layout="compressed")
   for ax, setting in zip(axs, settings):
       aquarelle.wash(ax, island, width=3, tuck=0, seed=2)
       aquarelle.hachure(ax, ireland_elevation(), crs="EPSG:2157", light=315, mask=lakes, seed=2, **setting)
       aquarelle.fill(ax, lakes, color="#4E9DB5", opacity=0.7, seed=2)
       coast.plot(ax=ax, color="#5E4A36", linewidth=0.3)
       ax.set_title("default" if not setting else 'exaggeration="auto"')
       ax.set_axis_off()

The heights are averaged over about 900 m, which suits a map of the whole island; a smaller area wants finer heights, such as those of :func:`~aquarelle.datasets.aran_elevation`.

.. note::

   Heights produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. Coastlines of the Aran Islands © Tailte Éireann, CC BY 4.0; of Ireland, lakes and rivers from Natural Earth.
