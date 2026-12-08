Paint filled contours
=====================

:func:`aquarelle.contourf` paints the bands between contour levels, as Matplotlib's ``ax.contourf()`` fills them. It takes Matplotlib's arguments and means the same by them: ``levels``, ``colors``, ``cmap``, ``norm``, ``vmin``, ``vmax`` and ``extend``, among others. Each band is painted in its own colour. Masked values and NaN are left unpainted.

Paint a density in two dimensions
---------------------------------

Estimate the density on a grid, with SciPy, then paint it. Here are the cars of the ``mpg`` dataset that comes with aquarelle, by engine size and fuel economy:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np
   import pandas as pd
   from scipy.stats import gaussian_kde

   import aquarelle
   from aquarelle.datasets import mpg

   plt.style.use(aquarelle.paper_style())
   cars = pd.read_csv(mpg())
   kde = gaussian_kde([cars["displ"], cars["hwy"]])
   x, y = np.meshgrid(np.linspace(1, 7.5, 150), np.linspace(8, 48, 150))
   z = kde([x.ravel(), y.ravel()]).reshape(x.shape)

   fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
   levels = np.arange(0.005, 0.04, 0.005)
   bands = aquarelle.contourf(
       ax, x, y, z, levels, cmap="YlOrBr", vmin=0, extend="max", opacity=0.7, seed=1
   )
   aquarelle.scatter(ax, cars["displ"], cars["hwy"], color="#253171", size=1, seed=1)
   fig.colorbar(bands, ax=ax, label="Density")
   ax.set(xlabel="Engine displacement (litres)", ylabel="Highway miles per US gallon")

Values below the lowest level are left unpainted. ``extend="max"`` paints those above the highest level as a band of their own, as in Matplotlib, and the colorbar ends in a point. ``vmin=0`` takes the lowest band's colour from further into the colormap, so that it is not as pale as the paper.

The bands are one layer, painted together: one ``seed`` covers them all. Neighbouring bands share their edges: where one strays from a contour, the other follows it, so no paper shows between them and they do not overlap. A lower ``wobble`` keeps the edges closer to the contours.

Add a colorbar
--------------

:func:`~aquarelle.contourf` returns a :class:`~aquarelle.ContourPaint`. Give it to ``fig.colorbar()``, as you would Matplotlib's filled contours: the colorbar shows each band's colour, at its typical opacity, between the levels.

Its ``levels`` are the levels Matplotlib chose or you gave. Its ``cmap`` and ``norm`` are the bands' colours as a :class:`~matplotlib.colors.ListedColormap` and the levels as a :class:`~matplotlib.colors.BoundaryNorm`. Pass them to other artists to colour them as the bands are:

.. code-block:: python

   ax.scatter(x, y, c=values, cmap=bands.cmap, norm=bands.norm)

Label the bands in a legend
---------------------------

``legend_elements()`` returns a painted key and a label for each band, as it does for Matplotlib's contours:

.. code-block:: python

   ax.legend(*bands.legend_elements(variable_name="h"), title="Height (m)")

A ``label`` gives the layer one entry, as for the other charts.

Tint relief under hachures
--------------------------

Hypsometric tints colour the land by its height. Give :func:`~aquarelle.contourf` an :class:`~aquarelle.Elevation` in place of ``X``, ``Y`` and ``Z``. Its heights are contoured at the centres of its cells, and the axes' limits fit its bounds, as they fit hachures. ``crs`` means what it means for :func:`~aquarelle.hachure`: the coordinate reference system the axes are drawn in. The bands are reprojected to it from the elevation's, which needs pyproj: ``uv add "aquarelle[geo]"`` or ``pip install "aquarelle[geo]"``. Here is Inis Mór, the largest of the Aran Islands:

.. plot::
   :include-source:

   import geopandas as gpd
   import matplotlib.pyplot as plt

   import aquarelle
   from aquarelle.datasets import aran_elevation, aran_islands

   plt.style.use(aquarelle.paper_style())
   land = gpd.read_file(aran_islands()).to_crs("EPSG:2157")
   heights = aran_elevation()
   tints = ["#9DBF86", "#C9D696", "#EEDF9E", "#E4B87C", "#C98E62", "#9E6A4E"]
   levels = [0, 20, 40, 60, 80, 100, 120]

   fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
   bands = aquarelle.contourf(
       ax, heights, levels, colors=tints, opacity=0.85, crs="EPSG:2157", seed=1
   )
   aquarelle.hachure(
       ax, heights, opacity=0.6, linewidth=(0.06, 0.3), crs="EPSG:2157", light=315, seed=1
   )
   land.boundary.plot(ax=ax, color="#5E4A36", linewidth=0.3)
   ax.set(xlim=(476_300, 491_300), ylim=(705_100, 713_100))
   ax.set_axis_off()
   fig.colorbar(bands, ax=ax, shrink=0.8, label="Height (m)")

The sea is NaN in these heights, so it stays bare. Thinner, lighter hachures than the default let the tints show through. Hachures are drawn over paint: Matplotlib draws them later, by their ``zorder``. On a Cartopy map, ``crs`` is the map's projection by default, as for hachures; see :doc:`other-coordinates`.

If the elevation has no coordinate reference system, or the axes have none, the bands stay in the elevation's coordinates, and pyproj isn't needed.

.. note::

   Heights produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. Coastlines of the Aran Islands © Tailte Éireann, CC BY 4.0. The ``mpg`` dataset is ggplot2's, from the EPA.
