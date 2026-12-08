Colour and blend shapes
=======================

``color`` and ``opacity`` take one value, or one per shape. The examples use the counties of Ireland that come with aquarelle, projected to Irish Transverse Mercator:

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

Colour shapes by category
-------------------------

Map a column to colours with a dictionary:

.. plot::
   :context: close-figs
   :include-source:
   :scale: 50
   :align: center

   provinces = {"Connacht": "#B9794F", "Leinster": "#4E9DB5", "Munster": "#D9B25A", "Ulster": "#7259A8"}

   fig, ax = plt.subplots(figsize=(3.5, 4.5), layout="compressed")
   aquarelle.fill(ax, counties, color=counties["province"].map(provinces), seed=1)
   counties.boundary.plot(ax=ax, color="#5E4A36", linewidth=0.3)
   ax.set_axis_off()

Each county is painted on its own, so the paint gathers along every border. ``merge=True`` paints the counties of each colour as one area: see :doc:`paint-settings`.

Colour shapes by value
----------------------

Give the numbers as ``c``, with a colormap and a norm, as Matplotlib's ``scatter()`` takes them. ``c`` may also name a column of the GeoDataFrame. ``fig.colorbar()`` takes the layer. Here the counties are coloured by the number of people to a square kilometre, at the census of 2022. Northern Ireland, which that census didn't count, has no value, and takes the colormap's colour for missing values:

.. plot::
   :context: close-figs
   :include-source:
   :scale: 50
   :align: center

   density = counties["population"] / (counties.area / 1e6)
   cmap = plt.get_cmap("YlOrBr").with_extremes(bad="#B8B2A7")
   opacity = counties["jurisdiction"].map({"Ireland": 0.8, "Northern Ireland": 0.4})

   fig, ax = plt.subplots(figsize=(4.3, 4.5), layout="compressed")
   painted = aquarelle.fill(
       ax,
       counties,
       c=density,
       cmap=cmap,
       norm="log",
       vmin=10,
       vmax=300,
       opacity=opacity,
       seed=2,
   )
   counties.boundary.plot(ax=ax, color="#5E4A36", linewidth=0.3)
   fig.colorbar(
       painted,
       ax=ax,
       shrink=0.6,
       label="People per km²",
       extend="max",
       ticks=[10, 30, 100, 300],
       format="{x:.0f}",
   )
   ax.set_axis_off()

``vmin`` and ``vmax`` fit the colormap to most counties. Dublin, at 1,600 people to a square kilometre, is beyond ``vmax`` and takes the darkest colour, which ``extend="max"`` shows on the colorbar.

The counties are one layer, so the edges of neighbouring counties stray together, and no paper shows between them: see :doc:`paint-settings`.

A shape with a missing value is not painted, unless the colormap has a colour for missing values, as ``with_extremes(bad=...)`` gives it here. ``set_cmap()``, ``set_norm()`` and ``set_clim()`` change the colours afterwards, and the colorbar follows them.

The colorbar shows the colormap at full strength, while the paint is laid at its typical opacity, and so looks lighter. To show the bar at the paint's opacity, when that is one number, set the alpha of its colours after the last change of colormap, norm or limits, which draws the bar at full strength again:

.. code-block:: python

   bar = fig.colorbar(painted, ax=ax)
   bar.solids.set_alpha(painted.get_opacity())

The colorbar of :func:`~aquarelle.contourf` shows each band at its typical opacity already: see :doc:`painted-contours`.

Blend overlapping paint
-----------------------

By default, later shapes are painted over earlier ones. ``blend="multiply"`` multiplies overlapping paint, like layers of transparent pigment, so that overlaps show. Here are the areas within 70 km of five cities:

.. plot::
   :context: close-figs
   :include-source:

   cities = gpd.GeoSeries.from_xy(
       [-6.26, -8.47, -9.05, -8.63, -5.93],
       [53.35, 51.90, 53.27, 52.66, 54.60],
       crs="EPSG:4326",
   ).to_crs("EPSG:2157")
   reach = cities.buffer(70_000)

   fig, axs = plt.subplots(1, 2, figsize=(7, 4.5), layout="compressed")
   for ax, blend in zip(axs, ["over", "multiply"]):
       aquarelle.fill(ax, counties, color="#D9B25A", opacity=0.3, merge=True, seed=3)
       aquarelle.fill(ax, reach, color="#4E9DB5", opacity=0.5, blend=blend, seed=3)
       counties.boundary.plot(ax=ax, color="#5E4A36", linewidth=0.3)
       ax.set_title(f'blend="{blend}"')
       ax.set_axis_off()

``blend`` mixes the paint within one layer; separate layers are composited by Matplotlib, as their opacity says.

Paint in grey
-------------

``monochrome=True`` swaps each colour for the grey of the same lightness, for print. Greys run from light to dark, and a reader sees that order, so keep them for colours that already have an order, as a sequential colormap does:

.. plot::
   :context: close-figs
   :include-source:
   :scale: 50
   :align: center

   fig, ax = plt.subplots(figsize=(3.5, 4.5), layout="compressed")
   aquarelle.fill(
       ax,
       counties,
       c=density,
       cmap="YlOrBr",
       norm="log",
       vmin=10,
       vmax=300,
       opacity=0.8,
       monochrome=True,
       seed=2,
   )
   counties.boundary.plot(ax=ax, color="#5E4A36", linewidth=0.3)
   ax.set_axis_off()

.. note::

   Shapes from Natural Earth. Populations from the Central Statistics Office, Census of Population 2022, table FY003A, CC BY 4.0.
