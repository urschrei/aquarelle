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

Pass numeric values or a GeoDataFrame column name as ``c``, with ``cmap`` and ``norm`` as in Matplotlib's ``scatter()``, and pass the layer to ``fig.colorbar()``. Here counties are coloured by population density from the 2022 Irish census, which did not cover Northern Ireland:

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

Neighbouring counties in one layer stray together along shared borders, leaving no paper between them: see :doc:`paint-settings`.

Shapes with missing values stay unpainted unless the colormap sets a ``bad`` colour with ``with_extremes(bad=...)``. ``set_cmap()``, ``set_norm()`` and ``set_clim()`` update the colours and any attached colorbar.

The colorbar draws the colormap at full opacity, so it looks darker than the paint. When ``opacity`` is one number, set the bar's alpha to match after the last change of colormap, norm or limits, which resets it:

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

``blend`` mixes the paint within one layer; separate layers are laid over one another by their opacity.

Paint in grey
-------------

``monochrome=True`` converts each colour to a grey of the same lightness. Because greys imply an order from light to dark, use ``monochrome`` with ordered colours such as a sequential colormap:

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
