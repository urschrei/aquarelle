Colour and blend shapes
=======================

``color`` and ``alpha`` take one value, or one per shape. The examples use the counties of Ireland that come with aquarelle, projected to Irish Transverse Mercator:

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
   republic = counties[counties["jurisdiction"] == "Ireland"]
   north = counties[counties["jurisdiction"] == "Northern Ireland"]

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

Each county is painted on its own, so the paint gathers along every border. ``by="fill"`` paints the counties of each colour as one area: see :doc:`paint-settings`.

Colour shapes by value
----------------------

Map a column of numbers to colours with a colormap and a norm, as Matplotlib does, and draw the colorbar from the same two. Here the Republic's counties are coloured by the number of people to a square kilometre, at the census of 2022, and Northern Ireland, which that census didn't count, is left grey:

.. plot::
   :context: close-figs
   :include-source:
   :scale: 50
   :align: center

   from matplotlib.colors import LogNorm

   density = republic["population"] / (republic.area / 1e6)
   norm = LogNorm(density.min(), density.max())
   cmap = plt.get_cmap("YlOrBr")

   fig, ax = plt.subplots(figsize=(4.3, 4.5), layout="compressed")
   aquarelle.fill(ax, republic, color=cmap(norm(density)), alpha=0.8, seed=2)
   aquarelle.fill(ax, north, color="#B8B2A7", alpha=0.4, seed=2)
   counties.boundary.plot(ax=ax, color="#5E4A36", linewidth=0.3)
   fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, shrink=0.6, label="People per km²")
   ax.set_axis_off()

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
       aquarelle.fill(ax, counties, color="#D9B25A", alpha=0.3, by="fill", seed=3)
       aquarelle.fill(ax, reach, color="#4E9DB5", alpha=0.5, blend=blend, seed=3)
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
   aquarelle.fill(ax, republic, color=cmap(norm(density)), alpha=0.8, monochrome=True, seed=2)
   counties.boundary.plot(ax=ax, color="#5E4A36", linewidth=0.3)
   ax.set_axis_off()

.. note::

   Shapes from Natural Earth. Populations from the Central Statistics Office, Census of Population 2022, table FY003A, CC BY 4.0.
