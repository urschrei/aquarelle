Tune the paint
==============

Four settings of :class:`aquarelle.Paint` set the look of a fill, on charts and maps alike:

* ``pooling``: how much the opacity varies across the fill, as paint pools; 0 is flat
* ``rim``: the extra paint that gathers at the edge, as a drying wash leaves it
* ``wobble``: how far the paint's edge strays from the shape's
* ``granulation``: the grain of the pigment settling into the paper

``pooling_size``, ``rim_width``, ``wobble_size`` and ``grain_size`` set the size of each, in mm on the page.

Make the paint flatter or stronger
----------------------------------

On a chart, where the shapes carry the data, flatter paint reads more easily. Turn the settings down to 0 for flat colour, or up for a stronger effect:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import mpg

   plt.style.use(aquarelle.paper_style(base_size=9))
   cars = pd.read_csv(mpg())
   counts = cars["drv"].value_counts().sort_index()

   looks = {
       "Flat": {"pooling": 0, "rim": 0, "wobble": 0, "granulation": 0},
       "Default": {},
       "Strong": {"pooling": 0.6, "rim": 0.5, "wobble": 0.8},
   }
   fig, axs = plt.subplots(1, 3, figsize=(7, 3), sharey=True, layout="constrained")
   for ax, (title, look) in zip(axs, looks.items()):
       aquarelle.bar(ax, ["4", "f", "r"], counts.to_numpy(), color="#B9794F", seed=1, **look)
       ax.set(title=title, xlabel="Drive")
   axs[0].set(ylabel="Cars")

The same settings work on a map:

.. plot::
   :include-source:

   import geopandas as gpd
   import matplotlib.pyplot as plt

   import aquarelle
   from aquarelle.datasets import ireland

   plt.style.use(aquarelle.paper_style(base_size=9))
   counties = gpd.read_file(ireland()).to_crs("EPSG:2157")
   colours = counties["province"].map(
       {"Connacht": "#B9794F", "Leinster": "#4E9DB5", "Munster": "#D9B25A", "Ulster": "#7259A8"}
   )

   looks = {
       "Flat": {"pooling": 0, "rim": 0, "wobble": 0, "granulation": 0},
       "Default": {},
       "Strong": {"pooling": 0.6, "rim": 0.5, "wobble": 0.8},
   }
   fig, axs = plt.subplots(1, 3, figsize=(7, 3.6), layout="compressed")
   for ax, (title, look) in zip(axs, looks.items()):
       aquarelle.fill(ax, counties, color=colours, merge=True, seed=1, **look)
       ax.set(title=title, aspect="equal")
       ax.set_axis_off()

Paint shapes of a colour together
---------------------------------

By default, each shape is painted on its own, and the paint gathers at every edge. ``merge=True`` paints the shapes of each colour and opacity as one area, so that, above, each province is one wash of colour across its counties. Use it, too, for thousands of points: one painted area is faster than thousands.

Share the edges of neighbouring shapes
--------------------------------------

The edge of each shape strays from its outline, by up to ``wobble``. Where two shapes share a border, as the counties above do, their edges stray together: where one pulls back from the border, the other follows it, so that no paper shows between them and they do not overlap. Where three or more shapes meet, a little paper can still show, within about ``wobble`` of the point. A shape with no other shape near it strays on its own.

``shared_edges=False`` lets every shape's edge stray on its own, as ggwatercolor does, so that a thin line of paper can show along each border:

.. code-block:: python

   aquarelle.fill(ax, counties, color=colours, shared_edges=False, seed=1)

Shared edges take about a fifth more time to paint. Contour bands from :func:`~aquarelle.contourf` always share their edges.

Draw paint at a lower resolution
--------------------------------

Paint is computed at ``dpi`` cells to the inch, 300 by default. Where a figure is drawn with fewer pixels, as on screen or with ``savefig(dpi=100)``, each pixel is the mean of the cells it covers, so the grain looks as it does in a file saved at 300 dpi. ``antialiased=False`` gives the cells to Matplotlib as they are: each pixel takes the cell at its centre, and the grain and edges look rougher, as in aquarelle 0.3. Below, the top left corner of a fill saved at 100 dpi, enlarged:

.. plot::
   :include-source:

   import io

   import matplotlib.pyplot as plt
   import shapely

   import aquarelle


   def saved_at_100_dpi(antialiased):
       fig, ax = plt.subplots(figsize=(2, 2))
       aquarelle.fill(
           ax, shapely.box(0, 0, 1, 1), color="#3B5B2E", antialiased=antialiased, seed=1
       )
       ax.set(xlim=(-0.1, 1.1), ylim=(-0.1, 1.1))
       ax.set_axis_off()
       png = io.BytesIO()
       fig.savefig(png, dpi=100)
       plt.close(fig)
       png.seek(0)
       return plt.imread(png)


   fig, axs = plt.subplots(1, 2, figsize=(7, 3.6), layout="compressed")
   for ax, antialiased in zip(axs, [True, False]):
       # 40 by 40 pixels, drawn as blocks.
       ax.imshow(saved_at_100_dpi(antialiased)[32:72, 32:72], interpolation="nearest")
       ax.set(title=f"antialiased={antialiased}")
       ax.set_axis_off()

:class:`aquarelle.Paper` takes ``antialiased`` as well, and ``set_antialiased()`` changes it on a layer you have made. See :doc:`../explanation/page` for how the cells are averaged.
