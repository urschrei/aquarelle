Paint a heat map of a grid
==========================

In Matplotlib and seaborn, a heat map is a grid of cells, each in the colour of its value. :func:`aquarelle.pcolormesh` paints that kind of heat map. On a web map, "heat map" usually means the density of points, hot where they cluster: for that, see :doc:`point-density`.

:func:`aquarelle.pcolormesh` takes the same arguments as Matplotlib's ``ax.pcolormesh()``, including ``shading``, ``cmap``, ``norm``, ``vmin`` and ``vmax``. Masked values and NaN are left unpainted.

Paint a table of values
-----------------------

Give the labels of the columns and rows as ``X`` and ``Y``: each label gets a column or a row, centred on its tick. Here is the mean highway fuel economy of the cars of the ``mpg`` dataset that comes with aquarelle, by class and number of cylinders:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import mpg

   plt.style.use(aquarelle.paper_style())
   cars = pd.read_csv(mpg())
   table = cars.pivot_table(index="class", columns="cyl", values="hwy", aggfunc="mean")

   fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
   cells = aquarelle.pcolormesh(
       ax, table.columns.astype(str), table.index, table, cmap="YlGnBu", opacity=0.7, seed=1
   )
   for i, row in enumerate(table.itertuples(index=False)):
       for j, value in enumerate(row):
           if pd.notna(value):
               dark = cells.norm(value) > 0.6
               ax.text(j, i, f"{value:.0f}", ha="center", va="center", color="white" if dark else None)
   fig.colorbar(cells, ax=ax, label="Highway miles per US gallon")
   ax.set(xlabel="Cylinders", ylabel="Class")
   ax.invert_yaxis()
   ax.grid(False)

A class with no cars of a number of cylinders has NaN there, and its cell stays bare. The first row of ``C`` is the lowest: ``ax.invert_yaxis()`` puts it at the top, as in a table. Grid lines are drawn over paint, so turn them off.

Each cell is painted on its own. Neighbouring cells share their wobbled edges, so no paper shows between them, at the corners where four meet included. Near a corner, two cells can overlap, within about ``wobble``.

Paint a dense grid
------------------

Each cell pools its own pigment, has a darker rim, and wobbles at its edges, at any size of cell. On a grid of small cells, these make a mosaic. A lower ``pooling``, ``rim`` and ``wobble`` let the values show:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   plt.style.use(aquarelle.paper_style())
   x = np.linspace(-3, 3, 40)
   z = np.sin(x)[None, :] * np.cos(x)[:, None]

   fig, ax = plt.subplots(figsize=(5, 4.5), layout="constrained")
   aquarelle.pcolormesh(
       ax, x, x, z, cmap="RdBu", vmin=-1, vmax=1, pooling=0.05, rim=0.1, wobble=0.2, seed=1
   )
   ax.set_aspect("equal")
   ax.grid(False)

For a field that varies smoothly, :func:`~aquarelle.contourf` paints bands with no cells. It also takes the place of ``shading="gouraud"``, which :func:`~aquarelle.pcolormesh` does not take.

Add a colorbar
--------------

:func:`~aquarelle.pcolormesh` returns a :class:`~aquarelle.MeshPaint`. Pass it to ``fig.colorbar()`` to show the colours at the cells' typical opacity, the median of ``opacity``. The cells' colours are mapped from the colormap given, which ``get_cmap()`` returns; the ``cmap`` attribute is the colormap that the colorbar draws.

Paint on polar axes
-------------------

On polar axes, the sides of the cells bend with the axes. For a grid that goes all round the circle, give an even number of columns. With an odd number, the first and the last column share a border but not the parity of their edges, and paper or an overlap shows along it.

.. note::

   The ``mpg`` dataset is ggplot2's, from the EPA.
