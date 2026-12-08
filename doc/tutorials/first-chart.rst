Paint your first chart
======================

In this tutorial you'll paint cars' fuel economy against the size of their engines, colour the cars by drive train, fit a trend through each group, and put the chart on paper. You'll need aquarelle and pandas installed: ``uv add aquarelle pandas`` or ``pip install aquarelle pandas``.

Load the data
-------------

aquarelle comes with ``mpg``, the fuel economy of 234 cars sold in the US, from the EPA, as the R package ggplot2 has it. Read it with pandas, and set Matplotlib's style to :func:`aquarelle.paper_style`, which gives figures a paper colour, quiet axes and a cycle of watercolour pigments:

.. plot::
   :context: reset
   :include-source:
   :nofigs:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import mpg

   cars = pd.read_csv(mpg())
   plt.style.use(aquarelle.paper_style())

aquarelle reads columns from any data frame that `narwhals <https://narwhals-dev.github.io/narwhals/>`_ reads, such as pandas or polars.

Paint the points
----------------

:func:`aquarelle.scatter` paints each point as a disc. Name the columns, and pass the table as ``data``:

.. plot::
   :context: close-figs
   :include-source:

   fig, ax = plt.subplots(figsize=(7, 4.5))
   aquarelle.scatter(ax, "displ", "hwy", data=cars, seed=1)
   ax.set(xlabel="Engine displacement (litres)", ylabel="Highway miles per gallon")

Each disc is 2.6 mm across on the page, whatever the axes' limits. ``size`` sets it, in mm.

Colour the groups
-----------------

Paint each drive train as a layer of its own. Each layer takes the next pigment from the style's cycle, as Matplotlib's ``ax.scatter()`` takes the next colour, and its ``label`` gives it a key in the legend. A lower ``opacity`` lets the overlapping discs show through each other:

.. plot::
   :context: close-figs
   :include-source:

   drives = {"4": "four-wheel", "f": "front", "r": "rear"}

   fig, ax = plt.subplots(figsize=(7, 4.5))
   for drive, group in cars.groupby("drv"):
       aquarelle.scatter(ax, "displ", "hwy", data=group, opacity=0.4, label=drives[drive], seed=1)
   ax.set(xlabel="Engine displacement (litres)", ylabel="Highway miles per gallon")
   ax.legend(title="Drive")

Add a trend
-----------

:func:`aquarelle.smooth` fits a straight line by least squares and paints it as a brush stroke over its 95% confidence band. Smooths take their colours from Matplotlib's cycle of lines, which keeps step with the cycle of the points, so each trend matches its group:

.. plot::
   :context: close-figs
   :include-source:

   fig, ax = plt.subplots(figsize=(7, 4.5))
   for drive, group in cars.groupby("drv"):
       aquarelle.scatter(ax, "displ", "hwy", data=group, opacity=0.4, label=drives[drive], seed=1)
       aquarelle.smooth(ax, "displ", "hwy", data=group, seed=2)
   ax.set(xlabel="Engine displacement (litres)", ylabel="Highway miles per gallon")
   ax.legend(title="Drive")

Put it on paper
---------------

:func:`aquarelle.add_paper` lays textured paper behind the figure. A light texture keeps the chart easy to read:

.. plot::
   :context: close-figs
   :include-source:

   fig, ax = plt.subplots(figsize=(7, 4.5))
   aquarelle.add_paper(fig, texture=0.05)
   for drive, group in cars.groupby("drv"):
       aquarelle.scatter(ax, "displ", "hwy", data=group, opacity=0.4, label=drives[drive], seed=1)
       aquarelle.smooth(ax, "displ", "hwy", data=group, seed=2)
   ax.set(xlabel="Engine displacement (litres)", ylabel="Highway miles per gallon")
   ax.legend(title="Drive")

Next steps
----------

* :doc:`../how-to/bars-and-areas` paints bars, areas and ribbons
* :doc:`../how-to/distributions` paints the distribution of a sample
* :doc:`../how-to/smooth-trends` fits local regressions and tunes the curve
* :doc:`../how-to/paint-settings` makes the paint flatter or stronger
* :doc:`../how-to/legends` explains what each key shows
