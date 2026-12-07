Paint your first chart
======================

In this tutorial you'll paint a scatter plot with a trend through it, add a legend, and put it on paper. You'll need aquarelle, pandas and scikit-misc installed: ``pip install aquarelle[smooth] pandas``.

Make some data
--------------

aquarelle reads columns from any data frame that `narwhals <https://narwhals-dev.github.io/narwhals/>`_ reads, such as pandas or polars. Make up a table of heights and weights:

.. plot::
   :context: reset
   :include-source:
   :nofigs:

   import matplotlib.pyplot as plt
   import numpy as np
   import pandas as pd

   import aquarelle

   rng = np.random.default_rng(4)
   height = rng.normal(170, 9, 120)
   plants = pd.DataFrame({
       "height": height,
       "weight": 0.9 * height - 85 + rng.normal(0, 6, 120),
   })

Paint the points
----------------

:func:`aquarelle.scatter` paints each point as a disc. Name the columns, and pass the table as ``data``:

.. plot::
   :context: close-figs
   :include-source:

   fig, ax = plt.subplots(figsize=(6, 4))
   aquarelle.scatter(ax, "height", "weight", data=plants, seed=1)

Each disc is 2.6 mm across on the page, as ggplot2's default point is, whatever the axes' limits. ``size`` sets it, in mm.

Add a trend
-----------

:func:`aquarelle.smooth` fits a curve through the points by local regression, as R's ``loess()`` does, and paints it as a stroke over its 95% confidence band:

.. plot::
   :context: close-figs
   :include-source:

   fig, ax = plt.subplots(figsize=(6, 4))
   aquarelle.scatter(ax, "height", "weight", data=plants, seed=1)
   aquarelle.smooth(ax, "height", "weight", data=plants, method="loess", seed=1)

Name the layers
---------------

Give each layer a ``label``, and ``ax.legend()`` draws a key for it, painted as the layer is:

.. plot::
   :context: close-figs
   :include-source:

   fig, ax = plt.subplots(figsize=(6, 4))
   aquarelle.scatter(ax, "height", "weight", data=plants, label="plants", seed=1)
   aquarelle.smooth(ax, "height", "weight", data=plants, method="loess", label="loess", seed=1)
   ax.set(xlabel="Height (cm)", ylabel="Weight (g)")
   ax.legend()

Put it on paper
---------------

:func:`aquarelle.paper_style` gives the figure a paper colour and quiet axes, and :func:`aquarelle.add_paper` adds texture:

.. plot::
   :context: close-figs
   :include-source:

   with plt.style.context(aquarelle.paper_style("warm")):
       fig, ax = plt.subplots(figsize=(6, 4))
       aquarelle.add_paper(fig, "warm", texture=0.3)
       aquarelle.scatter(ax, "height", "weight", data=plants, label="plants", seed=1)
       aquarelle.smooth(ax, "height", "weight", data=plants, method="loess", label="loess", seed=1)
       ax.set(xlabel="Height (cm)", ylabel="Weight (g)")
       ax.legend()

Next steps
----------

* :doc:`../how-to/bars-and-areas` paints bars, stacked areas and ribbons
* :doc:`../how-to/distributions` paints the distribution of a sample
* :doc:`../how-to/smooth-trends` fits straight lines and tunes the curve
* :doc:`../how-to/legends` explains what each key shows
