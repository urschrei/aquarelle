Smooth a trend
==============

:func:`aquarelle.smooth` fits a line through points and paints it as a stroke over its confidence band. The examples use the ``mpg`` dataset that comes with aquarelle.

Choose a method
---------------

``method="linear"`` (the default) fits a least-squares line. ``method="loess"`` fits a local regression via `scikit-misc <https://has2k1.github.io/scikit-misc/>`_; install it with ``uv add "aquarelle[smooth]"`` or ``pip install "aquarelle[smooth]"``:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import mpg

   plt.style.use(aquarelle.paper_style())
   cars = pd.read_csv(mpg())

   fig, ax = plt.subplots(figsize=(7, 4.5))
   aquarelle.scatter(ax, "displ", "hwy", data=cars, opacity=0.4, seed=1)
   aquarelle.smooth(ax, "displ", "hwy", data=cars, label="linear", seed=1)
   aquarelle.smooth(ax, "displ", "hwy", data=cars, method="loess", label="loess", seed=2)
   ax.set(xlabel="Engine displacement (litres)", ylabel="Highway miles per gallon")
   ax.legend()

Tune the curve
--------------

For loess, ``span`` is the share of the points each local fit uses: smaller follows the points more closely. ``ci`` sets the band's confidence level in percent, and ``ci=None`` leaves the band out:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import mpg

   plt.style.use(aquarelle.paper_style())
   cars = pd.read_csv(mpg())

   fig, ax = plt.subplots(figsize=(7, 4.5))
   aquarelle.scatter(ax, "displ", "hwy", data=cars, opacity=0.4, seed=1)
   aquarelle.smooth(ax, "displ", "hwy", data=cars, method="loess", span=0.3, ci=99, label="span=0.3, 99%", seed=1)
   aquarelle.smooth(ax, "displ", "hwy", data=cars, method="loess", ci=None, width=0.8, label="no band", seed=2)
   ax.set(xlabel="Engine displacement (litres)", ylabel="Highway miles per gallon")
   ax.legend()

The line is evaluated at ``n`` points, 100 by default, across the range of x; it needs at least two distinct values of x. ``width`` (in mm) and ``opacity`` style the stroke, while ``band_opacity`` and ``band_color`` (matching the stroke by default) style the band.

With few points or many tied x values, loess emits :class:`aquarelle.LoessWarning`; the fitted line is still drawn, and the confidence band is omitted if it cannot be estimated.
