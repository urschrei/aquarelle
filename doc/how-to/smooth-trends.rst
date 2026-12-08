Smooth a trend
==============

:func:`aquarelle.smooth` fits a line through points and paints it as a stroke over its confidence band. The examples use the ``mpg`` dataset that comes with aquarelle.

Choose a method
---------------

``method="lm"``, the default, fits a straight line by least squares, as seaborn's ``regplot()`` does. ``method="loess"`` fits a local regression with R's own Fortran, through `scikit-misc <https://has2k1.github.io/scikit-misc/>`_; install it with ``pip install aquarelle[smooth]``:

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
   aquarelle.smooth(ax, "displ", "hwy", data=cars, label="lm", seed=1)
   aquarelle.smooth(ax, "displ", "hwy", data=cars, method="loess", label="loess", seed=2)
   ax.set(xlabel="Engine displacement (litres)", ylabel="Highway miles per gallon")
   ax.legend()

Tune the curve
--------------

For loess, ``span`` is the share of the points each local fit uses: smaller follows the points more closely. ``level`` sets the band's confidence, and ``se=False`` leaves the band out:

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
   aquarelle.smooth(ax, "displ", "hwy", data=cars, method="loess", span=0.3, level=0.99, label="span=0.3, 99%", seed=1)
   aquarelle.smooth(ax, "displ", "hwy", data=cars, method="loess", se=False, width=0.8, label="no band", seed=2)
   ax.set(xlabel="Engine displacement (litres)", ylabel="Highway miles per gallon")
   ax.legend()

The line is evaluated at ``n`` points, 100 by default, across the range of x; it needs at least two distinct values of x. ``width`` is the stroke's width in mm, and ``stroke_opacity`` its opacity; ``opacity`` is the band's.

Where R's ``loess()`` warns, on few points or many ties, aquarelle warns too, with :class:`aquarelle.LoessWarning`. The line is R's; if the band cannot be estimated, it is left out.
