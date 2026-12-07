Smooth a trend
==============

:func:`aquarelle.smooth` fits a curve through points and paints it as a stroke over its confidence band, as ``geom_smooth()`` does.

Choose a method
---------------

``method="loess"``, the default, fits a local regression with R's own Fortran, through `scikit-misc <https://has2k1.github.io/scikit-misc/>`_. Install it with ``pip install aquarelle[smooth]``. ``method="lm"`` fits a straight line by least squares, and needs nothing more:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   rng = np.random.default_rng(3)
   x = rng.uniform(0, 10, 80)
   y = np.sin(x / 2) * 3 + x + rng.normal(0, 1, 80)

   fig, ax = plt.subplots(figsize=(5, 3.5))
   aquarelle.scatter(ax, x, y, seed=1)
   aquarelle.smooth(ax, x, y, label="loess", seed=1)
   aquarelle.smooth(ax, x, y, method="lm", color="#9B4E8F", label="lm", seed=2)
   ax.legend()

ggplot2 switches to a generalised additive model for 1000 points or more; aquarelle fits loess unless told otherwise.

Tune the curve
--------------

``span`` is the share of the points each local fit uses: smaller follows the points more closely. ``level`` sets the band's confidence, and ``se=False`` leaves the band out:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   rng = np.random.default_rng(3)
   x = rng.uniform(0, 10, 80)
   y = np.sin(x / 2) * 3 + x + rng.normal(0, 1, 80)

   fig, ax = plt.subplots(figsize=(5, 3.5))
   aquarelle.scatter(ax, x, y, seed=1)
   aquarelle.smooth(ax, x, y, span=0.3, level=0.99, seed=1)
   aquarelle.smooth(ax, x, y, se=False, color="#B9794F", width=0.8, seed=2)

The line is evaluated at ``n`` points, 80 by default, across the range of x. With fewer than two distinct values of x, nothing is painted, as in ggplot2. ``width`` is the stroke's width in mm, and ``stroke_alpha`` its opacity; ``alpha`` is the band's.

Where R's ``loess()`` warns, on few points or many ties, aquarelle warns too, with :class:`aquarelle.LoessWarning`. The line is R's; if the band cannot be estimated, it is left out.
