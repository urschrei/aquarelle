Paint a distribution
====================

:func:`aquarelle.density` paints a Gaussian kernel density estimate of a sample as an area, as ``geom_density()`` does.

Paint a density
---------------

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   rng = np.random.default_rng(8)
   x = np.r_[rng.normal(0, 1, 300), rng.normal(4, 0.7, 150)]

   fig, ax = plt.subplots(figsize=(5, 3))
   aquarelle.density(ax, x, label="default", seed=1)
   aquarelle.density(ax, x, adjust=0.4, color="#4E9DB5", label="adjust=0.4", seed=2)
   ax.legend()

The estimate runs over the range of the sample. Its bandwidth comes from Silverman's rule of thumb, R's ``bw.nrd0()``. ``bw="nrd"`` uses Scott's variation, a number sets it, and ``adjust`` multiplies it: below 1 shows more detail, above 1 smooths more.

Weigh the values
----------------

``weights`` gives each value a weight, as a column name or an array. The weights are scaled to sum to 1, and the bandwidth is chosen without them, as R does.

Change the scale
----------------

``scale="count"`` multiplies the density by the number of values, so that samples of different sizes compare; ``scale="scaled"`` divides it by its peak. ``orientation="horizontal"`` lays the density along y:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   rng = np.random.default_rng(8)
   fig, ax = plt.subplots(figsize=(3, 4))
   aquarelle.density(ax, rng.gamma(2, 2, 400), scale="scaled", orientation="horizontal", seed=4)
