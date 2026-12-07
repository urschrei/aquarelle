Paint a distribution
====================

:func:`aquarelle.density` paints a Gaussian kernel density estimate of a sample as an area. It is computed as seaborn's ``kdeplot()`` computes it, by SciPy's :class:`~scipy.stats.gaussian_kde`, and takes the same arguments.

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
   aquarelle.density(ax, x, bw_adjust=0.4, label="bw_adjust=0.4", seed=2)
   ax.legend()

The bandwidth comes from Scott's rule, SciPy's default. ``bw_method`` takes SciPy's ``"silverman"``, a multiple of the sample's standard deviation, or a function, and ``bw_adjust`` multiplies the bandwidth: below 1 shows more detail, above 1 smooths more. The estimate runs ``cut`` bandwidths, 3 by default, past the extreme values, and no further than ``clip``; it is evaluated at ``gridsize`` points.

To draw ggplot2's curve, take R's rule and ggplot2's grid: ``bw_method="nrd0"`` (or ``"nrd"``), ``cut=0`` and ``gridsize=512``. R bins the sample before smoothing it, so the two agree to about a thousandth of the peak.

Weigh the values
----------------

``weights`` gives each value a weight, as a column name or an array, as SciPy takes them. Scott's and Silverman's rules count the weighted sample's effective size; R's rules ignore the weights, as R does.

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
