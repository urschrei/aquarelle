Paint a distribution
====================

:func:`aquarelle.density` paints a Gaussian kernel density estimate of a sample as an area. It is computed as seaborn's ``kdeplot()`` computes it, by SciPy's :class:`~scipy.stats.gaussian_kde`, and takes the same arguments. The examples use the ``mpg`` dataset that comes with aquarelle.

Paint a density
---------------

Paint each group as a layer of its own. Each takes the axes' next colour; a lower ``alpha`` keeps the overlaps easy to read:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import mpg

   plt.style.use(aquarelle.paper_style())
   cars = pd.read_csv(mpg())
   drives = {"4": "four-wheel", "f": "front", "r": "rear"}

   fig, ax = plt.subplots(figsize=(7, 4.5))
   for drive, group in cars.groupby("drv"):
       aquarelle.density(ax, "hwy", data=group, alpha=0.4, label=drives[drive], seed=2)
   ax.set(xlabel="Highway miles per gallon", ylabel="Density")
   ax.legend(title="Drive")

Tune the bandwidth
------------------

The bandwidth comes from Scott's rule, SciPy's default. ``bw_method`` takes SciPy's ``"silverman"``, a multiple of the sample's standard deviation, or a function, and ``bw_adjust`` multiplies the bandwidth: below 1 shows more detail, above 1 smooths more:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import mpg

   plt.style.use(aquarelle.paper_style())
   cars = pd.read_csv(mpg())

   fig, ax = plt.subplots(figsize=(7, 4.5))
   aquarelle.density(ax, "hwy", data=cars, label="Scott's rule", seed=1)
   aquarelle.density(ax, "hwy", data=cars, bw_adjust=0.4, alpha=0.4, label="bw_adjust=0.4", seed=2)
   ax.set(xlabel="Highway miles per gallon", ylabel="Density")
   ax.legend()

The estimate runs ``cut`` bandwidths, 3 by default, past the extreme values, and no further than ``clip``; it is evaluated at ``gridsize`` points.

To draw ggplot2's curve, take R's rule and ggplot2's grid: ``bw_method="nrd0"`` (or ``"nrd"``), ``cut=0`` and ``gridsize=512``. R bins the sample before smoothing it, so the two agree to about a thousandth of the peak.

Weigh the values
----------------

``weights`` gives each value a weight, as a column name or an array, as SciPy takes them. Scott's and Silverman's rules count the weighted sample's effective size; R's rules ignore the weights, as R does.

Paint in grey
-------------

``monochrome=True`` paints each colour in the grey of the same lightness. Greys have an order, from light to dark, and a reader sees that order in the data, so use them for one colour, or for colours that already run from light to dark, as the number of cylinders does here:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import mpg

   plt.style.use(aquarelle.paper_style())
   cars = pd.read_csv(mpg())
   shades = {4: "#D9C3A5", 6: "#B9794F", 8: "#5E3A22"}

   fig, ax = plt.subplots(figsize=(7, 4.5))
   for cylinders, colour in shades.items():
       group = cars[cars["cyl"] == cylinders]
       aquarelle.density(ax, "hwy", data=group, color=colour, monochrome=True, label=cylinders, seed=2)
   ax.set(xlabel="Highway miles per gallon", ylabel="Density")
   ax.legend(title="Cylinders")

Change the scale
----------------

``scale="count"`` multiplies the density by the number of values, so that groups of different sizes compare; ``scale="scaled"`` divides it by its peak. Here far fewer cars have rear-wheel drive than front-wheel drive, and the counts show it:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import mpg

   plt.style.use(aquarelle.paper_style())
   cars = pd.read_csv(mpg())

   fig, ax = plt.subplots(figsize=(7, 4.5))
   for drive, name in [("f", "front"), ("r", "rear")]:
       group = cars[cars["drv"] == drive]
       aquarelle.density(ax, "cty", data=group, scale="count", alpha=0.4, label=name, seed=4)
   ax.set(xlabel="City miles per gallon", ylabel="Cars per mile per gallon")
   ax.legend(title="Drive")

``orientation="horizontal"`` lays the density along y, with the values on the y axis.
