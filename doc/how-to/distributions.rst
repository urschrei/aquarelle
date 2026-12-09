Paint a distribution
====================

:func:`aquarelle.hist` paints a histogram, and :func:`aquarelle.density` paints a Gaussian kernel density estimate using SciPy's :class:`~scipy.stats.gaussian_kde` with the arguments of seaborn's ``kdeplot()``. The examples use the ``mpg`` dataset that comes with aquarelle.

Paint a histogram
-----------------

:func:`aquarelle.hist` takes the same arguments as Matplotlib's ``ax.hist()``:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import mpg

   plt.style.use(aquarelle.paper_style())
   cars = pd.read_csv(mpg())

   fig, ax = plt.subplots(figsize=(7, 4.5))
   aquarelle.hist(ax, "hwy", data=cars, bins=16, seed=1)
   ax.set(xlabel="Highway miles per gallon", ylabel="Cars")

It returns the counts, the edges of the bins and the painted layer.

Compare groups in a histogram
-----------------------------

Pass a list of datasets to paint grouped bars, or add ``stacked=True`` to stack them:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import mpg

   plt.style.use(aquarelle.paper_style())
   cars = pd.read_csv(mpg())
   drives = {"4": "four-wheel", "f": "front", "r": "rear"}
   groups = [cars.loc[cars["drv"] == drive, "hwy"] for drive in drives]

   fig, ax = plt.subplots(figsize=(7, 4.5))
   aquarelle.hist(ax, groups, bins=16, stacked=True, label=list(drives.values()), seed=3)
   ax.set(xlabel="Highway miles per gallon", ylabel="Cars")
   ax.legend(title="Drive")

Each dataset is a layer of its own, and one ``seed`` covers them all. ``histtype="stepfilled"`` paints each dataset as one area. ``histtype="step"`` outlines it with :class:`aquarelle.Brush` and accepts brush arguments.

Paint a density
---------------

Paint each group as a layer of its own. Each takes the axes' next colour; a lower ``opacity`` keeps the overlaps easy to read:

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
       aquarelle.density(ax, "hwy", data=group, opacity=0.4, label=drives[drive], seed=2)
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
   aquarelle.density(ax, "hwy", data=cars, bw_adjust=0.4, opacity=0.4, label="bw_adjust=0.4", seed=2)
   ax.set(xlabel="Highway miles per gallon", ylabel="Density")
   ax.legend()

The estimate runs ``cut`` bandwidths, 3 by default, past the extreme values, and no further than ``clip``; it is evaluated at ``gridsize`` points.

To match ggplot2's density curve, use ``bw_method="nrd0"`` (or ``"nrd"``), ``cut=0`` and ``gridsize=512``.

Weigh the values
----------------

``weights`` accepts an array or column name of observation weights. Scott's and Silverman's bandwidth rules use the weighted effective sample size, whereas ``"nrd0"`` and ``"nrd"`` ignore weights.

Paint in grey
-------------

``monochrome=True`` converts each colour to a grey of the same lightness. Because greys imply an order from light to dark, use ``monochrome`` for a single colour or for ordered groups such as cylinder counts:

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

``stat="count"`` multiplies the density by the number of values, so areas reflect group sizes; ``stat="scaled"`` divides it by its peak. Here ``stat="count"`` shows how few cars have rear-wheel drive compared with front-wheel drive:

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
       aquarelle.density(ax, "cty", data=group, stat="count", opacity=0.4, label=name, seed=4)
   ax.set(xlabel="City miles per gallon", ylabel="Cars per mile per gallon")
   ax.legend(title="Drive")

``orientation="horizontal"`` lays the density along y, with the values on the y axis.
