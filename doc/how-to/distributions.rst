Paint a distribution
====================

:func:`aquarelle.hist` paints a histogram, binned and counted as Matplotlib's ``ax.hist()`` bins and counts it. :func:`aquarelle.density` paints a Gaussian kernel density estimate of a sample as an area. It is computed as seaborn's ``kdeplot()`` computes it, by SciPy's :class:`~scipy.stats.gaussian_kde`, and takes the same arguments. The examples use the ``mpg`` dataset that comes with aquarelle.

Paint a histogram
-----------------

:func:`aquarelle.hist` takes the arguments of Matplotlib's ``ax.hist()`` and means the same by them. ``bins`` is a number of bins, their edges, or one of NumPy's rules, such as ``"auto"``; ``range``, ``weights``, ``density`` and ``cumulative`` count as Matplotlib counts. Matplotlib bins the values and places the bars, so the bars sit on the axis, as its own do:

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

It returns the counts, the edges of the bins and the painted layer, as Matplotlib returns the counts, the edges and the patches. ``orientation="horizontal"`` lays the bars along y, and ``log=True`` puts the counts on a log scale.

Compare groups in a histogram
-----------------------------

Give several datasets, in a list, to paint them side by side in each bin, or ``stacked=True`` to stack them, the first at the bottom. Each dataset takes the axes' next colour, and a label each gives it an entry in the legend:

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

Each dataset is a layer of its own, and one ``seed`` covers them all. ``histtype="stepfilled"`` paints each dataset as one area. ``histtype="step"`` paints its outline with the brush, as :func:`aquarelle.line` paints a line, and takes the arguments of :class:`aquarelle.Brush`.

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
       aquarelle.density(ax, "cty", data=group, scale="count", opacity=0.4, label=name, seed=4)
   ax.set(xlabel="City miles per gallon", ylabel="Cars per mile per gallon")
   ax.legend(title="Drive")

``orientation="horizontal"`` lays the density along y, with the values on the y axis.
