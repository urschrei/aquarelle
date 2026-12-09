Paint bars and areas
====================

Bars, areas and ribbons are painted fills, with the arguments of :class:`aquarelle.Paint`. Positions can be numbers, categories or dates. The examples use the ``mpg`` and ``economics`` datasets that come with aquarelle.

Paint bars
----------

:func:`aquarelle.bar` and :func:`aquarelle.barh` take the same arguments as Matplotlib's ``ax.bar()`` and ``ax.barh()``:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import mpg

   plt.style.use(aquarelle.paper_style())
   cars = pd.read_csv(mpg())
   counts = cars["class"].value_counts(ascending=True)

   fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
   aquarelle.barh(ax, counts.index, counts.to_numpy(), seed=1)
   ax.set(xlabel="Cars")

``width`` is in data units, or a timedelta on an axis of dates.

To bin numbers and paint the counts in one step, use :func:`aquarelle.hist`: see :doc:`distributions`.

Stack bars with ``bottom``, as in Matplotlib:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import mpg

   plt.style.use(aquarelle.paper_style())
   cars = pd.read_csv(mpg())
   counts = pd.crosstab(cars["drv"], cars["year"])
   drives = counts.index.map({"4": "four-wheel", "f": "front", "r": "rear"})

   fig, ax = plt.subplots(figsize=(7, 4.5))
   aquarelle.bar(ax, drives, counts[1999], label="1999", seed=1)
   aquarelle.bar(ax, drives, counts[2008], bottom=counts[1999], label="2008", seed=2)
   ax.set(xlabel="Drive", ylabel="Cars")
   ax.legend()

Paint an area
-------------

:func:`aquarelle.fill_between` paints the area between two series (or a series and a scalar) and takes the same arguments as Matplotlib's ``ax.fill_between()``, including ``where``, ``interpolate`` and ``step``:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import economics

   plt.style.use(aquarelle.paper_style())
   us = pd.read_csv(economics(), parse_dates=["date"])

   fig, ax = plt.subplots(figsize=(7, 4.5))
   aquarelle.fill_between(ax, us["date"], us["unemploy"] / 1000, seed=1)
   ax.set(ylabel="Unemployed (millions)")

:func:`aquarelle.fill_betweenx` fills along y.

Paint a ribbon
--------------

Give two series to paint the band between them. Here the band is the range of the savings rate over each year, behind its mean, which :func:`aquarelle.line` paints as a brush stroke:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import economics

   plt.style.use(aquarelle.paper_style())
   us = pd.read_csv(economics(), parse_dates=["date"])
   year = us["psavert"].rolling(12, center=True)

   fig, ax = plt.subplots(figsize=(7, 4.5))
   aquarelle.fill_between(ax, us["date"], year.min(), year.max(), color="#4E9DB5", opacity=0.35, seed=1)
   aquarelle.line(ax, us["date"], year.mean(), color="#253171", seed=1)
   ax.set(ylabel="Personal savings rate (%)")

Missing values leave gaps in a ribbon and split a :func:`~aquarelle.line` into separate strokes.

Stack areas
-----------

:func:`aquarelle.stackplot` takes the same arguments as Matplotlib's ``ax.stackplot()``, including ``baseline`` and ``labels``:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle
   from aquarelle.datasets import mpg

   plt.style.use(aquarelle.paper_style())
   cars = pd.read_csv(mpg())
   # Cars of each drive train, by engine size to the nearest half litre.
   counts = pd.crosstab((cars["displ"] * 2).round() / 2, cars["drv"])

   fig, ax = plt.subplots(figsize=(7, 4.5))
   aquarelle.stackplot(
       ax, counts.index, counts.T.to_numpy(), labels=["four-wheel", "front", "rear"], seed=5
   )
   ax.set(xlabel="Engine displacement (litres)", ylabel="Cars")
   ax.legend(title="Drive")

All stacked areas form one layer sharing a single ``seed``. A missing value leaves a gap in its area and in those above it.
