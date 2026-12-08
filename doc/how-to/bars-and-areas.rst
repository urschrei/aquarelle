Paint bars and areas
====================

Bars, areas and ribbons are painted fills, with the arguments of :class:`aquarelle.Paint`. Positions can be numbers, categories or dates. The examples use the ``mpg`` and ``economics`` datasets that come with aquarelle.

Paint bars
----------

:func:`aquarelle.bar` and :func:`aquarelle.barh` take the arguments of Matplotlib's ``ax.bar()`` and ``ax.barh()`` and mean the same by them: bars 0.8 wide, centred on their positions unless ``align="edge"``, starting at 0 unless ``bottom`` (or ``left``) says otherwise. Count with pandas or NumPy, then paint the counts:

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

Categories are placed in the order given, as by ``ax.barh()``. Without ``color``, bars take the axes' next colour, as Matplotlib's do. ``width`` is in data units, or a timedelta on an axis of dates.

To bin numbers and paint the counts in one step, use :func:`aquarelle.hist`: see :doc:`distributions`.

To stack bars, start each layer at the top of the one below, as in Matplotlib:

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

:func:`aquarelle.fill_between` paints the area between two series, or between a series and a value, as Matplotlib's ``ax.fill_between()`` fills it: in the order given, with a gap at a missing value, and with its ``where``, ``interpolate`` and ``step``:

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

Give two series to paint the band between them. Here the band is the range of the savings rate over each year, behind its mean, which :func:`aquarelle.line` paints as ``ax.plot()`` draws it, in the order given, as a brush stroke:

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

The rolling windows leave the first and last values missing; a missing value leaves a gap in a ribbon, and breaks a line into strokes.

Stack areas
-----------

:func:`aquarelle.stackplot` stacks series on each other as Matplotlib's ``ax.stackplot()`` does, the first at the bottom, and takes its ``baseline``: ``"zero"``, ``"sym"``, ``"wiggle"`` or ``"weighted_wiggle"``. Each area takes a colour from the axes' cycle unless ``colors`` says otherwise, and each label gives an area an entry in the legend:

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

The areas are one layer, painted together: one ``seed`` covers them all. Their outlines are Matplotlib's own, so a missing value leaves a gap in its area and in those above it.
