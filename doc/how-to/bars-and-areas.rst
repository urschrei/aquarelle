Paint bars and areas
====================

Bars, stacked areas and ribbons are painted fills, with the arguments of :class:`aquarelle.Paint`. Positions can be numbers, categories or dates.

Paint bars
----------

:func:`aquarelle.bar` and :func:`aquarelle.barh` take the arguments of Matplotlib's ``ax.bar()`` and ``ax.barh()`` and mean the same by them: bars 0.8 wide, centred on their positions unless ``align="edge"``, starting at 0 unless ``bottom`` (or ``left``) says otherwise. To stack bars, start each layer at the top of the one below, as in Matplotlib:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   years = np.arange(2019, 2025)
   wheat = np.array([4, 5, 3, 6, 5, 7])
   barley = np.array([2, 3, 3, 2, 4, 3])

   fig, ax = plt.subplots(figsize=(5, 3))
   aquarelle.bar(ax, years, wheat, color="#B9794F", label="wheat", seed=1)
   aquarelle.bar(ax, years, barley, bottom=wheat, color="#4E9DB5", label="barley", seed=2)
   ax.set_ylim(0, 13)
   ax.legend(loc="upper left", ncols=2)

Without ``color``, bars take the axes' next colour, as Matplotlib's do. ``width`` is in data units, or a timedelta on an axis of dates.

Count categories
----------------

Count with pandas or NumPy, then paint the counts. Categories are placed in order of appearance, as by ``ax.bar()``:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle

   trees = pd.Series(["oak", "ash", "oak", "hazel", "oak", "ash"])
   counts = trees.value_counts(sort=False)

   fig, ax = plt.subplots(figsize=(5, 3))
   aquarelle.bar(ax, counts.index, counts.to_numpy(), color="#B9794F", seed=3)

Stack areas
-----------

:func:`aquarelle.stackplot` stacks series on each other as Matplotlib's ``ax.stackplot()`` does, the first at the bottom, and takes its ``baseline``: ``"zero"``, ``"sym"``, ``"wiggle"`` or ``"weighted_wiggle"``. Each area takes a colour from Matplotlib's cycle unless ``colors`` says otherwise, and each label gives an area an entry in the legend:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   x = np.arange(12)
   rng = np.random.default_rng(2)
   fig, ax = plt.subplots(figsize=(5, 3))
   aquarelle.stackplot(
       ax,
       x,
       rng.uniform(1, 3, 12),
       rng.uniform(1, 2, 12),
       colors=["#B9794F", "#D9B25A"],
       labels=["sold", "kept"],
       seed=5,
   )
   ax.legend(loc="upper left")

The areas are one layer, painted together: one ``seed`` covers them all. Their outlines are Matplotlib's own, so a missing value leaves a gap in its area and in those above it.

Paint a ribbon
--------------

:func:`aquarelle.fill_between` paints the area between two series, or between a series and a value, as Matplotlib's ``ax.fill_between()`` fills it: in the order given, with a gap at a missing value, and with its ``where``, ``interpolate`` and ``step``. :func:`aquarelle.fill_betweenx` fills along y:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np
   import pandas as pd

   import aquarelle

   days = pd.date_range("2025-06-01", periods=30)
   mean = 15 + np.cumsum(np.random.default_rng(1).normal(0, 0.6, 30))

   fig, ax = plt.subplots(figsize=(6, 3))
   aquarelle.fill_between(ax, days, mean - 3, mean + 3, color="#4E9DB5", alpha=0.3, seed=1)
   aquarelle.line(ax, days, mean, seed=1)
   fig.autofmt_xdate()

:func:`aquarelle.line` paints the series as ``ax.plot()`` draws it, in the order given, as a brush stroke; a missing value breaks it into strokes.
