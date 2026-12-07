Paint bars and areas
====================

Bars, stacked areas and ribbons are painted fills, with the arguments of :class:`aquarelle.Paint`. Positions can be numbers, categories or dates.

Count categories
----------------

Give :func:`aquarelle.bar` positions but no heights, and it counts how often each occurs, as ``geom_bar()`` does:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import pandas as pd

   import aquarelle

   trees = pd.DataFrame({"kind": ["oak", "ash", "oak", "hazel", "oak", "ash"]})

   fig, ax = plt.subplots(figsize=(5, 3))
   aquarelle.bar(ax, "kind", data=trees, seed=3)

Categories are placed in order of appearance, as by ``ax.bar()``. Bars are 0.9 wide on an axis of categories. Elsewhere they are 0.9 of the smallest gap between positions wide, counting 0 as a position when counting, as ``geom_bar()`` does. ``width`` sets it, in data units, or as a timedelta on an axis of dates.

Give heights, and stack
-----------------------

Pass heights to paint them as they are. Bars at the same position stack in the order given, those below 0 downwards, as ``geom_col()`` stacks them. ``bottom`` starts each bar where you say instead, so a second layer can sit on the first, and :func:`aquarelle.barh` paints bars along x:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   years = np.arange(2019, 2025)
   wheat = np.array([4, 5, 3, 6, 5, 7])
   barley = np.array([2, 3, 3, 2, 4, 3])

   fig, ax = plt.subplots(figsize=(5, 3))
   aquarelle.bar(ax, years, wheat, label="wheat", seed=1)
   aquarelle.bar(ax, years, barley, bottom=wheat, color="#4E9DB5", label="barley", seed=2)
   ax.set_ylim(0, 13)
   ax.legend(loc="upper left", ncols=2)

Stack areas
-----------

:func:`aquarelle.stackplot` stacks series on each other, as ``geom_area()`` does. The first series is on top, as in ggplot2's legend order; ``reverse=True`` puts it at the bottom, as Matplotlib's ``ax.stackplot()`` does. Each area takes a colour from Matplotlib's cycle unless ``colors`` says otherwise, and each label gives an area an entry in the legend:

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

The areas are one layer, painted together as ggwatercolor paints a layer's groups: one ``seed`` covers them all. As ``geom_area()`` does, each area is interpolated at the others' positions and where any crosses 0; values below 0 stack downwards; and points with a missing value are dropped, so an area is painted over its own range of x and joined across gaps.

Paint a ribbon
--------------

:func:`aquarelle.fill_between` paints the area between two series, or between a series and a value. Rows with a missing value are dropped, and the rest are joined in order of x:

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

:func:`aquarelle.line` paints the series as one brush stroke, in order of x; :func:`aquarelle.brush` paints paths in the order given.
