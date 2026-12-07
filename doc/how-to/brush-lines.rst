Paint lines with a brush
========================

:func:`aquarelle.brush` paints each line as one stroke. Lengths, ``width`` included, are millimetres on the page.

Paint lines from data
---------------------

Pass a line as an ``(n, 2)`` array of x and y, or several lines as a list of them. ``color``, ``alpha`` and ``width`` take one value, or one per line:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   x = np.linspace(0, 10, 200)
   lines = [np.column_stack([x, np.sin(x + k) + 2 * k]) for k in range(3)]

   fig, ax = plt.subplots(figsize=(6, 3.5))
   aquarelle.brush(
       ax, lines, color=["#4E9DB5", "#B9794F", "#6B8F4E"], width=[1, 1.5, 2], seed=7
   )

A row with NaN is dropped, and the stroke joins the points either side of it. LineStrings, MultiLineStrings and GeoSeries work too: each part of a MultiLineString is a stroke of its own.

Shape the stroke
----------------

``width_variation`` sets how much the width changes along a stroke, and ``variation_size`` how quickly. ``taper`` is the distance from each end over which the stroke narrows. For a line of constant width with square ends, set both to 0:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   x = np.linspace(0, 10, 200)
   fig, ax = plt.subplots(figsize=(6, 2.5))
   aquarelle.brush(ax, np.column_stack([x, np.sin(x)]), width=2, seed=7)
   aquarelle.brush(
       ax,
       np.column_stack([x, np.sin(x) - 3]),
       width=2,
       width_variation=0,
       taper=0,
       seed=7,
   )

Paint with a dry brush
----------------------

``pigment_variation`` lets the paint run thin along the stroke, as a brush does when it runs low. ``dry_brush`` breaks the thin passages into streaks:

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle

   x = np.linspace(0, 10, 200)
   fig, ax = plt.subplots(figsize=(6, 2.5))
   aquarelle.brush(
       ax,
       np.column_stack([x, np.sin(x)]),
       width=4,
       pigment_variation=0.6,
       dry_brush=0.8,
       seed=7,
   )

The thin passages fall at random, so on a chart they don't reflect the data. You should use them with care.
