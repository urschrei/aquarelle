Paint pies and rings
====================

:func:`aquarelle.pie` paints a pie chart as :meth:`matplotlib.axes.Axes.pie` draws one, and a ring with ``width``. The examples use the population of the provinces of Ireland at the census of 2022, from the counties that come with aquarelle:

.. plot::
   :context: reset
   :include-source:
   :nofigs:

   import geopandas as gpd
   import matplotlib.pyplot as plt
   import numpy as np

   import aquarelle
   from aquarelle.datasets import ireland

   plt.style.use(aquarelle.paper_style())
   counties = gpd.read_file(ireland())
   republic = counties[counties["jurisdiction"] == "Ireland"]
   people = republic.groupby("province")["population"].sum()
   provinces = {"Connacht": "#B9794F", "Leinster": "#4E9DB5", "Munster": "#D9B25A", "Ulster": "#7259A8"}
   colours = [provinces[p] for p in people.index]

Paint a pie
-----------

Pass the sizes, and ``labels`` for a legend. ``startangle=90`` and ``counterclock=False`` start at the top and go clockwise:

.. plot::
   :context: close-figs
   :include-source:
   :scale: 60
   :align: center

   fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
   aquarelle.pie(
       ax, people, labels=people.index, colors=colours,
       startangle=90, counterclock=False, opacity=0.6, seed=1,
   )
   fig.legend(loc="outside right center")

Neighbouring wedges share their edges, so no paper shows between them.

Paint a ring with labels
------------------------

``width`` is how far each wedge reaches in from the edge, and ``gap`` the width of the paper between wedges, both in data units. Label each wedge with :func:`aquarelle.text` at the angle of its middle, and set limits that leave room for the labels after :func:`~aquarelle.pie` sets its own:

.. plot::
   :context: close-figs
   :include-source:
   :scale: 60
   :align: center

   share = people / people.sum()
   middle = np.radians(90 - 360 * (share.cumsum() - share / 2))
   right = np.cos(middle) >= 0

   fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
   aquarelle.pie(
       ax, people, colors=colours, width=0.3, gap=0.04,
       startangle=90, counterclock=False, opacity=0.7, seed=2,
   )
   aquarelle.text(
       ax,
       1.1 * np.cos(middle),
       1.1 * np.sin(middle),
       [f"{p} {s:.0%}" for p, s in share.items()],
       ha=np.where(right, "left", "right"),
       va="center",
       fontsize=10,
       seed=2,
   )
   aquarelle.text(ax, 0, 0, "2022", ha="center", va="center", fontsize=16, seed=2)
   ax.set(xlim=(-2.1, 2.1), ylim=(-1.4, 1.4))

Paint a ring on polar axes
--------------------------

On polar axes, :func:`aquarelle.bar` paints the same ring: each bar starts at the angle of its wedge, spans its share of the circle and starts at the ring's inner radius. Give it the edges of :func:`aquarelle.pie`, which stray less than those of a bar.

.. plot::
   :context: close-figs
   :include-source:
   :scale: 60
   :align: center

   start = np.pi / 2 - 2 * np.pi * share.cumsum()

   fig = plt.figure(figsize=(3.5, 3.5), layout="constrained")
   ax = fig.add_subplot(projection="polar")
   aquarelle.bar(
       ax, start, 0.3, width=2 * np.pi * share, bottom=0.7,
       align="edge", color=colours, opacity=0.7, wobble=0.1, wobble_size=0.625, seed=3,
   )
   ax.set_ylim(0, 1.05)
   ax.set_axis_off()

Paint a ring round labels
-------------------------

Sort the labels by group, space them evenly round a circle, and paint a ring whose wedges are as long as each group, from the same start and in the same direction. Here are the counties of the Republic, each in the colour of its province, with a title painted as in :doc:`paint-text`:

.. plot::
   :context: close-figs
   :include-source:

   republic = republic.sort_values(["province", "name"])
   counts = republic["province"].value_counts().sort_index()
   n = len(republic)

   angle = 90 - 360 * (np.arange(n) + 0.5) / n
   theta = np.radians(angle)
   left = np.cos(theta) < 0
   middle = np.radians(90 - 360 * (counts.cumsum() - counts / 2) / n)
   right = np.cos(middle) >= 0

   fig = plt.figure(figsize=(6, 6.5), layout="constrained")
   top, ax = fig.subplots(2, 1, height_ratios=[1, 9])
   aquarelle.text(
       top, 0.5, 0.2, "Counties of the Republic of Ireland",
       fontsize=20, ha="center", transform=top.transAxes, seed=6,
   )
   top.set_axis_off()

   aquarelle.pie(
       ax, counts, colors=[provinces[p] for p in counts.index], width=0.06, gap=0.03,
       startangle=90, counterclock=False, frame=True, opacity=0.8, seed=6,
   )
   aquarelle.scatter(
       ax, 0.4 * np.cos(theta), 0.4 * np.sin(theta),
       color=republic["province"].map(provinces).tolist(), size=2.5, seed=6,
   )
   aquarelle.text(
       ax, 0.45 * np.cos(theta), 0.45 * np.sin(theta), republic["name"].tolist(),
       ha=np.where(left, "right", "left"), va="center",
       rotation=np.where(left, angle + 180, angle), rotation_mode="anchor",
       fontsize=10, seed=6,
   )
   aquarelle.text(
       ax, 1.07 * np.cos(middle), 1.07 * np.sin(middle), counts.index.tolist(),
       ha=np.where(right, "left", "right"), va="center", fontsize=12, seed=6,
   )
   aquarelle.text(ax, 0, 0, "by province", ha="center", va="center", fontsize=12, seed=6)
   ax.set(xlim=(-1.45, 1.45), ylim=(-1.2, 1.2))
   ax.set_axis_off()
