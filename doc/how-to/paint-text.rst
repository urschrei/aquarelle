Paint text
==========

:func:`aquarelle.text` paints text as :meth:`matplotlib.axes.Axes.text` sets it: ``fontsize`` in points, ``ha``, ``va``, ``rotation`` and ``rotation_mode``, and Matplotlib's font arguments. Each label is one line. Pass arrays to paint many labels as one layer. The examples use five Irish mountains:

.. plot::
   :context: reset
   :include-source:
   :nofigs:

   import matplotlib.pyplot as plt
   import numpy as np
   from matplotlib.transforms import offset_copy

   import aquarelle

   plt.style.use(aquarelle.paper_style())
   names = ["Carrauntoohil", "Lugnaquilla", "Galtymore", "Mweelrea", "Nephin"]
   height = np.array([1039, 925, 919, 814, 806])
   latitude = np.array([52.00, 52.97, 52.37, 53.64, 54.01])

Label points
------------

Give the labels the points' positions, and move them aside in points with :func:`~matplotlib.transforms.offset_copy`:

.. plot::
   :context: close-figs
   :include-source:

   fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
   aquarelle.scatter(ax, height, latitude, seed=2)
   beside = offset_copy(ax.transData, fig, x=6, units="points")
   aquarelle.text(ax, height, latitude, names, va="center", transform=beside, seed=2)
   ax.set(xlim=(780, 1120), xlabel="Height (m)", ylabel="Latitude")

Text leaves the axes' limits alone, as Matplotlib's does, and is only painted within the axes. Set limits that leave room for the labels.

Paint a title
-------------

Paint a title in an axes of its own above the chart, in the axes' coordinates:

.. plot::
   :context: close-figs
   :include-source:

   fig = plt.figure(figsize=(6, 3.5), layout="constrained")
   top, ax = fig.subplots(2, 1, height_ratios=[1, 4])
   aquarelle.text(
       top, 0, 0.4, "Five Irish mountains", fontsize=24, transform=top.transAxes, seed=3
   )
   top.set_axis_off()
   aquarelle.barh(ax, names, height, color="#B9794F", wobble=0.1, wobble_size=0.625, seed=3)
   ax.set(xlabel="Height (m)")
   ax.invert_yaxis()

The edges of letters stray a quarter as far as a fill's, and less below 36 points, so that letters keep clean shapes. Set ``wobble`` and ``wobble_size`` to change how far and how coarsely they stray.

Label a circle
--------------

``ha``, ``va`` and ``rotation`` take one value per label. With ``rotation_mode="anchor"``, each label turns about its anchor. Turn the labels on the left half by a further 180 degrees, and align them to the right, so that they read from the outside in:

.. plot::
   :context: close-figs
   :include-source:
   :scale: 60
   :align: center

   months = [
       "January", "February", "March", "April", "May", "June",
       "July", "August", "September", "October", "November", "December",
   ]
   angle = 90 - 30 * np.arange(12)
   theta = np.radians(angle)
   left = np.cos(theta) < -1e-9
   circle = np.linspace(0, 2 * np.pi, 200)

   fig, ax = plt.subplots(figsize=(4.5, 4.5), layout="constrained")
   aquarelle.brush(
       ax, np.column_stack([np.cos(circle), np.sin(circle)]), color="#4E9DB5", width=2, seed=5
   )
   aquarelle.text(
       ax,
       1.1 * np.cos(theta),
       1.1 * np.sin(theta),
       months,
       ha=np.where(left, "right", "left"),
       va="center",
       rotation=np.where(left, angle + 180, angle),
       rotation_mode="anchor",
       fontsize=9,
       seed=5,
   )
   ax.set(xlim=(-1.8, 1.8), ylim=(-1.8, 1.8), aspect="equal")
   ax.set_axis_off()

To paint the outlines of letters as shapes, with sizes in data coordinates, see :doc:`paint-paths`.
