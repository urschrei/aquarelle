Change a layer after drawing it
===============================

Each function returns the layer it paints, and each argument that sets the paint has a ``set_`` method of the same name, as Matplotlib's artists have. ``get_`` methods read them back. The paint is computed again when the figure is next drawn.

Change a layer
--------------

Here both maps are painted alike, and the second is then changed:

.. plot::
   :include-source:

   import geopandas as gpd
   import matplotlib.pyplot as plt

   import aquarelle
   from aquarelle.datasets import ireland

   plt.style.use(aquarelle.paper_style(base_size=9))
   counties = gpd.read_file(ireland()).to_crs("EPSG:2157")
   provinces = {"Connacht": "#B9794F", "Leinster": "#4E9DB5", "Munster": "#D9B25A", "Ulster": "#7259A8"}

   fig, axs = plt.subplots(1, 2, figsize=(7, 4.5), layout="compressed")
   layers = [aquarelle.fill(ax, counties, color="#D9B25A", seed=1) for ax in axs]
   layers[1].set_color(counties["province"].map(provinces))
   layers[1].set_merge(True)
   layers[1].set_wobble(0.8)
   for ax, title in zip(axs, ["As painted", "Changed"]):
       ax.set_title(title)
       ax.set_axis_off()

A value is checked as the constructor checks it, and one it refuses raises the same error and changes nothing. Setting a value the layer already has paints nothing anew.

Set the paint's opacity
-----------------------

``opacity`` is the paint's typical opacity, one value or one per shape. Set it with ``set_opacity()``. ``alpha`` is Matplotlib's, in the constructor as in ``set_alpha()``, and fades the whole layer, as it fades any artist:

.. code-block:: python

   painted.set_opacity(0.8)
   painted.set_alpha(0.5)

Fading the layer only lays the paint over the figure differently, so it is quick.

Tune with set and setp
----------------------

``set()`` takes any of the settings at once, as for Matplotlib's artists, and ``plt.setp()`` sets them on several layers:

.. code-block:: python

   painted.set(wobble=0.8, granulation=0.6, seed=2)
   plt.setp([painted, washed], monochrome=True)

``plt.getp(painted)`` lists every setting with its value, and ``plt.setp(painted)`` lists what can be set. Settings given together are checked together, so new shapes can come with a colour for each.

Give a layer new shapes or data
-------------------------------

``set_shapes()`` gives a fill or a wash new shapes, ``set_lines()`` gives brush strokes new lines, and ``set_offsets()`` moves points, as for Matplotlib's scatter plots. A smooth takes ``set_line()`` and ``set_band()``, and hachures ``set_elevation()``. With one colour, opacity or size per shape, give new ones for a new number of shapes:

.. code-block:: python

   dots.set(offsets=xy, color=colours)

As in Matplotlib, new data leaves the axes' limits alone. ``ax.relim()`` doesn't count paint, so fit the limits again with :func:`aquarelle.relim`, then ``ax.autoscale_view()``:

.. code-block:: python

   painted.set_shapes(new_shapes)
   aquarelle.relim(ax)
   ax.autoscale_view()

A wash keeps room in the limits for its reach. A new ``width``, ``roughness`` or ``direction`` widens that room when the limits are autoscaled. The room only grows, as data limits do; :func:`aquarelle.relim` works it out anew.

Legend keys are painted from the layer as it is when ``ax.legend()`` is called, as Matplotlib's are. Call it again after a change.

Animate a layer
---------------

Change a layer in each frame of Matplotlib's ``FuncAnimation``:

.. code-block:: python

   from matplotlib.animation import FuncAnimation

   fig, ax = plt.subplots()
   dots = aquarelle.scatter(ax, x[0], y[0], seed=1, dpi="figure")

   def update(frame):
       dots.set(offsets=np.column_stack([x[frame], y[frame]]), seed=frame + 1)
       return [dots]

   animation = FuncAnimation(fig, update, frames=len(x))
   animation.save("dots.gif", writer="pillow")

Each frame is painted anew, so a coarse grid, as ``dpi="figure"`` gives on screen, keeps it quick. The same values paint the same frame again, so an animation that returns to its start loops cleanly.
