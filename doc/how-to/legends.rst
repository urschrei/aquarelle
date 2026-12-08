Add a legend
============

Give a layer a ``label``, and ``ax.legend()`` draws a key for it. Layers without a label, or whose label starts with an underscore, are left out, as in Matplotlib.

What a key shows
----------------

Each key is painted with the layer's colour, opacity, settings and seed, as ggwatercolor's keys are:

* fills, bars, areas and densities: a swatch, inset from the key's edges; each labelled area of a stack has its own
* points: a disc of the points' size
* smooths: a stroke across the key, over a swatch of the band if the layer was asked for one (a ``ci``, or ``key_band=True``)
* brush strokes and lines: a short stroke, with a taper of at most 1 mm
* washes: a flat rectangle

Hachures have no key.

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   import numpy as np
   import shapely

   import aquarelle

   plt.style.use(aquarelle.paper_style())
   rng = np.random.default_rng(6)
   x = rng.uniform(0, 4, 40)
   y = x + rng.normal(0, 0.5, 40)

   fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
   aquarelle.wash(ax, [shapely.box(3, 0, 4, 1)], label="wash", seed=1)
   aquarelle.fill(ax, [shapely.box(3, 0, 4, 1)], color="#D9B25A", label="fill", seed=1)
   aquarelle.scatter(ax, x, y, label="points", seed=1)
   aquarelle.smooth(ax, x, y, method="linear", label="smooth", seed=1)
   aquarelle.brush(ax, np.array([[0, 4], [1.5, 4.5]]), label="brush", seed=1)
   ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))

Choose the entries
------------------

Pass layers as ``handles`` to choose them, in your own order:

.. code-block:: python

   dots = aquarelle.scatter(ax, x, y, seed=1)
   fit = aquarelle.smooth(ax, x, y, seed=1)
   ax.legend(handles=[fit, dots], labels=["trend", "measured"])

Artists made with the classes, such as :class:`aquarelle.Paint`, and added with ``ax.add_artist()``, aren't found by ``ax.legend()``; pass them as handles.

Keys are the size of the legend's handle box, as Matplotlib's are, so a large disc or a wide stroke can overflow its key. ``handleheight`` and ``handlelength`` make the box larger:

.. code-block:: python

   ax.legend(handleheight=2.5, handlelength=3)
