Paint Matplotlib paths
======================

:func:`aquarelle.shape_from_path` turns a Matplotlib :class:`~matplotlib.path.Path` into polygons that :func:`aquarelle.fill` paints. Use it for marker shapes, patches and the outlines of letters.

Paint a marker and a word
-------------------------

Take a marker's path from :class:`~matplotlib.markers.MarkerStyle`, and a word's from :class:`~matplotlib.textpath.TextPath`. Both are in the coordinates of their vertices: place and size them with an :class:`~matplotlib.transforms.Affine2D`, or with the position and ``size`` of the ``TextPath``.

.. plot::
   :include-source:

   import matplotlib.pyplot as plt
   from matplotlib.font_manager import FontProperties
   from matplotlib.markers import MarkerStyle
   from matplotlib.textpath import TextPath
   from matplotlib.transforms import Affine2D

   import aquarelle

   plt.style.use(aquarelle.paper_style())
   star = MarkerStyle("*").get_path().transformed(Affine2D().scale(1.2))
   bold = FontProperties(family="DejaVu Sans", weight="bold")
   word = TextPath((1.6, -0.45), "Stars", size=1.3, prop=bold)

   calm = {"wobble": 0.1, "wobble_size": 0.625}

   fig, ax = plt.subplots(figsize=(6, 2.2), layout="compressed")
   aquarelle.fill(ax, aquarelle.shape_from_path(star), color="#D9B25A", opacity=0.7, seed=3, **calm)
   aquarelle.fill(ax, aquarelle.shape_from_path(word), color="#4E9DB5", opacity=0.8, seed=3, **calm)
   ax.set_aspect("equal")
   ax.set_axis_off()

Small ``wobble`` and ``wobble_size`` keep the edges of the letters and the points of the star clean. The shapes are in data coordinates, so they change size with the axes' limits. Set an equal aspect to keep their proportions.

Paint a patch
-------------

Place a patch's path with its ``get_patch_transform()``. A :class:`~matplotlib.patches.Wedge` with ``width`` is a section of a ring:

.. plot::
   :include-source:
   :scale: 50
   :align: center

   import matplotlib.pyplot as plt
   from matplotlib.patches import Wedge

   import aquarelle

   plt.style.use(aquarelle.paper_style())
   wedges = [Wedge((0, 0), 1, a, a + 110, width=0.25) for a in (0, 120, 240)]
   shapes = [
       aquarelle.shape_from_path(w.get_patch_transform().transform_path(w.get_path()))
       for w in wedges
   ]

   fig, ax = plt.subplots(figsize=(3, 3), layout="compressed")
   aquarelle.fill(
       ax, shapes, color=["#B9794F", "#4E9DB5", "#D9B25A"], wobble=0.1, wobble_size=0.625, seed=4
   )
   ax.set_aspect("equal")
   ax.set_axis_off()

Areas where the path's outlines overlap are filled, as Matplotlib fills them: a point is inside where the outlines wind round it a number of times other than zero.
