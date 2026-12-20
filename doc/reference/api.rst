API
===

Every length, such as ``width``, ``size``, ``wobble`` or ``grain_size``, is in millimetres on the page, not in points or data units: see :doc:`../explanation/page`.

Each layer's ``set_`` methods change the arguments it was made with, and its ``get_`` methods read them back: see :doc:`../how-to/change-layers`.

Fills, brush strokes and dots are also Matplotlib's :class:`~matplotlib.cm.ScalarMappable`: with an ``array`` of values, they take their colours from the colormap given, which ``get_cmap()`` returns, and from ``norm`` and ``clim``. ``fig.colorbar()`` takes them, and shows the colours at the layer's typical opacity, the median of ``opacity``: the ``cmap`` attribute is that colormap.

Painted layers and :class:`~aquarelle.Paper` take ``antialiased``, ``True`` by default, with ``set_antialiased()`` and ``get_antialiased()``: drawn at a lower resolution than their ``dpi``, as on screen, each pixel is the mean of the cells it covers. ``antialiased=False`` gives the cells to Matplotlib as they are. See :doc:`../how-to/paint-settings` for an example, and :doc:`../explanation/page`.

Paint and washes
----------------

.. autofunction:: aquarelle.fill

.. autofunction:: aquarelle.wash

.. autofunction:: aquarelle.shape_from_path

.. autosettable:: aquarelle.Paint
   :members: cmap, ..., set_array, get_array

.. autosettable:: aquarelle.Wash

Brush strokes
-------------

.. autofunction:: aquarelle.brush

.. autosettable:: aquarelle.Brush
   :members: cmap, ..., set_array, get_array

Text
----

.. autofunction:: aquarelle.text

.. autosettable:: aquarelle.Lettering
   :members: cmap, set_offsets, get_offsets, ..., set_array, get_array

Charts
------

Each chart function takes the axes first, then positions as arrays, Series or column names of ``data``.

.. autofunction:: aquarelle.bar

.. autofunction:: aquarelle.barh

.. autofunction:: aquarelle.fill_between

.. autofunction:: aquarelle.fill_betweenx

.. autofunction:: aquarelle.stackplot

.. autofunction:: aquarelle.pie

.. autofunction:: aquarelle.contourf

.. autosettable:: aquarelle.ContourPaint
   :members: levels, extend, cmap, norm, legend_elements, ...

.. autofunction:: aquarelle.pcolormesh

.. autosettable:: aquarelle.MeshPaint
   :members: cmap, ..., set_array, get_array

.. autofunction:: aquarelle.hist

.. autofunction:: aquarelle.density

.. autofunction:: aquarelle.line

.. autofunction:: aquarelle.scatter

.. autofunction:: aquarelle.smooth

.. autosettable:: aquarelle.Dots
   :members: cmap, set_offsets, get_offsets, ..., set_array, get_array

.. autosettable:: aquarelle.Smooth

Densities of points
-------------------

.. autofunction:: aquarelle.point_density

.. autosettable:: aquarelle.DensityPaint
   :members: cmap, norm, ...

Hachures
--------

.. autofunction:: aquarelle.hachure

.. autosettable:: aquarelle.Hachure

.. autoclass:: aquarelle.Elevation
   :members: from_xarray

Paper
-----

.. autofunction:: aquarelle.paper_style

.. autofunction:: aquarelle.add_paper

.. autosettable:: aquarelle.Paper

Limits
------

.. autofunction:: aquarelle.relim

Threads
-------

.. autofunction:: aquarelle.set_threads

Example data
------------

.. automodule:: aquarelle.datasets
   :members:

Types
-----

.. automodule:: aquarelle.typing

.. autodata:: aquarelle.typing.Values
   :no-value:

.. autodata:: aquarelle.typing.Data
   :no-value:

.. autodata:: aquarelle.typing.Shapes
   :no-value:

.. autoclass:: aquarelle.typing.Geometries()

.. autodata:: aquarelle.typing.Lines
   :no-value:

.. autodata:: aquarelle.typing.Colors
   :no-value:

.. autodata:: aquarelle.typing.Opacities
   :no-value:

.. autodata:: aquarelle.typing.Colormapping
   :no-value:

.. autodata:: aquarelle.typing.Norming
   :no-value:

.. autodata:: aquarelle.typing.Blend
   :no-value:

.. autodata:: aquarelle.typing.Dpi
   :no-value:

.. autodata:: aquarelle.typing.Orientation
   :no-value:

.. autodata:: aquarelle.typing.CRSLike
   :no-value:

.. autoclass:: aquarelle.typing.DataArrayLike()

Warnings
--------

.. autoexception:: aquarelle.ResolutionWarning

.. autoexception:: aquarelle.LoessWarning
