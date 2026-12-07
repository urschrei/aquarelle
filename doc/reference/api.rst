API
===

Paint and washes
----------------

.. autofunction:: aquarelle.fill

.. autofunction:: aquarelle.wash

.. autoclass:: aquarelle.Paint

.. autoclass:: aquarelle.Wash

Brush strokes
-------------

.. autofunction:: aquarelle.brush

.. autoclass:: aquarelle.Brush

Charts
------

Each chart function takes the axes first, then positions as arrays, Series or column names of ``data``.

.. autofunction:: aquarelle.bar

.. autofunction:: aquarelle.barh

.. autofunction:: aquarelle.fill_between

.. autofunction:: aquarelle.fill_betweenx

.. autofunction:: aquarelle.stackplot

.. autofunction:: aquarelle.contourf

.. autoclass:: aquarelle.ContourPaint
   :members: levels, extend, cmap, norm, legend_elements

.. autofunction:: aquarelle.hist

.. autofunction:: aquarelle.density

.. autofunction:: aquarelle.line

.. autofunction:: aquarelle.scatter

.. autofunction:: aquarelle.smooth

.. autoclass:: aquarelle.Dots

.. autoclass:: aquarelle.Smooth

Hachures
--------

.. autofunction:: aquarelle.hachure

.. autoclass:: aquarelle.Hachure

.. autoclass:: aquarelle.Elevation
   :members: from_xarray

Paper
-----

.. autofunction:: aquarelle.paper_style

.. autofunction:: aquarelle.add_paper

.. autoclass:: aquarelle.Paper

Example data
------------

.. automodule:: aquarelle.datasets
   :members:

Warnings
--------

.. autoexception:: aquarelle.ResolutionWarning

.. autoexception:: aquarelle.LoessWarning
