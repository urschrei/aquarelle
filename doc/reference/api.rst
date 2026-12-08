API
===

Every length, such as ``width``, ``size``, ``wobble`` or ``grain_size``, is in millimetres on the page, not in points or data units: see :doc:`../explanation/page`.

Each layer's ``set_`` methods change the arguments it was made with, and its ``get_`` methods read them back: see :doc:`../how-to/change-layers`.

Fills, brush strokes and dots are also Matplotlib's :class:`~matplotlib.cm.ScalarMappable`: with an ``array`` of values, they take their colours from its ``cmap``, ``norm`` and ``clim``, and ``fig.colorbar()`` takes them.

Paint and washes
----------------

.. autofunction:: aquarelle.fill

.. autofunction:: aquarelle.wash

.. autoclass:: aquarelle.Paint
   :members: set_shapes, get_shapes, set_color, get_color, set_array, get_array, set_opacity,
      get_opacity, set_merge, get_merge, set_blend, get_blend, set_pooling,
      get_pooling, set_pooling_size, get_pooling_size, set_rim, get_rim,
      set_rim_width, get_rim_width, set_wobble, get_wobble, set_wobble_size,
      get_wobble_size, set_granulation, get_granulation, set_grain_size,
      get_grain_size, set_monochrome, get_monochrome, set_dpi, get_dpi,
      set_max_cells, get_max_cells, set_seed, get_seed

.. autoclass:: aquarelle.Wash
   :members: set_shapes, get_shapes, set_color, get_color, set_opacity,
      get_opacity, set_width, get_width, set_direction, get_direction, set_mask,
      get_mask, set_mask_tolerance, get_mask_tolerance, set_monochrome,
      get_monochrome, set_fade, get_fade, set_roughness, get_roughness,
      set_reach_size, get_reach_size, set_granulation, get_granulation,
      set_grain_size, get_grain_size, set_dpi, get_dpi, set_max_cells,
      get_max_cells, set_seed, get_seed

Brush strokes
-------------

.. autofunction:: aquarelle.brush

.. autoclass:: aquarelle.Brush
   :members: set_lines, get_lines, set_color, get_color, set_array, get_array, set_opacity,
      get_opacity, set_width, get_width, set_width_variation,
      get_width_variation, set_variation_size, get_variation_size, set_taper,
      get_taper, set_pigment_variation, get_pigment_variation, set_dry_brush,
      get_dry_brush, set_monochrome, get_monochrome, set_rim, get_rim,
      set_rim_width, get_rim_width, set_wobble, get_wobble, set_wobble_size,
      get_wobble_size, set_granulation, get_granulation, set_grain_size,
      get_grain_size, set_dpi, get_dpi, set_max_cells, get_max_cells, set_seed,
      get_seed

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
   :members: levels, extend, cmap, norm, legend_elements, set_color, get_color,
      set_opacity, get_opacity, set_merge, get_merge, set_blend, get_blend,
      set_pooling, get_pooling, set_pooling_size, get_pooling_size, set_rim,
      get_rim, set_rim_width, get_rim_width, set_wobble, get_wobble,
      set_wobble_size, get_wobble_size, set_granulation, get_granulation,
      set_grain_size, get_grain_size, set_monochrome, get_monochrome, set_dpi,
      get_dpi, set_max_cells, get_max_cells, set_seed, get_seed

.. autofunction:: aquarelle.hist

.. autofunction:: aquarelle.density

.. autofunction:: aquarelle.line

.. autofunction:: aquarelle.scatter

.. autofunction:: aquarelle.smooth

.. autoclass:: aquarelle.Dots
   :members: set_offsets, get_offsets, set_color, get_color, set_array, get_array, set_opacity,
      get_opacity, set_size, get_size, set_merge, get_merge, set_blend, get_blend,
      set_pooling, get_pooling, set_pooling_size, get_pooling_size, set_rim,
      get_rim, set_rim_width, get_rim_width, set_wobble, get_wobble,
      set_wobble_size, get_wobble_size, set_granulation, get_granulation,
      set_grain_size, get_grain_size, set_monochrome, get_monochrome, set_dpi,
      get_dpi, set_max_cells, get_max_cells, set_seed, get_seed

.. autoclass:: aquarelle.Smooth
   :members: set_line, get_line, set_band, get_band, set_color, get_color,
      set_opacity, get_opacity, set_width, get_width, set_band_color,
      get_band_color, set_band_opacity, get_band_opacity, set_key_band,
      get_key_band, set_blend, get_blend,
      set_pooling, get_pooling, set_pooling_size, get_pooling_size, set_rim,
      get_rim, set_rim_width, get_rim_width, set_wobble, get_wobble,
      set_wobble_size, get_wobble_size, set_granulation, get_granulation,
      set_grain_size, get_grain_size, set_monochrome, get_monochrome, set_dpi,
      get_dpi, set_max_cells, get_max_cells, set_seed, get_seed

Hachures
--------

.. autofunction:: aquarelle.hachure

.. autoclass:: aquarelle.Hachure
   :members: set_elevation, get_elevation, set_color, get_color, set_opacity,
      get_opacity, set_crs, get_crs, set_linewidth, get_linewidth,
      set_separation, get_separation, set_min_slope, get_min_slope,
      set_steep_slope, get_steep_slope, set_exaggeration, get_exaggeration,
      set_light, get_light, set_light_strength, get_light_strength, set_mask,
      get_mask, set_clip, get_clip, set_smoothing, get_smoothing,
      set_min_length, get_min_length, set_monochrome, get_monochrome, set_seed,
      get_seed

.. autoclass:: aquarelle.Elevation
   :members: from_xarray

Paper
-----

.. autofunction:: aquarelle.paper_style

.. autofunction:: aquarelle.add_paper

.. autoclass:: aquarelle.Paper
   :members: set_color, get_color, set_texture, get_texture, set_grain_size,
      get_grain_size, set_dpi, get_dpi, set_seed, get_seed

Limits
------

.. autofunction:: aquarelle.relim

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
