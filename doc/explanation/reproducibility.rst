Seeds and reproducibility
=========================

Every layer takes a ``seed``. The same seed gives the same noise, and so all but the same paint, here and in ggwatercolor.

How R draws its noise
---------------------

ggwatercolor computes paint inside ``withr::with_seed(seed, ...)``. That call resets R's random number generator with ``set.seed(seed)``. Each noise field then comes from the R package ambient, which draws its own seed from R's generator with ``sample(.Machine$integer.max, 1)`` and passes it to FastNoise. FastNoise shuffles a permutation table with C++'s ``std::mt19937_64`` and computes simplex noise from it.

aquarelle reproduces each step:

* R's default generator: Mersenne-Twister, with the scrambling that ``set.seed()`` applies, ``unif_rand()``, ``runif()``, and the rejection sampling that ``sample()`` has used since R 3.6.0
* ``std::mt19937_64``
* FastNoise's simplex noise and fractal Brownian motion

Fills draw their noise in the same order as ggwatercolor, so the draws line up.

Exact and close
---------------

The noise is exact: a seed gives the same draws and the same noise fields as in R. Everything built on the noise is close to R's, because aquarelle uses established libraries where ggwatercolor calls R and GDAL:

* A cell is inside a shape when its centre lies inside it. The result is the same as ``shapely.contains_xy()`` for every cell. ``terra::rasterize()`` uses GDAL's rule, which differs only for a centre that lies exactly on an edge
* Distances to a shape are exact. ``terra::distance()`` uses GDAL's proximity algorithm, which overestimates some distances by up to about a quarter of a cell, so a wash can reach a fraction of a cell further in R

Hachures are traced as ggwatercolor traces them: from the same heights, a seed gives the same lines, point for point. The heights are resampled onto the page's grid with GDAL's bilinear kernel, as terra resamples them, and come close to terra's:

* Near the elevation's edges, and where Matplotlib's margins take the page past them, the averages differ from terra's by a fraction of the relief within a cell of the page
* Along an elevation one cell thick, GDAL picks the nearest height; aquarelle interpolates
* The ground under a millimetre of the page is measured on the WGS 84 ellipsoid. sf measures on a sphere, about 0.3% shorter across a parallel in Ireland. With ``exaggeration="auto"`` the difference cancels
* A cell of unknown height has no slope. In ggwatercolor it can take one from its neighbours, so a line can cross a gap one cell wide in a mask

Charts follow Matplotlib: where Matplotlib has a function of the same name, aquarelle's means the same, and its shapes come from Matplotlib; densities are seaborn's, computed by SciPy. Only the paint is ggwatercolor's. Some statistics can still be drawn as ggplot2 draws them:

* With ``bw_method="nrd0"`` (or ``"nrd"``), ``cut=0`` and ``gridsize=512``, :func:`~aquarelle.density` draws ggplot2's curve. The bandwidths are R's ``bw.nrd0()`` and ``bw.nrd()``. R bins the sample before it smooths it, so the densities agree to about a thousandth of the peak
* Straight lines and their bands match R's ``lm()`` and ``predict()``. Loess is R's own code, through scikit-misc, and matches R's ``loess()``
* Where loess warns, R carries on and computes a band from the warned fit; scikit-misc refuses, and aquarelle leaves the band out

How this is checked
-------------------

``scripts/r-fixtures.R`` runs ggwatercolor's own functions in R and saves their output. The tests check that the noise, grids and colours match R's, and that the opacities come close to R's. See :doc:`../how-to/regenerate-fixtures`.

Limits
------

* Seeds must be R integers: whole numbers between -2147483647 and 2147483647.
* ``seed=None`` picks a seed at random, as ggwatercolor does, but not from R's generator. Pass a seed to reproduce a figure.
* aquarelle refuses infinite or NaN parameters and coordinates. R accepts some of them, and then draws NaN or saturated opacities.
* Colour names are Matplotlib's. A few, such as ``"green"`` and ``"grey"``, name other colours in R, and R's numbered names, such as ``"steelblue3"``, are refused. Hex colours match.
* :class:`~aquarelle.Brush` drops paths with fewer than two points before numbering the strokes' seeds, as ggwatercolor's ``geom_path_watercolor()`` does.
* Hachures on a grid smaller than two lines' separation are empty; ggwatercolor stops with an error.
* Shapes that share a border share their edges by default, so the edges of neighbouring shapes differ from ggwatercolor's. ``shared_edges=False`` paints them as ggwatercolor does. A shape with no other shape near it paints as in ggwatercolor either way.
* An outward wash runs on under its own shapes for ``tuck``, 0.3 mm by default. ``tuck=0`` stops it at their edges, as ggwatercolor does.
* Matching noise does not make the images identical. Matplotlib and R's graphics devices resample and composite images differently. ggwatercolor draws its grids with ``interpolate = TRUE``. A grid starts ``wobble`` plus 1 mm before the panel, 16.5 cells at the default ``wobble`` and 300 dpi, so its cells fall half a pixel from the device's, and each pixel blends about four cells: the grain ggwatercolor draws is about half as rough as the grid it computes. aquarelle draws each cell on one pixel. On macOS, R's Quartz device also darkens paint, by about 0.05 in opacity at an opacity of 0.5; its Cairo device does not.
* Shapes on a Cartopy map are reprojected by Cartopy, as Matplotlib's paths are: they are cut at the edge of the map, and their edges bend with the projection. ggplot2's ``coord_sf()`` moves each vertex on its own, so a long edge stays straight in ggwatercolor.
