Seeds and reproducibility
=========================

Every layer takes a ``seed``. The same seed gives the same noise, and so all but the same paint, here and in ggwatercolor.

How R draws its noise
---------------------

ggwatercolor computes paint inside ``withr::with_seed(seed, ...)``. That call resets R's random number generator with ``set.seed(seed)``. Each noise field then comes from the R package ambient, which draws its own seed from R's generator with ``sample(.Machine$integer.max, 1)`` and passes it to FastNoise. FastNoise shuffles a permutation table with C++'s ``std::mt19937_64`` and computes simplex noise from it.

aquarelle reproduces each step:

* R's default generator: Mersenne-Twister, with the scrambling that ``set.seed()`` applies, ``unif_rand()``, ``runif()``, and the rejection sampling that ``sample()`` has used since R 3.6.0
* ``std::mt19937_64``
* FastNoise's simplex noise and fractal Brownian motion, in double precision

These live in Rust, in ``crates/core``. Fills draw their noise in the same order as ggwatercolor, so the draws line up.

Exact and close
--------------------------------

The noise is exact: a seed gives the same draws and the same noise fields as in R. Everything built on the noise is close to R's, not identical, because aquarelle uses established libraries where ggwatercolor calls R and GDAL:

* A cell is inside a shape when its centre lies inside it. Each row of cells is filled between the shape's edges, and shapely (GEOS) decides every centre on or within rounding error of an edge, so the result is the same as ``shapely.contains_xy()`` for every cell. ``terra::rasterize()`` uses GDAL's rule, which differs only for a centre that lies exactly on an edge
* SciPy measures distances to a shape exactly. ``terra::distance()`` uses GDAL's proximity algorithm, which overestimates some distances by up to about a quarter of a cell, so a wash can reach a fraction of a cell further in R
* NumPy computes opacities, and plain double arithmetic sums lengths along a brush stroke, where R sums in a long double

Brush strokes keep R's spline, which is Forsythe, Malcolm and Moler's algorithm, with R's order of arithmetic.

Hachures are traced as ggwatercolor traces them: from the same heights, a seed gives the same lines, point for point. The heights on the page's grid come close to terra's:

* Heights are resampled with GDAL's bilinear kernel: it widens when the page's cells are larger than the elevation's, unknown cells drop out of the weights, and a point in an unknown cell is unknown. terra returns single-precision heights, so where the grids agree lines can move by a few millionths of a cell
* The kernel widens by the ratio of the cells' sizes. GDAL takes that ratio from the block of the elevation it reads, cut off at the elevation's edges, and keeps the narrow kernel until the page's cells are 5% larger. So where the page reaches past the elevation, as Matplotlib's margins make it, or a cell lies within the kernel's reach of its edge, the averages differ: by a fraction of the relief within a cell of the page
* Along an elevation one cell thick, GDAL picks the nearest height; aquarelle interpolates
* The ground under a millimetre of the page is measured on the WGS 84 ellipsoid. sf measures on a sphere, about 0.3% shorter across a parallel in Ireland. With ``exaggeration="auto"`` the difference cancels
* A cell of unknown height has no slope. In ggwatercolor it can take one from its neighbours, so a line can cross a gap one cell wide in a mask

The statistics of charts are computed as ggplot2 computes them, with these differences:

* Bandwidths are R's ``bw.nrd0()`` and ``bw.nrd()``, and the density is R's ``density()``: the sample binned onto a grid and convolved with the kernel by FFT, on the grid R uses from 4.4. With ``old_coords=True`` (:func:`~aquarelle.density`'s, as R's ``old.coords = TRUE``), the grid of R 4.3 and before, it matches R 4.3 to rounding; the two grids differ by about a thousandth of the peak
* Straight lines and their bands match R's ``lm()`` and ``predict()`` to rounding. Loess is R's own Fortran, through scikit-misc, and matches as closely
* ggplot2 fits a generalised additive model to 1000 points or more; aquarelle fits loess unless asked for ``method="lm"``
* A bar's width follows ggplot2 4's ``resolution()``, which ignores gaps under about 1.5e-8, so bars that close overlap, as they do in R
* Bars and areas stack as ``position_stack()`` stacks them, and areas are aligned as ``stat_align()`` aligns them; both match ggplot2's ``layer_data()`` to rounding
* Where loess warns, R carries on and computes a band from the warned fit; scikit-misc refuses, and aquarelle leaves the band out

How this is checked
-------------------

``scripts/r-fixtures.R`` runs ggwatercolor's own functions in R and saves their output. The tests compare noise, grids and colours exactly. Opacities must be within one 8-bit level of R's in all but 0.5% of cells, and within 0.15 everywhere; that bound comes from terra's distance error, which moves a soft edge by half as much. In practice fewer than 0.1% of cells differ by more than one level. See :doc:`../how-to/regenerate-fixtures`.

Limits
------

* Seeds must be R integers: whole numbers between -2147483647 and 2147483647.
* ``seed=None`` picks a seed at random, as ggwatercolor does, but not from R's generator. Pass a seed to reproduce a figure.
* aquarelle refuses infinite or NaN parameters and coordinates. R accepts some of them, and then draws NaN or saturated opacities.
* Colour names are Matplotlib's. A few, such as ``"green"`` and ``"grey"``, name other colours in R, and R's numbered names, such as ``"steelblue3"``, are refused. Hex colours match.
* :class:`~aquarelle.Brush` drops paths with fewer than two points before numbering the strokes' seeds, as ggwatercolor's ``geom_path_watercolor()`` does.
* Hachures on a grid smaller than two lines' separation are empty; ggwatercolor stops with an error.
* Matching noise does not make the images identical. Matplotlib and R's graphics devices resample and composite images differently.
