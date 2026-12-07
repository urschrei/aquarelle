Seeds and reproducibility
=========================

Every layer takes a ``seed``. The same seed gives the same paint, here and in ggwatercolor.

How R draws its noise
---------------------

ggwatercolor computes paint inside ``withr::with_seed(seed, ...)``. That call resets R's random number generator with ``set.seed(seed)``. Each noise field then comes from the R package ambient, which draws its own seed from R's generator with ``sample(.Machine$integer.max, 1)`` and passes it to FastNoise. FastNoise shuffles a permutation table with C++'s ``std::mt19937_64`` and computes simplex noise from it.

aquarelle reproduces each step:

* R's default generator: Mersenne-Twister, with the scrambling that ``set.seed()`` applies, ``unif_rand()``, ``runif()``, and the rejection sampling that ``sample()`` has used since R 3.6.0
* ``std::mt19937_64``
* FastNoise's simplex noise and fractal Brownian motion, in double precision

These live in Rust, in ``crates/core``. Fills draw their noise in the same order as ggwatercolor, so the draws line up.

Shapes and distances
--------------------

Paint is computed on a grid of cells. ggwatercolor marks the cells of a shape with ``terra::rasterize()`` and measures distances to it with ``terra::distance()``. Both call GDAL. aquarelle ports the two GDAL algorithms to Rust, so it needs neither terra nor GDAL:

* rasterisation marks a cell when its centre lies inside the shape. Each polygon, including each polygon of a multipolygon, is filled on its own, by the even-odd rule across its rings. As GDAL does, every ring is first turned clockwise, which decides the cells along an edge that lies exactly on a row of cell centres
* GDAL's proximity algorithm sweeps the grid twice and offers each cell the nearest shape cells found for its neighbours. It is not an exact Euclidean distance: a few cells come out a fraction of a cell further away. aquarelle keeps that, so washes reach exactly as far as in R

Opacities follow R's order of arithmetic and use the C library's ``exp()`` and ``pow()``, as R does.

How this is checked
-------------------

``scripts/r-fixtures.R`` runs ggwatercolor's own functions in R and saves their output. The test suite compares aquarelle against those outputs exactly, not within a tolerance. See :doc:`../how-to/regenerate-fixtures`.

Limits
------

* Seeds must be R integers: whole numbers between -2147483647 and 2147483647.
* ``seed=None`` picks a seed at random, as ggwatercolor does, but not from R's generator. Pass a seed to reproduce a figure.
* Opacities match R's exactly where both use the same C library: glibc on Linux. Elsewhere they may differ in the last bit.
* Grid sizes and brush strokes match R on x86-64, where R adds and multiplies in an 80-bit long double. aquarelle gives those results on every processor; R on other processors can differ in rare cases.
* GDAL rasterises in strips when its block cache is smaller than the grid. R's results can then differ in cells whose centres lie within rounding of an edge.
* aquarelle refuses infinite or NaN parameters and coordinates. R accepts some of them, and then draws NaN or saturated opacities.
* Colour names are Matplotlib's. A few, such as ``"green"`` and ``"grey"``, name other colours in R, and R's numbered names, such as ``"steelblue3"``, are refused. Hex colours match.
* :class:`~aquarelle.Brush` drops paths with fewer than two points before numbering the strokes' seeds, as ggwatercolor's ``geom_path_watercolor()`` does.
* Matching noise does not make the images identical. Matplotlib and R's graphics devices resample and composite images differently.
