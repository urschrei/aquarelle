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
* Distances to a shape are exact: aquarelle computes them in Rust, to the bit as SciPy's ``distance_transform_edt()`` does. ``terra::distance()`` uses GDAL's proximity algorithm, which overestimates some distances by up to about a quarter of a cell, so a wash can reach a fraction of a cell further in R
* NumPy computes opacities, and plain double arithmetic sums lengths along a brush stroke, where R sums in a long double

Brush strokes keep R's spline, which is Forsythe, Malcolm and Moler's algorithm, with R's order of arithmetic.

Hachures are traced as ggwatercolor traces them: from the same heights, a seed gives the same lines, point for point. The heights on the page's grid come close to terra's:

* Heights are resampled with GDAL's bilinear kernel: it widens when the page's cells are larger than the elevation's, unknown cells drop out of the weights, and a point in an unknown cell is unknown. terra returns single-precision heights, so where the grids agree lines can move by a few millionths of a cell
* The kernel widens by the ratio of the cells' sizes. GDAL takes that ratio from the block of the elevation it reads, cut off at the elevation's edges, and keeps the narrow kernel until the page's cells are 5% larger. So where the page reaches past the elevation, as Matplotlib's margins make it, or a cell lies within the kernel's reach of its edge, the averages differ: by a fraction of the relief within a cell of the page
* Along an elevation one cell thick, GDAL picks the nearest height; aquarelle interpolates
* The ground under a millimetre of the page is measured on the WGS 84 ellipsoid. sf measures on a sphere, about 0.3% shorter across a parallel in Ireland. With ``exaggeration="auto"`` the difference cancels
* A cell of unknown height has no slope. In ggwatercolor it can take one from its neighbours, so a line can cross a gap one cell wide in a mask

Charts are Matplotlib's, not ggplot2's: where Matplotlib has a function of the same name, aquarelle's means the same, and its shapes come from Matplotlib; densities are seaborn's, computed by SciPy. Only the paint is ggwatercolor's. Some statistics can still be drawn as ggplot2 draws them:

* With ``bw_method="nrd0"`` (or ``"nrd"``), ``cut=0`` and ``gridsize=512``, :func:`~aquarelle.density` draws ggplot2's curve. The bandwidths are R's ``bw.nrd0()`` and ``bw.nrd()`` to rounding. R bins the sample before it smooths it, and SciPy does not, so the densities agree to about a thousandth of the peak
* Straight lines and their bands match R's ``lm()`` and ``predict()`` to rounding. Loess is R's own Fortran, through scikit-misc, and matches as closely
* Where loess warns, R carries on and computes a band from the warned fit; scikit-misc refuses, and aquarelle leaves the band out

How layers are drawn
--------------------

An artist's layers are laid over one another, in order, before Matplotlib resamples them to the figure's pixels: each cell's colour and opacity are computed in double precision and rounded to bytes once. In aquarelle 0.1.0 each layer was resampled on its own, and Matplotlib laid the results over one another. The opacities on the grid are the same either way; only the drawn figure differs, where layers overlap. The figures below are for ``antialiased=False``: by default, where the figure is drawn at a lower resolution than the grid, aquarelle averages the cells into its pixels before Matplotlib draws them (see :doc:`page`).

* Where the grid is finer than the figure's pixels, as at the default 300 cells to the inch on a 100 dpi screen, a pixel moves by less than a tenth of an 8-bit level on average. At least 98% of pixels move by at most one level, and 99.8% by at most eight. A few pixels on the edges of overlapping marks move further: up to about 60 levels where many marks overlap at one point, as in a scatter plot of coincident points
* Where the grid is coarser than the pixels, so Matplotlib smooths it, differences are a little larger: in a dense scatter plot at 72 cells to the inch on a 100 dpi screen, about 95% of pixels move by at most one level, 99% by at most eight, and a few by up to about 100
* Where the grid has exactly one cell to a pixel, as when ``dpi`` is the figure's, Matplotlib copies an image cell for pixel, but rounding in a layer's own placement could tip it into blending neighbouring cells instead. Layers laid over one another are drawn as one image, all cell for pixel, so single pixels on edges can differ by up to about 200 levels from 0.1.0
* An artist's own ``alpha``, set with ``set_alpha()``, fades the image laid from its layers, not each layer on its own, so where layers overlap the paint is lighter than in 0.1.0. A layer's own opacity, such as ``fill(..., opacity=0.5)`` (``alpha`` before 0.3), is unchanged
* Clear cells take the colour of the layer covering them whose centre is nearest, as each layer's own clear cells had its colour, so that a resampler which does not weight colour by opacity does not darken the edges of paint. Paint with ``blend="multiply"`` does the same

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
* Shapes that share a border share their edges by default, so the edges of neighbouring shapes differ from ggwatercolor's. ``shared_edges=False`` paints them as ggwatercolor does. A shape with no other shape near it paints as in ggwatercolor either way.
* An outward wash runs on under its own shapes for ``tuck``, 0.3 mm by default. ``tuck=0`` stops it at their edges, as ggwatercolor does.
* Matching noise does not make the images identical. Matplotlib and R's graphics devices resample and composite images differently. ggwatercolor draws its grids with ``interpolate = TRUE``. A grid starts ``wobble`` plus 1 mm before the panel, 16.5 cells at the default ``wobble`` and 300 dpi, so its cells fall half a pixel from the device's, and each pixel blends about four cells: the grain ggwatercolor draws is about half as rough as the grid it computes. aquarelle draws each cell on one pixel. On macOS, R's Quartz device also darkens paint, by about 0.05 in opacity at an opacity of 0.5; its Cairo device does not.
* Shapes on a Cartopy map are reprojected by Cartopy, as Matplotlib's paths are: they are cut at the edge of the map, and their edges bend with the projection. ggplot2's ``coord_sf()`` moves each vertex on its own, so a long edge stays straight in ggwatercolor.
