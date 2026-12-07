# Property-test ledger

Failures seen while writing the Hegel suites, and what became of each.

1. `fbm_is_bounded` (seed 0, 11 octaves, lacunarity 4, y = -1500): integer
   overflow in `fast_floor`. Coordinates beyond the `i32` range are undefined
   behaviour in FastNoise's C++. Fixed: `trunc_int` gives `i32::MIN` there, as
   x86-64 does, and arithmetic wraps. Finding in the code.
2. `test_normalise_keeps_signs` (x = [1.1e-308, 4.5e15]): the tiny value
   underflows to 0 after division by the peak. ggwatercolor's
   `normalise_noise()` divides the same way, and nothing promises signs.
   Bug in the test. Replaced by "never flips a sign" and an exact
   `x / peak` oracle.

## Adversarial review (separate agent, contract only)

The reviewer compared outputs with R 4.3 and ambient across fuzzed seeds,
coordinates, frequencies and fractal settings: no numeric mismatch. Its
findings, and what became of each:

3. `simplex_grid(2**60, 0, ...)` crashed Python (segfault). Fixed: rows and
   cols are capped at R's limit, 2147483647, and allocation is fallible
   (`MemoryError`).
4. `grain_field(r, (0, n), size <= 1)` had shape `(0, n)`; R's is `(0, 0)`.
   Fixed.
5. `gen_simplex` did not repeat a length-1 `x` or `y`, treat a missing `y` as
   0, or truncate a fractional seed, as ambient does. Fixed.
6. `unit_seed` differs from R for seeds above 2^53, where R's double
   arithmetic rounds. Out of domain: seeds must be R integers (documented in
   doc/explanation/reproducibility.rst). Parity is pinned for edge seeds.
7. `simplex_grid` is stricter than ambient (octaves 1 to 256, finite
   lacunarity and gain). Intended; now documented in the binding.
8. `reach_field`/`grain_field` with size 0 or NaN failed with Python errors
   unlike R's. Fixed: both raise `ValueError`, as R errors.

Also added from the review: parity at `sample()`'s code-path edges (powers
of two, 1e7, 2^31 - 1), `unit_seed` at edge seeds, and `gen_simplex` at -0,
negative whole numbers, values beyond the int range, NaN and Inf.

## Paint and wash

9. Parity, `distance_out`: `scipy.ndimage.distance_transform_edt` differed
   from `terra::distance()` by up to 3 - 2√2 cells. terra measures planar
   rasters with GDAL's `GDALComputeProximity()`, a two-sweep propagation of
   neighbours' nearest targets stored as `f32`, not an exact transform.
   Fixed: the algorithm is ported to Rust (`raster::proximity`); outputs
   now match bit for bit. Its error against the exact distance reaches at
   least 0.27 cells on random masks; Hegel pins that every value is some
   target's `f32` distance and never below the exact one.
10. Parity, `paint_alpha_1` and `wash_*`: last-bit differences in 28 to 861
   cells. NumPy's vectorised `exp` and `power` are not glibc's (they differ
   on about 5% of inputs). Fixed: the pointwise kernels are in Rust, which
   calls the platform's `exp()` and `pow()`, in R's order of operations and
   with R's `^` special cases. Parity tests that depend on libm run on Linux
   only.
11. `proximity` docstring claimed an error of at most 0.18 cells (the
   fixture's worst case). A random search found 0.27. The claim is removed.
12. `rasterise_fills_cells_whose_centres_are_inside` (triangle (0, 0),
   (0, 1), (11 - 1 ulp, 11)): cell (0, 0) filled although its centre lies
   right of the crossing at 0.49999999999999994. GDAL fills from
   `floor(x + 0.5)`, and that sum rounds to 1. terra does the same, so the
   code is right. Bug in the test: the oracle now counts crossings by
   GDAL's rounded cell.

### Second adversarial review

13. Rasterisation, ring direction: GDAL's `GDALCollectRingsFromGeometry()`
   turns every ring, holes included, clockwise by
   `OGRLineString::isClockwise()` before filling. Its horizontal-edge rule
   depends on direction, so a counter-clockwise `shapely.box` lost a row of
   cells along an edge on a centre line. Fixed: `raster::is_clockwise` ports
   GDAL's test (lowest-rightmost turn, 1e-5 tolerance, shoelace fallback)
   and `to_pixels` turns rings before mapping them.
14. Rasterisation, multipolygons: GDAL fills each polygon of a multipolygon
   on its own, so overlapping parts are filled in their overlap; aquarelle
   filled all rings of a feature by even-odd, leaving the overlap empty.
   Fixed: rings are grouped by polygon.
15. Rasterisation, int casts: GDAL casts the first and last rows and each
   crossing to C `int`, which on x86-64 gives `i32::MIN` beyond its range.
   A shape reaching beyond 2^31 cells fills nothing, or only the first
   column, in R. Fixed: emulated, and pinned by unit tests checked in R.
   300 R-generated shapes with vertices on cell edges and centre lines are
   now fixtures; the old code failed about a third of such cases.
16. `capped_dpi`: R's `prod()` multiplies in an 80-bit long double, then
   rounds to double; `a * b` differed in about half the cases where those
   roundings disagree. Fixed: the product is rounded through 64 bits
   exactly; 200 such cases are fixtures. This matches R on x86-64, where
   long double has a 64-bit significand.
17. `window_frame` raised `OverflowError` on infinite bounds; R clamps them
   to the frame. Fixed: computed in floats, as R does.
18. `paint_units`: R keys units by `paste(fill, alpha)`, which writes alpha
   to 15 significant digits, so alphas that differ beyond that are painted
   together. Fixed. `by` other than "feature" or "fill" falls through to
   grouping by fill in R; aquarelle raises `ValueError`. Intended.
19. `r_bytes` cast NaN and out-of-range values silently; R's `rgb()` errors.
   Fixed: `ValueError`.
20. NaN coordinates: sf refuses them; aquarelle passed them to the
   rasteriser. Fixed: `ValueError`.
21. Infinite parameters (for example `granulation=inf`): R accepts them and
   produces NaN or saturated opacities; aquarelle refuses any non-finite
   parameter. Intended, and documented.
22. Not emulated: GDAL rasterises in strips when its block cache is smaller
   than the grid, shifting coordinates per strip. Results can then differ
   in cells whose centres lie within rounding of an edge. Documented.

## Brush strokes

23. `spline_passes_through_its_knots`: `spline()` at the second knot, alone,
   was 1.1e-16 off its value. R's `spline_eval()` keeps the interval it
   found for the previous point and bisects again only when a point leaves
   it; a point at an interval's right end stays in that interval, and the
   cubic gives the knot's value only to rounding. The port matches R. Bug in
   the test: values at knots are exact except at the second.
24. `test_densified_points_are_evenly_spaced_unit_tangents` (path
   `[[5.9e-266, 0], [0.25, 0], [0, 0]]`): a tangent was not of unit length.
   When a step's square underflows, `densify_path()` divides by 1 (or by an
   imprecise root of a subnormal), as R does. Bug in the test: it now checks
   tangents whose squares are normal numbers.
25. Parity, R's numerics: `sum()`, `mean()`, `cumsum()` and `rowSums()` add in
   an 80-bit long double, and `approx()` and `spline()` average tied x with
   `mean()`. Plain double arithmetic differed from R's `rowSums()` in 97 of
   200 constructed near ties. Emulated, with NumPy's long double where it
   is x87 extended precision and exact rational arithmetic elsewhere;
   Hypothesis checks that the two agree.

### Adversarial review of the brush (separate agent, contract only)

The reviewer compared outputs with R 4.3 across about 22,500 fuzzed and
adversarial strokes, 60,700 cases of the numerics and 400 multi-stroke
images: no mismatch for inputs in range. Its findings:

26. Out of memory, the process aborted: the stroke field's per-cell copy,
   `runif()` and the spline allocated infallibly. Fixed: they reserve
   fallibly and raise `MemoryError`, and the field keeps its three arrays
   without a copy.
27. `long_double_product(1e200, 1e200)` raised `OverflowError`, from taking
   the sign of a Fraction through `float()`. Fixed: infinity, as in R.
28. The private `brush_alpha()` refuses settings outside `brush_settings()`'s
   ranges (for example `taper=-5`) and paths of three columns, which R's
   `brush_alpha()` accepts. Intended: the public settings are checked as R
   checks them.
29. `Brush` numbers seeds after dropping paths with fewer than two points;
   `brush_grob()` called directly numbers them before. Intended: it follows
   `geom_path_watercolor()`, which drops them first. Documented.
30. Colour names are Matplotlib's: `"green"`, `"grey"`, `"maroon"` and
   `"purple"` differ from R's, and 518 of R's 657 names are refused. Hex
   colours match. Intended for a Matplotlib API; documented.
31. `r_mean()` differs from R 4.3.3 when the double sum overflows (31 of
   10,000 cases), and `spline()` with no `xout` returns an empty array where
   R errors; `cumsum(-0)` gives -0 where R gives +0. Not reachable from the
   brush. Left: the long-double emulation goes in the next change, which
   relaxes parity for numerics to a tolerance.

## Relaxed parity

Noise stays exact; everything built on it is now checked against R within a
tolerance, using shapely, SciPy and NumPy in place of ports of R's and
GDAL's arithmetic. Superseded: the GDAL proximity port (9, 11), the libm
kernels (10), GDAL's rasterisation rules (12 to 15, 22), the long-double
product and sums (16, 25) and the long-double cases left open in 31.

32. Parity, distances: SciPy's exact distances differ from terra's by up to
   0.18 cells on the fixture shapes; opacities then differ by more than one
   8-bit level in under 0.1% of cells, and by at most 0.063. The tests allow
   0.5% and 0.15, the bound terra's error implies. `dry_cells` differs in 2
   of 49,082 cells, both at the tolerance's edge.
33. `test_stroke_field_finds_the_nearest_point_within_reach` (path
   `[[0, 1], [1, 1]]`, reach 0.5): cells exactly at reach were not reached.
   SciPy's `distance_upper_bound` is strict; R's test is `<=`. Fixed: the
   bound is the next float above reach.
34. Speed: `shapely.contains_xy` costs about 130 ns a cell centre with
   GEOS 3.14's prepared point locator, which shapely builds itself for a
   single geometry; aquarelle's own `prepare` call was redundant. Tested
   cell by cell, rasterising the map's 2.5 million cells took 0.28 s, where
   the GDAL-style scanline it replaced took 0.01 s. Fixed: a NumPy
   scanline fills each row between edge crossings, and GEOS decides every
   centre within rounding error of an edge, on a vertex or on a
   horizontal edge, so masks equal `contains_xy`'s. Clare rasterises in
   26 ms instead of 278 ms. A Hypothesis test snaps vertices to half-cell
   steps, so that centres fall on edges, vertices and horizontal edges;
   it fails if any of the three tie rules is removed.

## Hachures

35. Parity: `hachure_lines()` matches R point for point on five fixture
   surfaces (fractional separation and step, a plateau of tied heights,
   level ground, a step budget, rough ground with unknown cells), and from
   R's panel heights the drawn segments match to 1e-15 of the panel.
   Positions are exact because the trace uses only divisions, additions and
   floors that round the same in both; slopes go through `atan()` and agree
   to 1e-12.
36. `test_slope_field_points_downhill_at_a_slope` (a NaN cell between known
   ones): ggwatercolor's central differences skip the centre, so an unknown
   cell gets a slope, a seed can land there and a line can cross a one-cell
   gap in a mask or clip. Fixed: unknown cells have no slope. No R fixture
   changes.
37. `test_smoothing_averages_known_heights` (sigma 1e-308): `2 * sigma^2`
   underflows to 0 and R's weights are NaN, so the blur is NaN everywhere.
   Fixed: weights from `(d / sigma)^2`, which gives no blur.
38. Hypothesis found that slope fields and step lengths lose precision when
   a gradient's square is subnormal (heights near 1e-160), as in R and in
   the brush (24). The tests exclude those cells; the
   surface strategy rounds heights to the micrometre.
39. The artist's grid had 241 rows for a 60 mm panel: Matplotlib gives the
   height as 60.000000001 mm. Fixed: the ratio to the cell is rounded to 9
   decimals before `ceil`.
40. Parity, heights: plain bilinear sampling differed from terra by up to
   0.14 m where the page's cells were larger than the elevation's, and
   filled five points that terra leaves unknown. GDAL's warper widens the
   kernel by the ratio of cell sizes and resamples only where the cell under
   the point is known. Fixed: both rules; heights now match terra to 2e-5 m
   (single precision). With a wider kernel a plane is not reproduced
   exactly: GDAL samples the tent at whole cells, asymmetrically about the
   point. The property test for planes is limited to plain bilinear.
41. Parity, scale: R's `map_scale()` gives 99.676 m per mm where the
   ellipsoid gives 100.002: sf measures with s2 on a sphere. Kept the
   ellipsoid. With `exaggeration="auto"` the slopes, and so the lines, are
   the same.
42. Not emulated: R stops with "wrong sign in 'by'" when the grid is
   smaller than `separation`; here there are no seeds. Infinite heights,
   which make R stop on a NaN position, are refused.
43. Review: the artist passed its grid to the sampler flattened, so the
   kernel never widened and every height was picked, not averaged: on a DEM
   ten times finer than the page, heights differed from the widened kernel
   by up to 67 m. The parity fixture upsamples, so it missed this. Fixed:
   the grid arrives 2-D; `test_the_artist_samples_its_grid_whole`.
44. Review: the widened kernel cost one NumPy pass over the grid per tap,
   (2 x ratio)^2 passes, so minutes at a ratio of 100, and a target with
   cells 1e15 source cells wide never finished. Moved the kernel to Rust
   (`resample.rs`), clipped its taps to the raster and shared points among
   threads: 0.3 s at a ratio of 20 on a 480 x 480 grid. The NumPy loop
   stays in the tests as the reference (`test_the_kernel_sums_its_taps`).
45. Review, not emulated: GDAL takes the kernel's scale from the source
   window of each chunk, cut off at the raster's edges, keeps the four-tap
   formula while both scales are at least 0.95, and resamples a raster one
   cell thick by nearest neighbour. Each differs from terra (up to 6 m on
   20 m noise with Matplotlib's margins). aquarelle uses the ratio of the
   cells' sizes everywhere, measured across the footprint of a cell when
   the grids are turned (`test_a_turned_cell_spans_its_footprint`). The
   reproducibility page says so.
46. Review: `hachure_trace` panicked when `separation` made more blocks
   than a `usize` counts (`10 / 2^32`): the product wrapped. Fixed: it
   saturates, and the allocation fails as `MemoryError`.
47. Review: axes with no area raised `LinAlgError` (zero size) or refused
   a negative cell size at draw time. Fixed: they draw nothing, as
   Matplotlib's own artists do.
48. Review: `smoothing=10` on a 4 x 3 inch figure ran out of memory in a
   dense 241 x 241 correlation, and `smoothing=5` took 11 s. The Gaussian's
   weights are a product of a row's and a column's, so the blur now runs
   along each axis in turn (`test_smoothing_is_the_whole_gaussian_blur`).
   Where three sigma exceeds the grid, R stops with an error; here the
   kernel covers the whole grid, as it does in R up to that point.
49. Review: `min_length=1e300` raised `OverflowError`; R draws no lines.
   Fixed: the step count is capped at `max_steps + 1`. `max_steps` must be
   an R integer (R cannot allocate more), and an exaggeration that makes
   heights overflow is refused with a message that says so.
50. Review, kept: a constant elevation with `exaggeration="auto"` draws
   lines on smoothing's rounding error, exaggerated by about 1e15, as R
   does; `linewidth` is sorted, as R sorts it.
51. `test_bandwidths_scale_with_the_data` (a sample of zeros, and one of
   `[0, 1.4e-234]`): R's `bw.nrd0()` falls back to 1 where the sd and IQR
   are 0, and a variance that small underflows to 0, so neither scales.
   R's fallbacks (the sd, then `|x[1]|`) do not shift with the data
   either. Bug in the test: it now scales exact multiples of 1/64 by
   powers of 2, and does not shift.
52. `test_resolution_is_the_smallest_gap` and `test_bars_cover_their_heights`
   (`x = [0, 2.2e-16]`): ggplot2 4's `resolution()` ignores gaps under
   `sqrt(eps)`, which the first version did not. Fixed to follow it; bars
   closer than that overlap, as in R, and the bar property draws
   positions on a grid of 1/64.
53. `test_densities_are_positive_and_hold_at_most_one` (a bandwidth under
   the smallest normal double): the density's peak overflowed to inf.
   Fixed: such a bandwidth is refused with a message that says so. The
   same property integrated a kernel narrower than the grid's step to
   1.03; bug in the test, which now integrates only grids fine enough.
54. `test_equal_weights_are_no_weights`: densities of 1e-323 differ by one
   subnormal step when weights are scaled. Bug in the test (no absolute
   tolerance).
55. Parity, density: R's `density()` bins the sample onto 512 points and
   convolves by FFT; aquarelle computes the sum exactly. They differ by up
   to about 1e-3 of the peak (`DENSITY_RTOL`). Bandwidths, `lm()` bands
   and loess (R's own Fortran, through scikit-misc) match to rounding.
   Superseded by 61.
56. Not emulated: ggplot2 fits a GAM (mgcv) to 1000 points or more. There
   is no port of mgcv's penalised regression splines; aquarelle fits loess
   unless asked for `method="lm"`, and says so in the docs.
57. Review: `smooth()` evaluated integer x at each distinct value, as
   `stat_smooth()` appears to. But ggplot2's position scales make every
   position a double (`as.numeric` in `ScaleContinuousPosition$map`), so
   that branch never runs and R always uses `n` points. Fixed to follow it.
58. Review: `stackplot()` was not `geom_area()`. It counted a missing value
   as 0, did not align areas, stacked negatives on positives, put the
   first series at the bottom, and painted each area as its own layer with
   its own seed. Fixed: areas are aligned as `stat_align()` and stacked as
   `position_stack()`, with the first series on top (`reverse=True` gives
   Matplotlib's order). They are painted as one layer, with a legend entry
   per label, keyed with the layer's seed. It returns that one `Paint`, and
   `baseline` is gone. Checked against ggplot2's `layer_data()`
   (`test_areas_stack_as_ggplot2`).
59. Review: bars at one position overlapped; `geom_col()` stacks them, in
   order, negatives downwards. Fixed when `bottom` is not given. Counted
   bars were 0.9 of the smallest gap wide; `stat_count()` counts 0 as a
   position. Bars on categories are now 0.9 wide, whichever categories a
   call uses. Checked against `layer_data()`.
60. Review: `density()` silently dropped values with a missing weight, and
   weights summing to 0 gave NaN. R refuses weights that are not finite,
   or are negative. Fixed: values with a missing x are dropped with their
   weights, as in ggplot2, then the rest are checked. `n` must be a whole
   number.
61. Review: the density is now R's own algorithm: the sample binned onto a
   grid and convolved by FFT (NumPy) with SciPy's normal density. It matches
   R 4.3 to about 1e-15 with `old_coords=True`, and uses R 4.4's wider grid
   by default; the grids differ by up to 1.3e-3 of the peak. Replaces the
   exact sum of 55. Libraries considered: statsmodels' `KDEUnivariate`
   (FFT) is 1.2-1.9e-3 from R, and needs pandas; KDEpy's `FFTKDE` is
   0.8-1.4e-3 from R, and has no musllinux wheels.
62. Review: `span=0.01` with 20 points crashed Python. scikit-misc checks
   loess's `span * n >= 1` only after the Fortran has failed. Fixed: the
   check is made first. Where R's loess only warns (ties, few points),
   scikit-misc raised `ValueError` with a bytes message; now
   `LoessWarning`, R's line, and no band where scikit-misc cannot estimate
   one. scikit-misc approximates the trace from 500 points, where R
   computes it exactly; now exact (`test_loess_past_500_points_matches_r`).
63. Review: `smooth()` refused fewer than two points, and a `level` of 1 or
   more gave infinite or NaN bands. Fixed: fewer than two distinct x paint
   nothing, as in ggplot2; `level` outside (0, 1) and `n` under 1 are
   refused. An `lm()` on x that barely varies is the mean, as R's pivoting
   gives. `fill_between()`'s docstring cited a `geom_ribbon_watercolor()`
   that does not exist.
64. Review: a smooth's key showed the band only if one was painted.
   ggplot2's key shows it whenever `se = TRUE`. Fixed.
65. Review: a log scale with `nonpositive="mask"`, or a logit scale, sent
   vertices to NaN, and drawing raised a GEOSException (ring not closed).
   Fixed: those vertices are dropped, and parts left with too few are
   emptied.
66. Review: paint was cached until the axes' limits or scale names changed,
   so a polar axes' new offset or a FuncScale's new functions drew stale
   paint. Fixed: the cache is keyed by where the shapes land.
67. Review: bars on polar axes had straight sides; Matplotlib's curve, with
   100 steps a side. Fixed: as many steps where the axes' transform is not
   separable.
68. Review: lengths with units, such as timedeltas from dates (a Gantt
   chart), were converted as positions. Fixed: they are converted as
   `ax.bar()` converts them, and the limits match Matplotlib's.
69. Review: unpickling a figure broke its legend (the legend's container,
   a tuple, was rebuilt from the wrong arguments), and an artist moved to
   other axes kept its entry in the first. Fixed.
70. Review, before this layer: zooming far into a stroke ran out of memory.
   The brush's grid covered the whole stroke, at page size. Fixed: paths
   are cut to the panel, plus the stroke's reach.
71. Review: rasterising a jagged polygon (a ribbon over 1e6 noisy points)
   ran out of memory, with every crossing of a row by an edge held at
   once. Fixed: crossings in batches of 2^21, counted with `bincount`, with
   columns found by arithmetic on the even grid (GEOS decides any centre
   within rounding of a crossing, as before). 13 s and 0.8 GB.
72. Review: confusing errors on `None` or NA among categories, `data` as a
   dict, `stackplot(colors="red")` (a colour per letter), `labels="ab"`,
   and `size="s"` with no data. Fixed: missing categories are dropped;
   `data` is read by name, as Matplotlib's `data=` reads it; one colour or
   one label is taken as such; clear messages otherwise. `bar()` takes
   `color` and `alpha` from columns, as `scatter()` does.
73. `test_stacked_areas_tile_without_overlap` (repeated, unsorted positions
   0 and 0.25): ggplot2's `adjust` fell under a unit in the last place, so
   a padding point fell on a real one, and one value overwrote the other.
   R stacks every row in turn; so does this now where positions repeat.
74. `test_equal_weights_are_no_weights`, after 61: the FFT's rounding is a
   few units in the last place of the peak, not of each value. Bug in the
   test: its tolerance is now relative to the peak.
75. Review, kept: points and bars are painted one unit at a time, 4-5 ms
   each, as ggwatercolor paints each feature. Ten thousand points take
   about 40 s.

### Python's conventions, not ggplot2's

The charts had taken ggplot2's statistics as their defaults. Users choose
Matplotlib for its conventions, so where Matplotlib (or seaborn, for
densities) has the function, aquarelle's now means the same, and its shapes
come from Matplotlib or SciPy rather than from ports of R.

76. Hachures kept their lines after a FuncScale's functions were swapped
    with the same limits: the cache was keyed on the limits and the scale's
    name. Fixed: it is keyed on the cells' centres in data coordinates,
    which follow every change of transform, as paint's cache is.
77. `bar()` and `barh()` counted positions given no heights, stacked bars
    at one position, and were 0.9 of the smallest gap wide, as ggplot2's
    `geom_bar()` and `geom_col()`. Now they are Matplotlib's: heights are
    required, bars overlap at 0 unless `bottom` says otherwise, are 0.8
    wide, and take `align`. Counting is one line of pandas or NumPy.
78. `fill_between()` sorted by x and joined across missing values, as
    ggwatercolor's ribbons. Now its outline is Matplotlib's own, from
    `Axes.fill_between()` on scratch axes: in the order given, a gap at a
    missing value, with `where`, `interpolate` and `step`. `fill_betweenx()`
    is new.
79. `stackplot()` stacked as ggplot2's `stat_align()` and
    `position_stack()`: areas interpolated at each other's positions,
    values below 0 stacked downwards, the first area on top (55, 61).
    Now it is Matplotlib's `stackplot()`, called for its outlines: the
    first area at the bottom, and `baseline`. Our ports of `stat_align()`
    and `position_stack()` are gone, with their fixtures.
80. `density()` was R's binned FFT `density()` over the range of the
    sample (60, 74). Now it is seaborn's `kdeplot()`, by SciPy's
    `gaussian_kde`: `bw_method` (Scott's rule by default), `bw_adjust`,
    `gridsize`, `cut` and `clip`. R's rules stay as `bw_method="nrd0"` and
    `"nrd"`; with `cut=0` and `gridsize=512` the curve is ggplot2's, to a
    thousandth of the peak. `old_coords` is gone, with the FFT.
81. `smooth()` fitted loess by default, which needs an optional extra, and
    painted nothing for fewer than two distinct x. Now `method="lm"` is the
    default, as seaborn's `regplot()` fits, on 100 points, and fewer than
    two distinct x is an error, as for `density()`.
82. `line()` sorted by x and joined across missing values, as
    `geom_line()`. Now it runs in the order given and breaks at a missing
    value, as `ax.plot()`.
83. Charts painted ggwatercolor's fixed colours. Now they take the axes'
    next colour, as Matplotlib's functions do. The map layer (`fill`,
    `wash`, `brush`, `hachure`) keeps its fixed pigments, as geopandas
    keeps one default colour.
84. `test_stacked_areas_tile_without_overlap` and
    `test_areas_measure_their_integrals`: Matplotlib's outlines cross or
    touch themselves where an area falls to nothing, which GEOS refuses to
    union, so they are made valid as they come in. Made valid as they
    were, GEOS lost a lobe of area 0.5 beside a spike 1e-174 wide (the
    `structure` method), or took a sliver 1e-67 high for a shell and the
    real area for its hole (the `linework` method). Fixed: each axis is
    scaled to its extent and rounded to 2^-40 of it before GEOS's
    `linework` method makes the rings valid; lines left by collapsed edges
    are dropped.
85. `test_equal_weights_are_no_weights` (CI): a bandwidth of 1e-12 beside
    values near 9. A grid point there is placed to within a thousandth of
    a bandwidth, so two bandwidths a unit in the last place apart move the
    density in the tails by 7e-4. Bug in the test: a sample is well posed
    only if its bandwidth is well above its values' rounding.
