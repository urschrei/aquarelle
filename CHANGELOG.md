# Changelog

## Unreleased

- `pie` paints a pie chart, as Matplotlib's `ax.pie()` draws one, with its `explode`, `labels`, `colors`, `startangle`, `radius`, `counterclock`, `center`, `frame` and `normalize`; `width` paints a ring, as Matplotlib's `wedgeprops={"width": ...}` does. Neighbouring wedges share their edges, so that no paper shows between them; `gap` leaves a strip of paper of that width between them. Its edges stray a quarter as far as a fill's by default, so that wedges and thin rings keep clean shapes. See the how-to guide "Paint pies and rings"
- `text` paints text on axes, as Matplotlib's `ax.text()` sets it, in `rcParams["text.color"]` by default, and returns a `Lettering`. `Lettering` paints one line per label, set at `fontsize` points about an anchor in data coordinates, and aligned and rotated as Matplotlib's `ax.text()` aligns and rotates text, with `ha`, `va`, `rotation` and `rotation_mode`. It takes Matplotlib's font arguments, mathtext between `$` signs, and one string, colour, size, alignment and rotation per label, so that one layer paints many labels. Labels leave the axes' limits alone, as Matplotlib's text does. Its `wobble` and `wobble_size` are `"auto"` by default: 0.1 mm and 0.625 mm, a quarter of a fill's, at 36 points and above, and less in proportion for smaller text, so that letters keep clean shapes. `Dots` and `Lettering` take their positions from `set_offsets()`. See the how-to guide "Paint text"
- `shape_from_path` turns a Matplotlib `Path`, such as a `TextPath`, a marker's path or a patch's, into polygons that `fill` paints. Curves become lines, and a point is inside where the path's outlines wind round it a number of times other than zero, as Matplotlib fills paths. See the how-to guide "Paint Matplotlib paths"
- **Breaking:** the colorbar of a layer coloured by values, from `fill`, `scatter` or `brush` with `c`, shows the colours at the layer's typical opacity, the median of `opacity`, as they are painted, and in greys with `monochrome`; it showed the colormap at full strength, darker than the paint. The layer's `cmap` attribute is that colormap; the colours are mapped from the colormap given, which `get_cmap()` returns. `contourf` and `pcolormesh` already did this. The workaround of setting the colorbar's alpha is no longer needed

## 0.5.0

- `contourf` fades each band by the opacity of its colour, as `scatter`, `fill` and `pcolormesh` fade mapped colours: a colormap that starts clear, as a heat map's ramp does, paints its lowest bands faintly or not at all. It painted them at full opacity before. Colormaps with no opacity of their own paint as before
- `aquarelle.datasets.ireland_population()` is the population of the island of Ireland in 22,699 small census areas, each a point with its usual residents: the Republic's Small Areas at the census of 2022, and Northern Ireland's Data Zones at the census of 2021
- `point_density` paints a heat map of points, as the heatmap layers of web maps such as MapLibre's draw it: each point adds a Gaussian that reaches `radius` mm on the page, times its `weights`, and the colormap colours the sum. `vmax` sets the density at the top of the colormap, or with `"auto"`, the default, is the 99th percentile of the painted cells. The paint fades in from clear, or with `edge`, ends in a wobbled edge with a rim. The density's contours stray, and the paint pools and grains, as a fill's does. It returns a `DensityPaint`, whose colorbar shows its colours as painted. See the how-to guide "Paint a heat map of points"
- `pcolormesh` paints a heat map: a grid of cells, each in the colour of its value, as Matplotlib's `ax.pcolormesh()` colours them. It takes `C`, or `X`, `Y` and `C`, with `shading` (except `"gouraud"`), `cmap`, `norm`, `vmin` and `vmax`, and labels such as strings for the columns and rows. Masked values and NaN are left unpainted. It returns a `MeshPaint`, which paints each cell on its own; neighbouring cells share their edges, so no paper shows between them, at the corners where four cells meet included. `fig.colorbar()` draws its colours at the cells' typical opacity. See the how-to guide "Paint a heat map"

## 0.4.1

- `set_threads(n)` sets the most threads that aquarelle computes its layers on, and returns the limit before; `None`, the default, uses as many as the process may run, up to 8. In a pool of processes that draw figures, `set_threads(1)` in each process keeps them from competing for cores
- Noise, washes and paint layers take less time to compute: the compiled noise takes about 30% less time, the distances that washes use about 25% less, and laying paint layers over one another about 35% less. Figures are unchanged, to the bit
- Paint and paper drawn at a lower resolution than their `dpi` are averaged into the figure's pixels in less time: the last figure of the first-map tutorial, saved at 200 dpi, takes about 5% less time. Figures are unchanged, to the bit
- Resampling heights for `hachure` uses at most 8 threads, as every other computation does; it used one thread for each core of the machine
- The threads that compute noise, distances, resampling and compositing are named `aq-noise`, `aq-distance`, `aq-resample` and `aq-composite`, so that profilers and debuggers show what each one does. If the system refuses to start a thread, the threads that started do its work; this failed with a panic before

## 0.4.0

- **Breaking:** aquarelle needs Matplotlib 3.11 or later, where it took 3.10
- Paint and paper drawn at a lower resolution than their `dpi`, as on screen or in `savefig(dpi=100)`, are averaged into the figure's pixels: each pixel is the mean of the cells it covers, so the grain looks as it does at `dpi`. Matplotlib sampled the cells before, and the grain looked about one and a half times as rough at 100 to 150 dpi. `antialiased=False`, or `set_antialiased(False)`, draws as before. Figures drawn at the grid's resolution are unchanged

## 0.3.1

- An outward wash runs on under its own shapes for `tuck` millimetres, 0.3 by default, and fades out there. Where the paint over the shapes strays inside their edges, the wash shows and the paper does not; a thin line of paper could show between them before. `tuck=0` stops the wash at the shapes' edges, as ggwatercolor does and as aquarelle did: use it for a wash with no paint over its shapes, where the tuck would show

## 0.3.0

- `scatter`, `fill` and `brush` colour shapes from values, as Matplotlib's `scatter()` does: `c` takes numbers, or the name of a column of `data` or of a GeoDataFrame, with `cmap`, `norm`, `vmin` and `vmax`. `Paint`, `Brush` and `Dots` are Matplotlib `ScalarMappable`s, so `fig.colorbar(layer)` draws a colorbar for them, and `set_array()`, `set_cmap()`, `set_norm()` and `set_clim()` change their colours. A shape with a missing value is not painted, unless the colormap has a colour for missing values
- `fill` and `brush` take the axes' next colour by default, as Matplotlib's `ax.fill()` and `ax.plot()` do, so they follow `paper_style()`'s pigments; they painted `#B9794F` and `#4E9DB5` before. `wash` and `hachure` keep their colours, and so do the classes
- `Paper` checks its `seed` when it is made, as every other layer does: it refused a seed past 2**31 only when drawn, and took 0.5. With `seed=None` it picks one seed, which `get_seed()` returns, where it picked a new one at each texture
- Every function that paints on axes refuses, with a `TypeError` that names it, a first argument that is not a Matplotlib `Axes`, such as a missing `ax` or the array of axes from `plt.subplots(2)`; `add_paper` refuses one that is not a `Figure` or `SubFigure`. They failed with an `AttributeError` from inside Matplotlib
- `hachure` and `Hachure` take an xarray `DataArray` of heights where they take an `Elevation`, read as `Elevation.from_xarray()` reads it
- aquarelle is marked as typed (`py.typed`), and its compiled module has a stub, so type checkers read its types. Every public argument is annotated, and `aquarelle.typing` names the types of its arguments, such as `Values`, `Shapes` and `Colors`; options that take a word, such as `stat` or `histtype`, are typed as `Literal`s, so a checker finds a misspelt one
- The version is in `pyproject.toml` alone, which `uv version --bump` changes: `aquarelle.__version__` reads it from the installed package, and the Rust crates, which are not published, have none
- Public classes and functions name `aquarelle` as their module, as in `<class 'aquarelle.Paint'>`, in reprs, tracebacks, `help()` and pickles; pickles made before still load
- Neighbouring bands of `contourf` share their edges: where one strays from a contour, the other follows it, so no paper shows between them at any `wobble`. A thin line of paper could show between them before
- Shapes that share a border, such as the regions of a map or touching bars, share their edges: the edges of two neighbours stray together along the border, so no paper shows between them and they do not overlap. Where three or more shapes meet, a little paper can still show, within about `wobble` of the point. `Paint`, and the functions that paint shapes, such as `fill` and `hist`, take `shared_edges`; `shared_edges=False` gives every shape's edge its own noise, as ggwatercolor does and as aquarelle did. A shape with no other shape near it paints as before either way. Shared edges take about a fifth more time to paint
- **Breaking:** the paint's typical opacity is `opacity`, in every layer and function, where it was `alpha`. `alpha` is Matplotlib's, as for any artist: it fades the whole layer, in the constructor as in `set_alpha()`. Positional arguments are unchanged
- **Breaking:** hachures' `linewidth` is in mm, as every other length is; it was in ggplot2's units, about 0.75 mm each. The default is `(0.09, 0.45)`, the same lines as before to within 0.3%
- **Breaking:** `Paper` and `add_paper` take `color`, as every other layer does, where they took `colour`
- **Breaking:** `smooth` takes `ci`, the band's confidence level in percent, as seaborn's `ci`, with `None` for no band, where it took `se` and `level`; `method="linear"` was `method="lm"`. In `smooth` and `Smooth`, `opacity` is the line's, where it was the band's: the band's is `band_opacity`, and its colour `band_color`, where they were `opacity` and `fill`. `Smooth`'s `se` is `key_band`
- **Breaking:** `merge=True` paints shapes of the same colour and opacity as one area, where it was `by="fill"`; `merge=False`, the default, was `by="feature"`
- **Breaking:** `density` takes `stat`, as seaborn's `histplot` does, where it took `scale`; the values are unchanged

## 0.2.0

- Every layer is placed by its `transform`, as Matplotlib's artists are; it was ignored before. The axes' data transform is still the default
- On a Cartopy map, `transform=ccrs.PlateCarree()` and other coordinate reference systems reproject paint as Cartopy reprojects its own paths, cut at the edge of the map
- The axes' limits follow Matplotlib's rules: paint in axes coordinates, such as `transform=ax.transAxes`, leaves them alone
- A wash's `mask`, and hachures' `mask` and `clip`, are in the coordinates the transform takes
- Hachures on a Cartopy map take its projection as `crs` by default, or a coordinate reference system given as `transform`, so heights are reprojected and the ground is measured on the ellipsoid
- New how-to guide: paint in other coordinates
- Paint is faster: noise and distances are computed in Rust on several threads, at most eight, and many small fills are computed together. 5,000 dots in a scatter plot paint about five times as fast, and a page of fills about twice as fast. The opacities are the same
- An artist's layers are laid over one another before Matplotlib resamples them, and drawn as one image or a few. Where layers overlap, the drawn figure can differ slightly from before, and `set_alpha()` fades the layers together; see the explanation of reproducibility
- Paint keeps the result for the limits before as well as the current ones, so going back in the toolbar is immediate
- `dpi="figure"` computes paint at the resolution the figure is drawn at: coarse and quick on screen, fine in `savefig()`
- Distances are computed exactly in Rust, as SciPy computed them
- `hist` paints a histogram as Matplotlib's `ax.hist()` draws one: Matplotlib bins and counts the values, with its `bins`, `range`, `weights`, `density`, `cumulative`, `bottom`, `align`, `orientation`, `rwidth` and `log`, so the counts, bins and limits are its own. Several datasets are painted side by side or `stacked`; `histtype="stepfilled"` paints each as an area, and `histtype="step"` paints its outline with the brush. It returns `(n, bins, painted)`, as Matplotlib returns `(n, bins, patches)`
- On a log scale, the axes' limits reach down to the least positive value painted, as Matplotlib's do; they could leave out the shortest bars before
- Every layer can be changed after it is painted: each argument that sets the paint has a `set_` and a `get_` method of the same name, such as `set_wobble()`, `set_seed()` and `set_shapes()`, so `artist.set()`, `plt.setp()` and `plt.getp()` take them, and `FuncAnimation` can animate a layer. A value is checked as the constructor checks it, and the paint is computed again only when something it depends on changes
- `set_opacity()` sets the paint's own opacity, the constructor's `alpha`; `set_alpha()` still fades the whole layer, as for any Matplotlib artist. Points move with `set_offsets()`, as Matplotlib's scatter plots do, and brush strokes take `set_lines()`
- `relim()` fits the axes' data limits to the layers on them again, after their shapes change; `ax.relim()` leaves paint out. A wash's room in the limits follows a change of its `width`, `roughness` or `direction`
- A stack's legend keys take its new colours when the legend is made again, and a colorbar of painted contours takes theirs at once
- New how-to guide: change a layer after drawing it
- `contourf` paints filled contours as Matplotlib's `ax.contourf()` fills them, with its `levels`, `colors`, `cmap`, `norm`, `vmin`, `vmax` and `extend`; masked values and NaN are left unpainted. It returns a `ContourPaint`, which `fig.colorbar()` draws a colorbar for, and whose `legend_elements()` give a painted key to each band
- `contourf` takes an `Elevation` in place of `X, Y, Z`, for hypsometric tints, with `crs` as for `hachure`
- `Elevation.from_xarray()` reads heights from an xarray `DataArray`: its bounds, row order, missing values and CF grid mapping. aquarelle does not import xarray
- New how-to guide: paint filled contours
- `wash()` makes room for the wash in the axes' limits, so an outward wash is no longer cut off at the edge of the axes. The room is the wash's reach in millimetres on the page, worked out when Matplotlib autoscales the limits; margins are added beyond it, and limits you set are kept. Every layer now leaves autoscaling until the limits are next needed, as Matplotlib's own artists do
- With Matplotlib 3.10, paint with `blend="multiply"` no longer has dark edges: the clear cells around it were black, and Matplotlib 3.10 mixes their colour into the edges of paint as it resamples

## 0.1.0

The first release: a Python port of Kieran Healy's R package [ggwatercolor](https://github.com/kjhealy/ggwatercolor) for Matplotlib.

- Watercolour fills (`fill`, `Paint`) that pool, rim and stray from their edges, with pigment granulation, and `blend="multiply"`
- Washes along coasts and borders (`wash`, `Wash`), outward, inward or both, kept off land by a mask
- Brush strokes (`brush`, `Brush`) that swell, taper and run dry
- Hachures (`hachure`, `Hachure`) from a grid of heights, lit from one side, in any coordinate reference system with the `geo` extra
- Textured paper (`add_paper`) and a Matplotlib style (`paper_style`) with a cycle of watercolour pigments, distinct under common colour-vision deficiencies
- Charts that mean what Matplotlib's functions of the same name mean: `bar`, `barh`, `fill_between`, `fill_betweenx`, `stackplot`, `line` and `scatter`; `density`, as seaborn computes it; and `smooth`, by least squares or, with the `smooth` extra, R's loess
- Legend keys painted as their layers are
- Example data: the Aran Islands, the counties, lakes, rivers and heights of Ireland, and ggplot2's `mpg` and `economics`
- Noise reproduces ggwatercolor's exactly from the same seed; the paint built on it is within one 8-bit level of R's opacity in all but 0.5% of cells
