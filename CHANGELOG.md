# Changelog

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
