# Notices

aquarelle is a Python port of [ggwatercolor](https://github.com/kjhealy/ggwatercolor) by Kieran Healy. The watercolour model, its parameters and their defaults, and the algorithms for fills, washes, brush strokes, hachures and paper are his. The port follows ggwatercolor at commit `5d8577585b47aa9f2e7b0605f5c9bfd5061fd7f1` (6 December 2026).

aquarelle's own code is licensed under the [Blue Oak Model License 1.0.0](LICENSE.md). The works below are included or adapted under their own licences.

## ggwatercolor

MIT License

Copyright (c) 2026 ggwatercolor authors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## FastNoise

`crates/core/src/simplex.rs` is adapted from FastNoise, as vendored by the R package [ambient](https://github.com/thomasp85/ambient).

MIT License

Copyright (c) 2017 Jordan Peck

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## ambient

The way `aquarelle._r` seeds and samples noise follows ambient by Thomas Lin Pedersen.

MIT License

Copyright (c) 2025 ambient authors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## R's random number generator

`crates/core/src/rrng.rs` reproduces the output of R's default generator (Mersenne-Twister with `set.seed()` scrambling, and rejection sampling for `sample()`). It is written from R's documentation and checked against R's output; it contains no code from R. The Mersenne Twister algorithm is by Makoto Matsumoto and Takuji Nishimura.

## R's numerics

`python/aquarelle/_rstats.py` and `crates/core/src/rstats.rs` reproduce the results of R's `seq()`, `approx()` and `spline()`, which ggwatercolor's brush strokes depend on, and are checked against R's output. The spline is the algorithm of George E. Forsythe, Michael A. Malcolm and Cleve B. Moler, from the routines SPLINE and SEVAL in *Computer Methods for Mathematical Computations* (Prentice-Hall, 1977), with two details of R's arithmetic.

## Example data

`python/aquarelle/data/aran.geojson` contains Tailte Éireann data: the
Islands and Landmask layers of the National 250k Map of Ireland, licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It has
been clipped to the Aran Islands and the Clare coast beside them, and
simplified to about 15 m.

`python/aquarelle/data/aran-elevation.i16.gz` is produced using Copernicus
WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH
2014-2018 provided under COPERNICUS by the European Union and ESA; all
rights reserved.

It is a crop of two tiles of the Copernicus DEM GLO-90
(`Copernicus_DSM_COG_30_N52_00_W010_00_DEM` and
`Copernicus_DSM_COG_30_N53_00_W010_00_DEM`), with heights rounded to whole
metres and cells off the land of `aran.geojson` set missing, made by
`scripts/aran-elevation.R`. It is distributed under the terms of the
[licence for the Copernicus WorldDEM™-90](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM),
not under the Blue Oak Model License. Anyone who distributes it, changed or
not, is bound by that licence's obligations, which include this notice and
the following:

The organisations in charge of the Copernicus programme by law or by
delegation do not incur any liability for any use of the Copernicus
WorldDEM™-90.

Neither the European Union, ESA, DLR nor Airbus Defence and Space endorses
aquarelle. Copernicus is a trade mark of the European Union; WorldDEM™ is a
trade mark of Airbus Defence and Space GmbH.

