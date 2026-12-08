# aquarelle

Watercolour maps and charts for [Matplotlib](https://matplotlib.org): soft fills that pool and stray from their edges, coastal washes, brush strokes, hachures, and "paper".

aquarelle is a port of Kieran Healy's R package [ggwatercolor](https://github.com/kjhealy/ggwatercolor). Every length, stroke widths and dot sizes included, is in millimetres on the page, not in points or data units.

<!-- The figures come from the documentation. To regenerate them, run scripts/readme-figures.sh. The links are absolute so that they also display on PyPI. -->

![The Aran Islands and the Clare coast on warm paper: the islands have a coastal wash, painted fills, hachures and a brushed outline.](https://raw.githubusercontent.com/urschrei/aquarelle/main/doc/images/aran-islands.png)

<sub>Heights produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. Coastlines © Tailte Éireann, CC BY 4.0.</sub>

| Paint | Brush strokes |
| --- | --- |
| ![The counties of Ireland painted in four colours, one for each province, with thin outlines.](https://raw.githubusercontent.com/urschrei/aquarelle/main/doc/images/paint.png) | ![Ireland painted pale ochre, with its lakes in blue paint and its larger rivers as blue brush strokes.](https://raw.githubusercontent.com/urschrei/aquarelle/main/doc/images/brush.png) |
| **Hachures** | **Charts** |
| ![Two maps of Ireland with a coastal wash: on the left no hachures, on the right hachures on the mountains with exaggerated heights.](https://raw.githubusercontent.com/urschrei/aquarelle/main/doc/images/hachures.png) | ![A scatter plot of highway fuel economy against engine displacement, with painted points and a straight-line trend for each drive train.](https://raw.githubusercontent.com/urschrei/aquarelle/main/doc/images/chart.png) |

<sub>Shapes of Ireland from Natural Earth; car data from ggplot2's `mpg` (US EPA).</sub>

## Installation

`uv add aquarelle` **or** `pip install aquarelle`

For maps in a coordinate reference system, and GeoPandas, add the `geo` extra: `pip install aquarelle[geo]`. For loess smooths, add the `smooth` extra: `pip install aquarelle[smooth]`.

Documentation: <https://aquarelle.readthedocs.io>

## Development

You need [uv](https://docs.astral.sh/uv/) and a stable Rust toolchain.

| Path | Contents |
| --- | --- |
| `crates/core` | The numerical core in Rust: R's random numbers, simplex noise and R's spline |
| `crates/py` | The PyO3 bindings, built as `aquarelle._core` |
| `python/aquarelle` | The Python package |
| `tests` | The Python tests. The parity tests compare aquarelle with outputs saved from R, in `tests/fixtures/r` |
| `doc` | The Sphinx documentation |

Set up the environment. This also builds the extension, and `uv run` builds it again after a change to the Rust code:

```sh
uv sync --all-groups
```

Run the tests:

```sh
uv run pytest
cargo test --workspace --release
```

The property tests run 200 cases each. Set `HYPOTHESIS_PROFILE=thorough` to run 5000, as the nightly workflow does. Add `-n auto` to run the tests in parallel.

Format and lint the code:

```sh
uvx ruff format
uvx ruff check
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
```

Check the types, with the version of ty that CI uses:

```sh
uvx ty@1.0.0 check python
```

Build the documentation, with warnings as errors:

```sh
uv run sphinx-build -W -b html doc doc/_build/html
```

CI runs all these checks on each pull request. To regenerate the R fixtures, see [Regenerate the R fixtures](https://github.com/urschrei/aquarelle/blob/main/doc/how-to/regenerate-fixtures.rst).

## Licence

The code is under the [Blue Oak Model License 1.0.0](https://github.com/urschrei/aquarelle/blob/main/LICENSE.md). The example data are under their own licences: see [NOTICE.md](https://github.com/urschrei/aquarelle/blob/main/NOTICE.md), which also lists the works aquarelle adapts.
