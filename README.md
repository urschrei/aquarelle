# aquarelle

Watercolour maps and charts for [Matplotlib](https://matplotlib.org): soft fills that pool and stray from their edges, coastal washes, brush strokes, hachures, and "paper".

aquarelle is a port of Kieran Healy's R package [ggwatercolor](https://github.com/kjhealy/ggwatercolor).

<!-- The figures come from the documentation. To regenerate them, run scripts/readme-figures.sh. The links are absolute so that they also display on PyPI. -->

![The Aran Islands and the Clare coast on warm paper: the islands have a coastal wash, painted fills, hachures and a brushed outline.](https://raw.githubusercontent.com/urschrei/aquarelle/main/doc/images/aran-islands.png)

<sub>Heights produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. Coastlines © Tailte Éireann, CC BY 4.0.</sub>

| Paint | Brush strokes | Hachures |
| --- | --- | --- |
| ![Two overlapping discs in brown and blue paint, mixed where they overlap.](https://raw.githubusercontent.com/urschrei/aquarelle/main/doc/images/paint.png) | ![Three sine curves painted with a brush in green, brown and blue.](https://raw.githubusercontent.com/urschrei/aquarelle/main/doc/images/brush.png) | ![Hachures on an island with two hills, lit from the north-west.](https://raw.githubusercontent.com/urschrei/aquarelle/main/doc/images/hachures.png) |

## Installation

`uv add aquarelle` **or** `pip install aquarelle`

For loess smooths, add the `smooth` extra: `pip install aquarelle[smooth]`.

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

Build the documentation, with warnings as errors:

```sh
uv run sphinx-build -W -b html doc doc/_build/html
```

CI runs all these checks on each pull request. To regenerate the R fixtures, see [Regenerate the R fixtures](https://github.com/urschrei/aquarelle/blob/main/doc/how-to/regenerate-fixtures.rst).

## Licence

The code is under the [Blue Oak Model License 1.0.0](https://github.com/urschrei/aquarelle/blob/main/LICENSE.md). The example map and heights are under their own licences: see [NOTICE.md](https://github.com/urschrei/aquarelle/blob/main/NOTICE.md), which also lists the works aquarelle adapts.
