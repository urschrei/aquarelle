# aquarelle

Watercolour maps and charts for [Matplotlib](https://matplotlib.org): soft fills that pool and stray from their edges, coastal washes, brush strokes, hachures, and paper.

aquarelle is a port of Kieran Healy's R package [ggwatercolor](https://github.com/kjhealy/ggwatercolor). A seed gives all but the same paint here as in R.

## Installation

`uv add aquarelle` **or** `pip install aquarelle`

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

Set `HYPOTHESIS_PROFILE=ci` to run more examples in the property tests, as CI does.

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
