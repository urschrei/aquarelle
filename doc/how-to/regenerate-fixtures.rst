Regenerate the R fixtures
=========================

The parity tests compare aquarelle with outputs saved from R. Regenerate them when ggwatercolor changes.

You'll need R 4.3 or later with the packages ``ambient``, ``cli``, ``jsonlite``, ``rlang``, ``sf``, ``terra`` and ``withr``, and a checkout of ggwatercolor. Then, from the root of the repository:

.. code-block:: bash

    Rscript scripts/r-fixtures.R path/to/ggwatercolor tests/fixtures/r
    uv run pytest

The fixtures are gzipped little-endian float64 arrays in row-major order. ``tests/fixtures/r/manifest.json`` records their shapes, the arguments that produced them, and the versions of R and its packages. Update the commit in ``NOTICE.md`` if the port follows a newer ggwatercolor.
