#!/bin/sh
# Build the documentation and copy the README figures to doc/images.
# The map is reduced to 256 colours to keep it below 1 MiB.
set -eu
cd "$(dirname "$0")/.."
uv run --group doc sphinx-build -q -b html doc doc/_build/html
src=doc/_build/html/_images
uv run python -c '
import sys
from PIL import Image
im = Image.open(sys.argv[1]).convert("RGB")
im.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG).save(sys.argv[2], optimize=True)
' "$src/first-map-6.png" doc/images/aran-islands.png
cp "$src/colour-shapes-2.png" doc/images/paint.png
cp "$src/brush-lines-1.png" doc/images/brush.png
cp "$src/hachure-relief-2.png" doc/images/hachures.png
