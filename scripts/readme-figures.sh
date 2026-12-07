#!/bin/sh
# Build the documentation and copy the README figures to doc/images.
# Each figure is reduced to 256 colours to keep it small.
set -eu
cd "$(dirname "$0")/.."
uv run --group doc sphinx-build -q -b html doc doc/_build/html
src=doc/_build/html/_images
quantize() {
  uv run python -c '
import sys
from PIL import Image
im = Image.open(sys.argv[1]).convert("RGB")
im.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG).save(sys.argv[2], optimize=True)
' "$src/$1" "doc/images/$2"
}
quantize first-map-6.png aran-islands.png
quantize colour-shapes-2.png paint.png
quantize brush-lines-1.png brush.png
quantize hachure-relief-3.png hachures.png
quantize first-chart-5.png chart.png
