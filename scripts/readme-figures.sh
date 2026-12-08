#!/bin/sh
# Build the documentation and copy the README figures to doc/images.
# Each figure is reduced to 256 colours to keep it small.
# The build goes to a new directory: the plot directive does not run a
# figure again when only the library changes.
set -eu
cd "$(dirname "$0")/.."
build=$(mktemp -d)
trap 'rm -r "$build"' EXIT
uv run --group doc sphinx-build -q -b html -d "$build/doctrees" doc "$build/html"
src=$build/html/_images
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
