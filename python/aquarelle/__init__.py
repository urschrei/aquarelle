"""Watercolour maps and charts for Matplotlib."""

import importlib.metadata as _metadata
from inspect import get_annotations as _get_annotations
from types import FunctionType as _FunctionType
from typing import get_type_hints as _get_type_hints

from aquarelle import _legend  # noqa: F401 (registers the legend keys)
from aquarelle._artist import Brush, Paint, Wash, brush, fill, relim, wash
from aquarelle._charts import (
    ContourPaint,
    MeshPaint,
    bar,
    barh,
    contourf,
    density,
    fill_between,
    fill_betweenx,
    hist,
    line,
    pcolormesh,
    pie,
    point_density,
    scatter,
    smooth,
    stackplot,
)
from aquarelle._density import DensityPaint
from aquarelle._marks import Dots, Smooth
from aquarelle._paper import PIGMENTS, Paper, add_paper, paper_style
from aquarelle._raster import ResolutionWarning
from aquarelle._relief import Elevation, Hachure, hachure
from aquarelle._shapes import shape_from_path
from aquarelle._text import Lettering, text
from aquarelle._stats import LoessWarning
from aquarelle._threads import set_threads

# The version is in pyproject.toml alone.
__version__ = _metadata.version("aquarelle")

__all__ = [
    "PIGMENTS",
    "Brush",
    "ContourPaint",
    "DensityPaint",
    "Dots",
    "Elevation",
    "Hachure",
    "Lettering",
    "LoessWarning",
    "MeshPaint",
    "Paint",
    "Paper",
    "ResolutionWarning",
    "Smooth",
    "Wash",
    "add_paper",
    "bar",
    "barh",
    "brush",
    "contourf",
    "density",
    "fill",
    "fill_between",
    "fill_betweenx",
    "hachure",
    "hist",
    "line",
    "paper_style",
    "pcolormesh",
    "pie",
    "point_density",
    "relim",
    "scatter",
    "set_threads",
    "shape_from_path",
    "smooth",
    "stackplot",
    "text",
    "wash",
]


# Public classes and functions name the module they are imported from, in
# reprs, tracebacks, help() and new pickles. They stay in their private
# modules, so that pickles that name those still load.
def _publish(value) -> None:
    if isinstance(value, type) and _get_annotations(value):
        # Type hints resolve in a class's module: resolve them first.
        hints = _get_type_hints(value)
        value.__annotations__ = {k: hints[k] for k in _get_annotations(value)}
    value.__module__ = __name__


for _name in __all__:
    if isinstance(globals()[_name], (type, _FunctionType)):
        _publish(globals()[_name])
del _name, _publish
