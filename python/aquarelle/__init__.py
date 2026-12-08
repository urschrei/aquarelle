"""Watercolour maps and charts for Matplotlib."""

import importlib.metadata as _metadata

from aquarelle import _legend  # noqa: F401 (registers the legend keys)
from aquarelle._artist import Brush, Paint, Wash, brush, fill, relim, wash
from aquarelle._charts import (
    ContourPaint,
    bar,
    barh,
    contourf,
    density,
    fill_between,
    fill_betweenx,
    hist,
    line,
    scatter,
    smooth,
    stackplot,
)
from aquarelle._marks import Dots, Smooth
from aquarelle._paper import PIGMENTS, Paper, add_paper, paper_style
from aquarelle._raster import ResolutionWarning
from aquarelle._relief import Elevation, Hachure, hachure
from aquarelle._stats import LoessWarning

# The version is in pyproject.toml alone.
__version__ = _metadata.version("aquarelle")

__all__ = [
    "PIGMENTS",
    "Brush",
    "ContourPaint",
    "Dots",
    "Elevation",
    "Hachure",
    "LoessWarning",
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
    "relim",
    "scatter",
    "smooth",
    "stackplot",
    "wash",
]
