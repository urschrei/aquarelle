"""Watercolour maps and charts for Matplotlib."""

from aquarelle._artist import Brush, Paint, Wash, brush, fill, wash
from aquarelle._paper import Paper, add_paper, paper_style
from aquarelle._raster import ResolutionWarning
from aquarelle._relief import Elevation, Hachure, hachure

__version__ = "0.1.0"

__all__ = [
    "Brush",
    "Elevation",
    "Hachure",
    "Paint",
    "Paper",
    "ResolutionWarning",
    "Wash",
    "add_paper",
    "brush",
    "fill",
    "hachure",
    "paper_style",
    "wash",
]
