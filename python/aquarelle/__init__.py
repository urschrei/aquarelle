"""Watercolour maps and charts for Matplotlib."""

from aquarelle._artist import Paint, Wash, fill, wash
from aquarelle._paper import Paper, add_paper, paper_style
from aquarelle._raster import ResolutionWarning

__version__ = "0.1.0"

__all__ = [
    "Paint",
    "Paper",
    "ResolutionWarning",
    "Wash",
    "add_paper",
    "fill",
    "paper_style",
    "wash",
]
