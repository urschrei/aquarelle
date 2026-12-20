"""Types of aquarelle's arguments, for annotations.

aquarelle doesn't import pandas, polars, GeoPandas, xarray or pyproj to
check its arguments; these types describe what it takes from them.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Literal, Protocol, TypeAlias

import shapely
from matplotlib.colors import Colormap, Normalize
from matplotlib.typing import ColorType
from numpy.typing import ArrayLike

__all__ = [
    "Blend",
    "CRSLike",
    "Colormapping",
    "Colors",
    "Data",
    "DataArrayLike",
    "Dpi",
    "Geometries",
    "HorizontalAlignment",
    "Lines",
    "Norming",
    "Opacities",
    "Orientation",
    "RotationMode",
    "Shapes",
    "Values",
    "VerticalAlignment",
]


class Geometries(Protocol):
    """A GeoSeries or a GeoDataFrame: anything with a ``geometry``, whose
    active geometry aquarelle paints."""

    @property
    def geometry(self) -> object: ...


class DataArrayLike(Protocol):
    """An xarray ``DataArray``: anything with its ``dims``, ``values``,
    ``coords`` and ``attrs``."""

    @property
    def dims(self) -> object: ...
    @property
    def values(self) -> object: ...
    @property
    def coords(self) -> object: ...
    @property
    def attrs(self) -> object: ...


#: Values, such as positions or sizes: an array, a list, a pandas or
#: polars Series, or, with ``data``, the name of one of its columns.
Values: TypeAlias = ArrayLike | str

#: A table that names columns: a pandas or polars DataFrame, or anything
#: else narwhals reads, or a dict of columns.
Data: TypeAlias = Any

#: Polygons: a shapely geometry, a sequence or array of them, a GeoSeries,
#: or a GeoDataFrame.
Shapes: TypeAlias = shapely.Geometry | Iterable[shapely.Geometry] | Geometries

#: Lines: a LineString or MultiLineString, an ``(n, 2)`` array of points, a
#: sequence of either, a GeoSeries, or a GeoDataFrame.
Lines: TypeAlias = (
    shapely.Geometry | ArrayLike | Iterable[shapely.Geometry | ArrayLike] | Geometries
)

#: One colour, or one per shape.
Colors: TypeAlias = ColorType | Sequence[ColorType]

#: One typical opacity from 0 to 1, or one per shape.
Opacities: TypeAlias = float | ArrayLike

#: A colormap, or the name of a registered one.
Colormapping: TypeAlias = str | Colormap

#: A norm, or the name of a scale, such as ``"log"``.
Norming: TypeAlias = str | Normalize

#: Anything :meth:`pyproj.CRS.from_user_input` takes, such as
#: ``"EPSG:2157"``, a ``pyproj.CRS`` or a Cartopy projection.
CRSLike: TypeAlias = Any

#: How paint mixes with what is under it.
Blend: TypeAlias = Literal["over", "multiply"]

#: Cells per inch of the painted image, or ``"figure"`` for the figure's.
Dpi: TypeAlias = float | Literal["figure"]

#: The direction of bars or areas.
Orientation: TypeAlias = Literal["vertical", "horizontal"]

#: Which side of the text its anchor is on, as Matplotlib's ``ha``.
HorizontalAlignment: TypeAlias = Literal["left", "center", "right"]

#: Which line of the text its anchor is on, as Matplotlib's ``va``.
VerticalAlignment: TypeAlias = Literal[
    "bottom", "baseline", "center", "center_baseline", "top"
]

#: Whether text is aligned before it is rotated, as Matplotlib's
#: ``rotation_mode``.
RotationMode: TypeAlias = Literal["default", "anchor"]
