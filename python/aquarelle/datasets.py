"""Example data.

Maps:

* The Aran Islands (Oileáin Árann), at the mouth of Galway Bay, and the
  coast of County Clare beside them. Coastlines from Tailte Éireann's
  National 250k Map of Ireland, licensed under CC BY 4.0, clipped and
  simplified to about 15 m.
* The island of Ireland: its counties, lakes, rivers and heights. Shapes
  from Natural Earth, in the public domain, simplified to about 500 m.
  Populations from the Central Statistics Office, Census of Population 2022,
  table FY003A, licensed under CC BY 4.0.
* The population of the island of Ireland in small census areas: from the
  Central Statistics Office's Census of Population 2022 and Tailte
  Éireann's CSO Small Areas 2022 boundaries, licensed under CC BY 4.0, and
  from NISRA's Census 2021, which contains public sector information
  licensed under the Open Government Licence v3.0.

Charts: two datasets from the R package ggplot2, © 2025 ggplot2 core
developer team, under the MIT licence; see NOTICE.md. Their values are US
government data: fuel economy from the EPA and economic series from FRED.

Heights produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and ©
Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the
European Union and ESA; all rights reserved. The organisations in charge of
the Copernicus programme by law or by delegation do not incur any liability
for any use of the Copernicus WorldDEM™-90. The heights are distributed under
the licence for the Copernicus WorldDEM™-90, not under aquarelle's licence;
see NOTICE.md.
"""

from __future__ import annotations

import gzip
import json
from importlib.resources import files

import numpy as np

from aquarelle._relief import Elevation


def aran_islands() -> str:
    """Return the path of a GeoJSON file of the Aran Islands and the Clare coast.

    Its features have a ``name`` and ``name_ga`` (in English and Irish), and
    a ``kind``: ``"island"`` or ``"mainland"``. Coordinates are longitude and
    latitude (WGS 84). Read it with :func:`geopandas.read_file`.
    """
    return str(_data("aran.geojson"))


def _data(name):
    return files("aquarelle").joinpath("data", name)


def _elevation(name):
    meta = json.loads(_data(f"{name}.json").read_text())
    raw = gzip.decompress(_data(f"{name}.i16.gz").read_bytes())
    heights = np.frombuffer(raw, dtype="<i2").reshape(meta["shape"])
    heights = np.where(heights == meta["missing"], np.nan, heights.astype(np.float64))
    return Elevation(heights, tuple(meta["bounds"]), meta["crs"])


def aran_elevation() -> Elevation:
    """Return heights of the Aran Islands and the Clare coast, in metres.

    A crop of the Copernicus DEM GLO-90, about 90 m to a cell, rounded to
    whole metres. The grid is in longitude and latitude (WGS 84, 4.5 by 3
    seconds of arc), and the sea is NaN. Draw it on a map in another
    coordinate system by giving that system as ``crs`` to
    :func:`aquarelle.hachure`.

    The heights are distributed under the licence for the Copernicus
    WorldDEM™-90, whose notices are in this module's description and in
    NOTICE.md.
    """
    return _elevation("aran-elevation")


def ireland() -> str:
    """Return the path of a GeoJSON file of the counties of Ireland.

    The Republic's 26 counties, and Northern Ireland as one shape. Features
    have a ``name`` and ``name_ga`` (in English and Irish), a ``province``,
    a ``jurisdiction`` (``"Ireland"`` or ``"Northern Ireland"``) and, for the
    Republic's counties, the ``population`` counted by the 2022 census.
    Coordinates are longitude and latitude (WGS 84). Read it with
    :func:`geopandas.read_file`.
    """
    return str(_data("ireland.geojson"))


def ireland_water() -> str:
    """Return the path of a GeoJSON file of Ireland's larger lakes and rivers.

    Features have a ``name`` and a ``kind``: ``"lake"`` (polygons) or
    ``"river"`` (lines). Coordinates are longitude and latitude (WGS 84).
    """
    return str(_data("ireland-water.geojson"))


def ireland_elevation() -> Elevation:
    """Return heights of the island of Ireland, in metres.

    The Copernicus DEM GLO-90 averaged over blocks of 10 by 10 cells, about
    900 m to a cell, and rounded to whole metres. The grid is in longitude
    and latitude (WGS 84, 45 by 30 seconds of arc), and the sea is NaN.

    The heights are distributed under the licence for the Copernicus
    WorldDEM™-90, whose notices are in this module's description and in
    NOTICE.md.
    """
    return _elevation("ireland-elevation")


def ireland_population() -> str:
    """Return the path of a CSV file of the people of Ireland, in small
    census areas.

    One row for each of the Republic's 18,919 Small Areas at the census of
    2022, and each of Northern Ireland's 3,780 Data Zones at the census of
    2021: 22,699 areas, of about 80 to 120 dwellings each in the Republic
    and 300 to 600 people in Northern Ireland. Its columns are
    ``jurisdiction`` (``"Ireland"`` or ``"Northern Ireland"``), ``code``
    (the area's code in its census), ``lon`` and ``lat`` (WGS 84) and
    ``population`` (usual residents). A Small Area is at its centroid, or at
    a point inside it where the centroid falls outside; a Data Zone is at
    its population-weighted centroid. Read it with
    ``pandas.read_csv(path, dtype={"code": str})``.

    From the Central Statistics Office, Census of Population 2022, Small
    Area Population Statistics, and Tailte Éireann, CSO Small Areas 2022,
    licensed under CC BY 4.0; and from the Northern Ireland Statistics and
    Research Agency, Census 2021, licensed under the Open Government
    Licence v3.0. See NOTICE.md.
    """
    return str(_data("ireland-population.csv.gz"))


def mpg() -> str:
    """Return the path of a CSV file of fuel economy, ggplot2's ``mpg``.

    234 cars of 38 models sold in the US in 1999 and 2008, from the EPA. Its
    columns are ``manufacturer``, ``model``, ``displ`` (engine displacement,
    in litres), ``year``, ``cyl`` (cylinders), ``trans`` (transmission),
    ``drv`` (``"f"``, ``"r"`` or ``"4"``: front-, rear- or four-wheel drive),
    ``cty`` and ``hwy`` (miles per US gallon in the city and on the
    highway), ``fl`` (fuel type) and ``class``. Read it with
    :func:`pandas.read_csv`.
    """
    return str(_data("mpg.csv"))


def economics() -> str:
    """Return the path of a CSV file of US economic series, ggplot2's ``economics``.

    Monthly from July 1967 to April 2015, from FRED. Its columns are
    ``date``, ``pce`` (personal consumption expenditures, in billions of
    dollars), ``pop`` (population, in thousands), ``psavert`` (personal
    savings rate, in percent), ``uempmed`` (median duration of unemployment,
    in weeks) and ``unemploy`` (number unemployed, in thousands). Read it
    with ``pandas.read_csv(path, parse_dates=["date"])``.
    """
    return str(_data("economics.csv"))
