"""Example data.

The Aran Islands (Oileáin Árann), at the mouth of Galway Bay, and the coast
of County Clare beside them. Coastlines from Tailte Éireann's National 250k
Map of Ireland, licensed under CC BY 4.0, clipped and simplified to about
15 m.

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
    return str(files("aquarelle").joinpath("data", "aran.geojson"))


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
    data = files("aquarelle").joinpath("data")
    meta = json.loads(data.joinpath("aran-elevation.json").read_text())
    raw = gzip.decompress(data.joinpath("aran-elevation.i16.gz").read_bytes())
    heights = np.frombuffer(raw, dtype="<i2").reshape(meta["shape"])
    heights = np.where(heights == meta["missing"], np.nan, heights.astype(np.float64))
    return Elevation(heights, tuple(meta["bounds"]), meta["crs"])
