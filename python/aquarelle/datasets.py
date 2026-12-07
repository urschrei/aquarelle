"""Example data.

The Aran Islands (Oileáin Árann), at the mouth of Galway Bay, and the coast
of County Clare beside them. Coastlines from Tailte Éireann's National 250k
Map of Ireland, licensed under CC BY 4.0, clipped and simplified to about
15 m.
"""

from __future__ import annotations

from importlib.resources import files


def aran_islands() -> str:
    """Return the path of a GeoJSON file of the Aran Islands and the Clare coast.

    Its features have a ``name`` and ``name_ga`` (in English and Irish), and
    a ``kind``: ``"island"`` or ``"mainland"``. Coordinates are longitude and
    latitude (WGS 84). Read it with :func:`geopandas.read_file`.
    """
    return str(files("aquarelle").joinpath("data", "aran.geojson"))
