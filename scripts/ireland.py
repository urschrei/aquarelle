"""Build the example counties, lakes and rivers of Ireland.

Usage: python scripts/ireland.py DIR python/aquarelle/data

DIR holds four Natural Earth 1:10m layers, unzipped, from
https://www.naturalearthdata.com/:
  ne_10m_admin_1_states_provinces, ne_10m_lakes, ne_10m_lakes_europe,
  ne_10m_rivers_lake_centerlines and ne_10m_rivers_europe.

The Republic's divisions are dissolved into its 26 counties, and Northern
Ireland's districts into one shape; the shapes are simplified together, so
that neighbours still meet, to about 500 m. Each county carries its
population at the 2022 census, from the Central Statistics Office's table
FY003A, read from its API. Writes ireland.geojson and ireland-water.geojson.
Needs geopandas.
"""

import json
import sys
import urllib.request
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

CSO = (
    "https://ws.cso.ie/public/api.restful/"
    "PxStat.Data.Cube_API.ReadDataset/FY003A/JSON-stat/2.0/en"
)
# Natural Earth's divisions, by county, where their names differ.
MERGE = {
    "Dún Laoghaire\u2013Rathdown": "Dublin",
    "Fingal": "Dublin",
    "South Dublin": "Dublin",
    "Laoighis": "Laois",
    "North Tipperary": "Tipperary",
    "South Tipperary": "Tipperary",
}
COUNTIES = {
    # name: (Irish name, province)
    "Carlow": ("Ceatharlach", "Leinster"),
    "Cavan": ("An Cabhán", "Ulster"),
    "Clare": ("An Clár", "Munster"),
    "Cork": ("Corcaigh", "Munster"),
    "Donegal": ("Dún na nGall", "Ulster"),
    "Dublin": ("Baile Átha Cliath", "Leinster"),
    "Galway": ("Gaillimh", "Connacht"),
    "Kerry": ("Ciarraí", "Munster"),
    "Kildare": ("Cill Dara", "Leinster"),
    "Kilkenny": ("Cill Chainnigh", "Leinster"),
    "Laois": ("Laois", "Leinster"),
    "Leitrim": ("Liatroim", "Connacht"),
    "Limerick": ("Luimneach", "Munster"),
    "Longford": ("An Longfort", "Leinster"),
    "Louth": ("Lú", "Leinster"),
    "Mayo": ("Maigh Eo", "Connacht"),
    "Meath": ("An Mhí", "Leinster"),
    "Monaghan": ("Muineachán", "Ulster"),
    "Offaly": ("Uíbh Fhailí", "Leinster"),
    "Roscommon": ("Ros Comáin", "Connacht"),
    "Sligo": ("Sligeach", "Connacht"),
    "Tipperary": ("Tiobraid Árann", "Munster"),
    "Waterford": ("Port Láirge", "Munster"),
    "Westmeath": ("An Iarmhí", "Leinster"),
    "Wexford": ("Loch Garman", "Leinster"),
    "Wicklow": ("Cill Mhantáin", "Leinster"),
}
BOX = (-10.8, 51.3, -5.3, 55.5)
TOLERANCE = 0.005  # degrees, about 500 m
DIGITS = 4


def population():
    """Return the population at the 2022 census by county, from the CSO's local authorities."""
    with urllib.request.urlopen(CSO, timeout=60) as response:
        cube = json.load(response)
    sizes = dict(zip(cube["id"], cube["size"], strict=True))
    areas = cube["dimension"]["C03789V04537"]["category"]
    sexes = cube["dimension"]["C02199V02655"]["category"]["index"]
    both = sexes.index("-")
    n = sizes["C03789V04537"]
    counts = {}
    for i, key in enumerate(areas["index"]):
        label = " ".join(areas["label"][key].split())
        if label == "Ireland":
            continue
        for suffix in (" City & County Council", " County Council", " City Council"):
            label = label.removesuffix(suffix)
        county = label
        if county in ("Dún Laoghaire Rathdown", "Fingal", "South Dublin"):
            county = "Dublin"
        counts[county] = counts.get(county, 0) + cube["value"][both * n + i]
    assert set(counts) == set(COUNTIES), set(counts) ^ set(COUNTIES)
    return counts


def rounded(geometry):
    return shapely.set_precision(geometry, 10.0**-DIGITS)


def main(source, out):
    source, out = Path(source), Path(out)
    divisions = gpd.read_file(source / "ne_10m_admin_1_states_provinces")
    republic = divisions[divisions.adm0_a3 == "IRL"].copy()
    republic["name"] = republic["name"].replace(MERGE)
    north = divisions[
        (divisions.adm0_a3 == "GBR") & (divisions.geonunit == "Northern Ireland")
    ].copy()
    north["name"] = "Northern Ireland"
    shapes = pd.concat([republic, north]).dissolve("name", as_index=False)
    shapes["geometry"] = shapely.coverage_simplify(shapes.geometry.values, TOLERANCE)
    shapes["geometry"] = rounded(shapes.geometry.values)
    assert shapes.is_valid.all()

    people = population()
    counties = gpd.GeoDataFrame(
        {
            "name": shapes["name"],
            "name_ga": [
                COUNTIES.get(n, ("Tuaisceart Éireann",))[0] for n in shapes["name"]
            ],
            "province": [COUNTIES.get(n, (None, "Ulster"))[1] for n in shapes["name"]],
            "jurisdiction": [
                "Northern Ireland" if n == "Northern Ireland" else "Ireland"
                for n in shapes["name"]
            ],
            "population": [people.get(n) for n in shapes["name"]],
        },
        geometry=shapes.geometry.values,
        crs="EPSG:4326",
    )
    counties.to_file(
        out / "ireland.geojson", driver="GeoJSON", COORDINATE_PRECISION=DIGITS
    )

    land = shapely.union_all(counties.geometry.values)
    lakes = pd.concat(
        [
            gpd.read_file(source / n).cx[BOX[0] : BOX[2], BOX[1] : BOX[3]]
            for n in ("ne_10m_lakes", "ne_10m_lakes_europe")
        ]
    )
    lakes = lakes[lakes.intersects(land) & lakes["name"].notna()]
    rivers = pd.concat(
        [
            gpd.read_file(source / n).cx[BOX[0] : BOX[2], BOX[1] : BOX[3]]
            for n in ("ne_10m_rivers_lake_centerlines", "ne_10m_rivers_europe")
        ]
    )
    # Lakes are drawn as lakes.
    rivers = rivers[rivers.featurecla == "River"]
    rivers = rivers.dissolve("name", as_index=False)
    rivers["geometry"] = shapely.intersection(
        shapely.line_merge(rivers.geometry.values), land
    )
    water = gpd.GeoDataFrame(
        {
            "name": list(lakes["name"].fillna("")) + list(rivers["name"]),
            "kind": ["lake"] * len(lakes) + ["river"] * len(rivers),
        },
        geometry=list(shapely.simplify(lakes.geometry.values, TOLERANCE / 3))
        + list(shapely.simplify(rivers.geometry.values, TOLERANCE / 3)),
        crs="EPSG:4326",
    )
    water["geometry"] = rounded(water.geometry.values)
    water = water[~water.is_empty]
    assert water.is_valid.all()
    water.to_file(
        out / "ireland-water.geojson", driver="GeoJSON", COORDINATE_PRECISION=DIGITS
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
