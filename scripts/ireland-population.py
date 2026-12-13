"""Build the example populations of the small census areas of Ireland.

Usage: python scripts/ireland-population.py DIR python/aquarelle/data

Downloads, into DIR if they are not there already:

* the Central Statistics Office's Census of Population 2022 Small Area
  Population Statistics, and Tailte Éireann's CSO Small Areas 2022
  boundaries, generalised to 20 m, both licensed under CC BY 4.0;
* NISRA's Census 2021 usual resident population (MS-A01) and the
  population-weighted centroids of its Data Zones, both licensed under the
  Open Government Licence v3.0.

Each of the Republic's 18,919 Small Areas is placed at its centroid, or at
a point inside it where the centroid falls outside; each of Northern
Ireland's 3,780 Data Zones at its population-weighted centroid. Writes
ireland-population.csv.gz: one row per area, with its jurisdiction, code,
longitude and latitude (WGS 84, to 4 decimal places) and usual resident
population. Needs geopandas and openpyxl.
"""

import gzip
import sys
import urllib.request
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

CSO = "https://www.cso.ie/en/media/csoie/census/census2022/"
NISRA = "https://www.nisra.gov.uk/system/files/statistics/"
SOURCES = {
    "saps.csv": CSO + "SAPS_2022_Small_Area_UR_171024.csv",
    "small-areas.gpkg": (
        "https://data-osi.opendata.arcgis.com/api/download/v1/items/"
        "9472cff586d74f2ba3c240d4344c5720/geoPackage?layers=0"
    ),
    "ms-a01.xlsx": NISRA + "census-2021-ms-a01.xlsx",
    "centroids.zip": NISRA
    + "geography-census-2021-population-weighted-centroids-csv.zip",
}
# The totals the censuses publish.
REPUBLIC, NORTH = 5_149_139, 1_903_168
DIGITS = 4


def fetch(cache: Path) -> dict[str, Path]:
    """Return the paths of the sources in ``cache``, downloading those not there."""
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, url in SOURCES.items():
        path = cache / name
        if not path.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=300) as response:
                path.write_bytes(response.read())
        paths[name] = path
    return paths


def republic(paths: dict[str, Path]) -> pd.DataFrame:
    """Return the Republic's Small Areas, placed and with their populations."""
    saps = pd.read_csv(
        paths["saps.csv"], usecols=["GEOGID", "T1_1AGETT"], dtype={"GEOGID": str}
    )
    saps = saps[saps.GEOGID != "Ireland"]
    areas = gpd.read_file(paths["small-areas.gpkg"], columns=["SA_PUB2022"])
    areas = areas.merge(saps, left_on="SA_PUB2022", right_on="GEOGID", validate="1:1")
    assert len(areas) == len(saps) == 18_919
    assert areas.T1_1AGETT.sum() == REPUBLIC
    centres = areas.geometry.centroid
    inside = shapely.contains(areas.geometry.values, centres.values)
    centres[~inside] = areas.geometry[~inside].representative_point()
    lonlat = gpd.GeoSeries(centres, crs=areas.crs).to_crs("EPSG:4326")
    return pd.DataFrame(
        {
            "jurisdiction": "Ireland",
            "code": areas.SA_PUB2022,
            "lon": lonlat.x,
            "lat": lonlat.y,
            "population": areas.T1_1AGETT,
        }
    )


def north(paths: dict[str, Path]) -> pd.DataFrame:
    """Return Northern Ireland's Data Zones, placed and with their populations."""
    people = pd.read_excel(paths["ms-a01.xlsx"], sheet_name="DZ", header=5)
    with zipfile.ZipFile(paths["centroids.zip"]) as archive:
        with archive.open(
            "census-2021-population-weighted-centroids-data-zone.csv"
        ) as f:
            centres = pd.read_csv(f)
    zones = centres.merge(
        people, left_on="DZ2021_code", right_on="Geography Code", validate="1:1"
    )
    assert len(zones) == len(people) == 3_780
    assert zones["All usual residents"].sum() == NORTH
    # Irish Grid (TM75) eastings and northings.
    points = gpd.GeoSeries(
        gpd.points_from_xy(zones.X, zones.Y), crs="EPSG:29903"
    ).to_crs("EPSG:4326")
    return pd.DataFrame(
        {
            "jurisdiction": "Northern Ireland",
            "code": zones.DZ2021_code,
            "lon": points.x,
            "lat": points.y,
            "population": zones["All usual residents"],
        }
    )


def main(cache, out):
    paths = fetch(Path(cache))
    table = pd.concat([republic(paths), north(paths)], ignore_index=True)
    table[["lon", "lat"]] = table[["lon", "lat"]].round(DIGITS)
    # A fixed timestamp, so that the file is the same each time it is built.
    with gzip.GzipFile(Path(out) / "ireland-population.csv.gz", "wb", mtime=0) as f:
        f.write(table.to_csv(index=False, lineterminator="\n").encode())


if __name__ == "__main__":
    main(*sys.argv[1:])
