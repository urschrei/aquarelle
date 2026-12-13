import numpy as np
import pytest
import shapely

import aquarelle.datasets

gpd = pytest.importorskip("geopandas")
pd = pytest.importorskip("pandas")


def test_ireland_has_its_counties():
    counties = gpd.read_file(aquarelle.datasets.ireland())
    assert len(counties) == 27
    assert counties.crs.to_epsg() == 4326
    assert counties.is_valid.all()
    # Neighbours meet: the shapes don't overlap.
    union = shapely.union_all(counties.geometry.values)
    assert union.area == pytest.approx(
        shapely.area(counties.geometry.values).sum(), rel=1e-9
    )
    republic = counties[counties.jurisdiction == "Ireland"]
    assert len(republic) == 26
    # The 2022 census counted 5,149,139 people.
    assert republic.population.sum() == 5_149_139
    north = counties[counties.jurisdiction == "Northern Ireland"]
    assert north.population.isna().all()
    assert set(counties.province) == {"Connacht", "Leinster", "Munster", "Ulster"}


def test_ireland_water_lies_on_the_land():
    water = gpd.read_file(aquarelle.datasets.ireland_water())
    land = gpd.read_file(aquarelle.datasets.ireland()).union_all()
    kinds = dict.fromkeys(water.kind)
    assert list(kinds) == ["lake", "river"]
    assert set(water[water.kind == "lake"].geom_type) <= {"Polygon", "MultiPolygon"}
    assert set(water[water.kind == "river"].geom_type) <= {
        "LineString",
        "MultiLineString",
    }
    assert "Shannon" in set(water.name)
    assert water.intersects(land).all()


def test_ireland_elevation_loads():
    elevation = aquarelle.datasets.ireland_elevation()
    z = elevation.heights
    assert z.shape == (493, 433)
    assert elevation.crs == "EPSG:4326"
    x0, y0, x1, y1 = elevation.bounds
    # Cells of 45 by 30 seconds of arc.
    assert (x1 - x0) / z.shape[1] == pytest.approx(45 / 3600)
    assert (y1 - y0) / z.shape[0] == pytest.approx(30 / 3600)
    land = ~np.isnan(z)
    assert 0.4 < land.mean() < 0.6
    # Averages over 900 m, so the highest peaks come out lower.
    assert np.all(z[land] == np.round(z[land]))
    assert -10 <= np.nanmin(z) and 700 < np.nanmax(z) < 1039


def test_ireland_population_counts_everyone_on_the_island():
    people = pd.read_csv(aquarelle.datasets.ireland_population(), dtype={"code": str})
    assert people.columns.tolist() == [
        "jurisdiction",
        "code",
        "lon",
        "lat",
        "population",
    ]
    assert people.code.is_unique
    totals = people.groupby("jurisdiction").population.agg(["size", "sum"])
    # The censuses of 2022 and 2021 counted these people in these areas.
    assert totals.loc["Ireland"].tolist() == [18_919, 5_149_139]
    assert totals.loc["Northern Ireland"].tolist() == [3_780, 1_903_168]
    land = gpd.read_file(aquarelle.datasets.ireland()).to_crs(2157).union_all()
    points = gpd.GeoSeries(gpd.points_from_xy(people.lon, people.lat), crs=4326)
    points = points.to_crs(2157)
    # Nearly all the areas lie on the simplified land. Those that don't are
    # on the coast, or on islands it leaves out, such as the Aran Islands.
    assert points.intersects(land).mean() > 0.97
    assert points.distance(land).max() < 15_000


def test_mpg_loads():
    mpg = pd.read_csv(aquarelle.datasets.mpg())
    assert mpg.shape == (234, 11)
    assert set(mpg.drv) == {"f", "r", "4"}
    assert set(mpg.year) == {1999, 2008}


def test_economics_loads():
    economics = pd.read_csv(aquarelle.datasets.economics(), parse_dates=["date"])
    assert economics.shape == (574, 6)
    assert economics.date.is_monotonic_increasing
    assert economics.date.iloc[0] == pd.Timestamp("1967-07-01")
    assert not economics.isna().any().any()
