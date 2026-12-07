"""Hachures: lines identical to R's ``hachure_lines()`` for the same seed.

Positions follow from the seeds and from divisions and floors that are exact
in both, so they match R's exactly; slopes go through ``atan()``, whose last
bit may differ between maths libraries.
"""

import numpy as np
import pytest

from aquarelle._hachure import (
    auto_exaggeration,
    hachure_lines,
    light_weight,
    slope_field,
    smooth_heights,
)

RTOL = 1e-12


def assert_lines_match(got, want):
    assert len(got) == len(want)
    table = np.column_stack([got.x, got.y, got.xend, got.yend, got.line])
    np.testing.assert_array_equal(table, want[:, [0, 1, 2, 3, 5]])
    np.testing.assert_allclose(got.slope, want[:, 4], rtol=RTOL)


def test_lines_match_r(r):
    lines = hachure_lines(
        r("hachure_heights"),
        30,
        separation=2,
        min_slope=3,
        min_length=3,
        seed=1929,
    )
    assert_lines_match(lines, r("hachure_lines"))


@pytest.mark.parametrize("case", ["rough", "plateau", "level", "budget"])
def test_cases_match_r(case, r, meta):
    args = dict(meta[f"hachure_{case}"]["args"])
    cell_size = args.pop("cell_size")
    lines = hachure_lines(r(f"hachure_{case}_z"), cell_size, **args)
    assert_lines_match(lines, r(f"hachure_{case}"))


def test_slope_field_matches_r(r):
    field = slope_field(r("hachure_rough_z"), 25)
    for name in ("slope", "dx", "dy"):
        want = r(f"hachure_{name}")
        got = getattr(field, name)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        np.testing.assert_allclose(got, want, rtol=RTOL)


def test_exaggeration_matches_r(r, meta):
    want = meta["hachure_exaggeration"]
    assert auto_exaggeration(r("hachure_heights"), 30, 35) == pytest.approx(
        want["z"], rel=RTOL
    )
    assert auto_exaggeration(r("hachure_rough_z"), 25, 20, prob=0.9) == pytest.approx(
        want["rough"], rel=RTOL
    )
    assert auto_exaggeration(np.full((4, 4), 5.0), 1, 35) == want["level"] == 1


def test_light_weight_matches_r(r, meta):
    args = dict(meta["hachure_rough"]["args"])
    cell_size = args.pop("cell_size")
    lines = hachure_lines(r("hachure_rough_z"), cell_size, **args)
    np.testing.assert_allclose(
        light_weight(lines, 315, 0.6), r("hachure_light").ravel(), rtol=RTOL
    )


@pytest.mark.parametrize(
    ("heights", "sigma", "name"),
    [
        ("hachure_heights", 1.3, "hachure_smooth"),
        ("hachure_rough_z", 2.2, "hachure_smooth_rough"),
    ],
)
def test_smoothing_matches_r(heights, sigma, name, r):
    z = r(heights)
    got, want = smooth_heights(z, sigma), r(name)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    # terra sums the window in another order.
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * np.nanmax(np.abs(z)))
