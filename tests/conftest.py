"""Shared fixtures: reference outputs from R (see scripts/r-fixtures.R)."""

import gzip
import json
import os
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from hypothesis import settings

import aquarelle

# Hundreds of cases per property on every run; the nightly workflow searches
# thousands (HYPOTHESIS_PROFILE=thorough).
settings.register_profile("default", max_examples=200, deadline=None)
settings.register_profile("thorough", max_examples=5000, deadline=None, print_blob=True)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

FIXTURES = Path(__file__).parent / "fixtures" / "r"


@cache
def manifest() -> dict:
    return json.loads((FIXTURES / "manifest.json").read_text())


def r_array(name: str) -> np.ndarray:
    """Load an array written by ``save_array()`` in r-fixtures.R."""
    raw = gzip.decompress((FIXTURES / f"{name}.f64.gz").read_bytes())
    return np.frombuffer(raw, dtype="<f8").reshape(manifest()[name]["shape"])


@pytest.fixture
def r():
    return r_array


@pytest.fixture
def meta():
    return manifest()


#: How closely opacities follow R's. Distances here are exact; terra's run up
#: to about 0.27 cells long, which moves the soft edge of paint by half that,
#: so a cell can differ by up to about 0.15. All but ``OPACITY_SHARE`` of
#: cells must be within one 8-bit level.
OPACITY_ATOL = 0.15
OPACITY_SHARE = 0.005


def assert_opacity_close(got, want, scale: float = 1.0):
    """Assert that opacities are close to R's; ``scale=255`` for 8-bit channels."""
    got = np.asarray(got, dtype=np.float64) / scale
    want = np.asarray(want, dtype=np.float64) / scale
    assert got.shape == want.shape
    diff = np.abs(got - want)
    assert np.isnan(got).sum() == np.isnan(want).sum() == np.isnan(diff).sum()
    diff = diff[~np.isnan(diff)]
    assert diff.max(initial=0) <= OPACITY_ATOL
    assert np.mean(diff > 1 / 255 + 1e-12) <= OPACITY_SHARE


@pytest.fixture
def opacity_close():
    return assert_opacity_close


@pytest.fixture
def threads_restored():
    """Restore the thread limit after a test that sets it."""
    previous = aquarelle.set_threads(None)
    aquarelle.set_threads(previous)
    yield
    aquarelle.set_threads(previous)
