"""Shared fixtures: reference outputs from R (see scripts/r-fixtures.R)."""

import gzip
import json
import os
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from hypothesis import settings

# Thousands of cases per property; CI raises the count further.
settings.register_profile("default", max_examples=1000, deadline=None)
settings.register_profile("ci", max_examples=5000, deadline=None)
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
