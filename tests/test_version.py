"""The version, which pyproject.toml alone holds."""

import tomllib
from pathlib import Path

import aquarelle

ROOT = Path(__file__).parents[1]


def test_the_version_is_pyprojects():
    # A stale install, such as an editable one made before
    # `uv version --bump`, has an older version.
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert aquarelle.__version__ == project["version"]


def test_the_crates_have_no_version_of_their_own():
    for manifest in ROOT.glob("crates/*/Cargo.toml"):
        package = tomllib.loads(manifest.read_text())["package"]
        assert "version" not in package, manifest
