"""Sphinx configuration."""

import datetime
import sys
from pathlib import Path

import aquarelle

sys.path.insert(0, str(Path(__file__).parent / "_ext"))

author = "Stephan Hügel"
project = "aquarelle"
current_year = datetime.datetime.now(tz=datetime.UTC).date().year
copyright = f"2026 - {current_year}, {author}"
version = aquarelle.__version__
release = version

extensions = [
    "settable",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "matplotlib.sphinxext.plot_directive",
]
plot_formats = [("png", 200)]
plot_html_show_formats = False
plot_html_show_source_link = False
autodoc_member_order = "bysource"
# The docstrings describe each argument; the annotations are for type
# checkers, and aquarelle.typing documents their names.
autodoc_typehints = "none"
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
}
source_suffix = ".rst"
master_doc = "index"
exclude_patterns = ["_build"]
pygments_style = "sphinx"

html_theme = "sphinx_rtd_theme"
html_theme_options = {"collapse_navigation": False}
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_context = {
    "display_github": True,
    "github_user": "urschrei",
    "github_repo": "aquarelle",
    "github_version": "main",
    "conf_py_path": "/doc/",
}
