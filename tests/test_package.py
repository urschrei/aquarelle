"""What the package shows of itself: the names of its classes and functions."""

import pickle
import pkgutil
import re
import typing
from importlib import import_module
from pathlib import Path
from types import FunctionType

import pytest

import aquarelle
from aquarelle._properties import argument_methods

PUBLIC = [
    name
    for name in aquarelle.__all__
    if isinstance(getattr(aquarelle, name), (type, FunctionType))
]


@pytest.mark.parametrize("name", PUBLIC)
def test_public_objects_name_the_public_module(name):
    value = getattr(aquarelle, name)
    assert value.__module__ == "aquarelle"
    assert pickle.loads(pickle.dumps(value)) is value  # noqa: S301 (our own)
    assert b"aquarelle._" not in pickle.dumps(value)


@pytest.mark.parametrize("name", PUBLIC)
def test_public_objects_stay_in_their_private_modules(name):
    # Pickles made before they named the public module name a private one.
    value = getattr(aquarelle, name)
    homes = [
        module.name
        for module in pkgutil.iter_modules(aquarelle.__path__, "aquarelle.")
        if module.name.startswith("aquarelle._")
        and module.name != "aquarelle._core"
        and getattr(import_module(module.name), name, None) is value
    ]
    assert homes


@pytest.mark.parametrize(
    "name", [n for n in PUBLIC if isinstance(getattr(aquarelle, n), type)]
)
def test_public_classes_type_hints_resolve(name):
    typing.get_type_hints(getattr(aquarelle, name))


def test_the_api_page_documents_every_setter():
    # doc/_ext/settable.py lists the setters of a layer's arguments;
    # any other setter must be named in the page. Matplotlib's own names,
    # such as get_datalim, are documented by Matplotlib.
    from matplotlib.artist import Artist  # noqa: PLC0415
    from matplotlib.cm import ScalarMappable  # noqa: PLC0415
    from matplotlib.collections import Collection  # noqa: PLC0415

    path = Path(__file__).parents[1] / "doc" / "reference" / "api.rst"
    if not path.exists():
        # The wheel builds copy the tests without the documentation.
        pytest.skip("the documentation is not present")
    page = path.read_text()
    documented = re.findall(r"autosettable:: aquarelle\.(\w+)", page)
    assert documented
    for name in documented:
        cls = getattr(aquarelle, name)
        named = re.search(
            rf"autosettable:: aquarelle\.{name}\n(?:   :members: (.*))?", page
        ).group(1)
        own = {
            m
            for k in cls.__mro__
            if k.__module__.startswith("aquarelle")
            for m in vars(k)
            if m.startswith(("set_", "get_"))
            and callable(getattr(cls, m))
            # A getter whose setter the class takes away, as ContourPaint's shapes.
            and callable(
                getattr(cls, "set_" + m.removeprefix("get_").removeprefix("set_"), None)
            )
            and not any(
                hasattr(base, m) for base in (Artist, ScalarMappable, Collection)
            )
        }
        listed = set(argument_methods(cls)) | set(
            (named or "").replace(" ", "").split(",")
        )
        assert own <= listed, (name, sorted(own - listed))
