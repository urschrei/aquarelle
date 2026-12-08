"""The type information that aquarelle ships."""

import ast
import inspect
from pathlib import Path

import aquarelle
from aquarelle import _core

PACKAGE = Path(aquarelle.__file__).parent


def stub_signatures() -> dict[str, list[tuple[str, bool]]]:
    """Return each name of the stub, with its parameters and whether each
    has a default; a class's methods as ``Class.method``."""
    tree = ast.parse((PACKAGE / "_core.pyi").read_text())

    def parameters(function: ast.FunctionDef) -> list[tuple[str, bool]]:
        args = function.args.args
        defaults = [False] * (len(args) - len(function.args.defaults))
        defaults += [True] * len(function.args.defaults)
        return [
            (a.arg, d) for a, d in zip(args, defaults, strict=True) if a.arg != "self"
        ]

    found = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            found[node.name] = parameters(node)
        elif isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef):
                    name = (
                        node.name
                        if method.name == "__init__"
                        else f"{node.name}.{method.name}"
                    )
                    found[name] = parameters(method)
    return found


def module_signatures() -> dict[str, list[tuple[str, bool]]]:
    """Return the same for the compiled extension."""

    def parameters(function) -> list[tuple[str, bool]]:
        return [
            (p.name, p.default is not p.empty)
            for p in inspect.signature(function).parameters.values()
            if p.name != "self"
        ]

    found = {}
    for name in dir(_core):
        value = getattr(_core, name)
        if name.startswith("_") or not callable(value):
            continue
        found[name] = parameters(value)
        if isinstance(value, type):
            for method, function in vars(value).items():
                if not method.startswith("_") and callable(function):
                    found[f"{name}.{method}"] = parameters(function)
    return found


def test_the_package_is_marked_as_typed():
    assert (PACKAGE / "py.typed").is_file()


def test_the_stub_matches_the_extension():
    assert stub_signatures() == module_signatures()


def public_callables():
    for name in aquarelle.__all__:
        value = getattr(aquarelle, name)
        if inspect.isfunction(value):
            yield name, value
        elif isinstance(value, type) and not issubclass(value, Warning):
            yield name, value.__init__


def test_every_public_argument_is_annotated():
    missing = [
        f"{name}({p.name})"
        for name, function in public_callables()
        for p in inspect.signature(function).parameters.values()
        if p.annotation is p.empty and p.name != "self" and p.kind is not p.VAR_KEYWORD
    ]
    assert missing == []
