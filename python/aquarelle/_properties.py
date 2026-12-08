"""Setters and getters for the arguments a layer is made with.

The arguments of a layer's constructor that set what it paints can be
changed afterwards with a ``set_`` method of the same name, and read with a
``get_`` method, as the properties of Matplotlib's artists are, so that
``artist.set()``, ``artist.update()``, ``plt.setp()`` and ``plt.getp()``
take them too. A change is checked by the code that checks the
constructor's arguments, and paint that depends on it is computed again
when next drawn.
"""

from __future__ import annotations

import inspect
import math
import re
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
from matplotlib.artist import Artist

from aquarelle._raster import MM_PER_INCH, Frame, downsample


def arguments(values: dict) -> dict:
    """Return a constructor's arguments from its ``locals()``, less ``self``
    and ``kwargs``."""
    return {k: v for k, v in values.items() if k not in ("self", "kwargs", "__class__")}


def kept(value):
    """Return a copy of a list or an array, so that changing it later
    changes nothing here; any other value as it is."""
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, list):
        return [kept(v) for v in value]
    return value


def _same_arrays(a, b) -> bool:
    """Whether two arrays are the same, element by element."""
    both = isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
    if not both or a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == object:
        return all(map(same, a.flat, b.flat))
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))


def same(a, b) -> bool:
    """Whether two values are the same, element by element."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return _same_arrays(a, b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def param_docs(doc: str | None) -> dict[str, str]:
    """Return the text of each ``:param name:`` of a docstring, on one line."""
    docs: dict[str, str] = {}
    name = None
    for line in inspect.cleandoc(doc or "").splitlines():
        found = re.match(r":param (\w+):\s*(.*)", line)
        if found:
            name, text = found.groups()
            docs[name] = text
        elif name is not None and line.startswith(" "):
            docs[name] += " " + line.strip()
        else:
            name = None
    return docs


def _accessors(cls: type, name: str, text: str | None):
    """Return a setter and a getter of the constructor's argument ``name``,
    described by ``text``."""

    def setter(self, value) -> None:
        self._configure({name: value})

    def getter(self):
        return kept(self._args[name])

    for method, verb in ((setter, "set"), (getter, "get")):
        method.__name__ = f"{verb}_{name}"
        method.__qualname__ = f"{cls.__qualname__}.{verb}_{name}"
        method.__module__ = cls.__module__
    what = f": {text.rstrip('.')}." if text else ", as the constructor takes it."
    setter.__doc__ = f"Set ``{name}``{what}"
    getter.__doc__ = f"Return ``{name}``."
    return setter, getter


def drawn_dpi(renderer) -> float:
    """Return the pixels per inch ``renderer`` draws images at."""
    return renderer.points_to_pixels(72.0) * renderer.get_image_magnification()


class Antialiased(Artist):
    """An artist drawn from grids of cells, which it averages into the
    figure's pixels where the figure is drawn at a lower resolution than
    the grids', as on screen."""

    #: Whether cells are averaged into pixels; set_antialiased() sets it.
    _antialiased: bool = True

    def set_antialiased(self, antialiased: bool) -> None:
        """Set whether the cells of the paint are averaged into the figure's
        pixels where it is drawn at a lower resolution than ``dpi``, as on
        screen: ``True`` by default. ``False`` leaves the resampling to
        Matplotlib, which samples the cells at each pixel's centre and does
        not average those between, so the grain looks rougher than at
        ``dpi``."""
        if not isinstance(antialiased, (bool, np.bool_)):
            msg = f"antialiased must be True or False, not {antialiased!r}"
            raise TypeError(msg)
        self._antialiased = bool(antialiased)
        self.stale = True

    def get_antialiased(self) -> bool:
        """Return whether the cells of the paint are averaged into pixels."""
        return self._antialiased

    def _averaged(
        self,
        images: list[tuple[np.ndarray, Frame]],
        renderer,
        place: tuple[float, float, float] | None = None,
    ) -> list[tuple[np.ndarray, Frame]]:
        """Return RGBA images and their frames averaged onto the pixels
        ``renderer`` draws, where those are larger than the images' cells
        and the artist is antialiased; others as they are.

        ``place`` gives where the frames' origin lands, ``(x, y)`` in
        display units, and the display units to a millimetre: the averaged
        cells then start on a pixel's edge, so that Matplotlib draws each
        on one pixel and does not blur it into the next. ``None`` keeps
        each frame's corner, for an image stretched over its own box.
        """
        if not self._antialiased:
            return images
        pixel = MM_PER_INCH / drawn_dpi(renderer)
        out = []
        for rgba, frame in images:
            if pixel <= frame.cell * (1 + 1e-9):
                out.append((rgba, frame))
                continue
            corner = None
            if place is not None:
                x0, y0, per_mm = place
                # Pixels in display units: points in a vector backend.
                size = pixel * per_mm
                left = math.floor((x0 + frame.xmin * per_mm) / size + 1e-6)
                top = math.ceil((y0 + frame.ymax * per_mm) / size - 1e-6)
                corner = ((left * size - x0) / per_mm, (top * size - y0) / per_mm)
            out.append(downsample(rgba, frame, pixel, corner))
        return out


class Settable(Artist):
    """A Matplotlib artist with a setter and a getter for each argument of
    its constructor that sets what it draws.

    A subclass names those arguments in ``_settable``; its ``set_`` and
    ``get_`` methods are made when the class is, described by the
    ``:param:`` fields of its docstring and those of its bases. Its
    ``_check`` checks the arguments, and ``_changed`` forgets what depends
    on those that changed.
    """

    #: Arguments of the constructor that get a ``set_`` and a ``get_`` method.
    _settable: tuple[str, ...] = ()
    #: Classes whose docstrings describe arguments this one passes on.
    _described_by: tuple[type, ...] = ()
    #: The constructor's arguments, as the getters return them.
    _args: Mapping = MappingProxyType({})
    #: Changes held back while several properties are set at once.
    _pending: dict | None = None

    def __init_subclass__(cls, **kwargs) -> None:
        docs: dict[str, str] = {}
        for source in (*reversed(cls._described_by), *reversed(cls.__mro__)):
            docs.update(param_docs(source.__doc__))
        for name in cls.__dict__.get("_settable", ()):
            setter, getter = _accessors(cls, name, docs.get(name))
            setattr(cls, setter.__name__, setter)
            setattr(cls, getter.__name__, getter)
        # Matplotlib's own: the signature and docstring of set() list the
        # setters.
        super().__init_subclass__(**kwargs)

    def _check(self, args: dict) -> dict:
        """Check the constructor's arguments ``args``, as the getters give
        them, and return the attributes they set. Values the getters give
        in another form, such as the seed drawn for ``seed=None``, are put
        in ``args``."""
        raise NotImplementedError

    def _changed(self, changed: set[str]) -> None:
        """Forget what depends on the attributes ``changed``."""

    def _configure(self, changes: dict) -> None:
        """Change the constructor's arguments, as named in ``changes``."""
        if self._pending is not None:
            self._pending.update(changes)
        else:
            self._apply(changes)

    def _apply(self, changes: dict) -> None:
        """Check the arguments with ``changes``, as the constructor does,
        and take them up; if they are refused, nothing changes."""
        args = {**self._args, **{k: kept(v) for k, v in changes.items()}}
        attrs = self._check(args)
        changed = {k for k, v in attrs.items() if not same(v, getattr(self, k, None))}
        self._args = args
        vars(self).update(attrs)
        if changed:
            self._changed(changed)
            self.stale = True

    def _update_props(self, props: dict, errfmt: str):
        # Matplotlib's set(), update() and setp() come here. Arguments set
        # together are checked together, so that new shapes can come with
        # a colour for each, and a refused value changes none of them.
        # Matplotlib's stub leaves out _update_props.
        if self._pending is not None:
            return super()._update_props(props, errfmt)  # ty: ignore[missing-attribute]
        self._pending = {}
        try:
            out = super()._update_props(props, errfmt)  # ty: ignore[missing-attribute]
            changes = self._pending
        finally:
            del self._pending
        if changes:
            self._apply(changes)
        return out


def argument_methods(cls: type) -> list[str]:
    """Return ``set_`` and ``get_`` for each argument of ``cls`` and of its
    bases that has both, in the order of their constructors: the methods
    that change and read the arguments a layer was made with."""
    names: list[str] = []
    for klass in cls.__mro__:
        if not issubclass(klass, Settable) or "__init__" not in vars(klass):
            continue
        for name in inspect.signature(klass.__init__).parameters:
            if name in names:
                continue
            methods = [getattr(cls, f"{p}_{name}", None) for p in ("set", "get")]
            if all(callable(m) for m in methods):
                names.append(name)
    return [f"{p}_{name}" for name in names for p in ("set", "get")]
