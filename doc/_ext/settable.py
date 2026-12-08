"""The ``autosettable`` directive: a layer's class, with the ``set_`` and
``get_`` methods of the arguments it is made with.

``.. autosettable:: aquarelle.Paint`` documents the class as ``autoclass``
does, with a ``set_`` and ``get_`` method for each argument of its
constructor, and of its bases' constructors, in that order. ``:members:``
names other members; ``...`` in it marks where the arguments' methods go,
at the end if it is not there.
"""

from __future__ import annotations

from docutils.parsers.rst import directives
from sphinx.util.docutils import SphinxDirective

from aquarelle._properties import argument_methods


class AutoSettable(SphinxDirective):
    required_arguments = 1
    option_spec = {"members": directives.unchanged}  # noqa: RUF012 (Sphinx's API)

    def run(self):
        path = self.arguments[0]
        module, _, name = path.rpartition(".")
        cls = getattr(__import__(module, fromlist=[name]), name)
        listed = [m.strip() for m in self.options.get("members", "").split(",")]
        listed = [m for m in listed if m]
        if "..." not in listed:
            listed.append("...")
        at = listed.index("...")
        members = [*listed[:at], *argument_methods(cls), *listed[at + 1 :]]
        text = f".. autoclass:: {path}\n   :members: {', '.join(members)}\n"
        return self.parse_text_to_nodes(text)


def setup(app):
    app.add_directive("autosettable", AutoSettable)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
