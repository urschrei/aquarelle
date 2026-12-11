"""The number of threads that the compiled kernels use."""

from __future__ import annotations

import operator
import sys

#: The most threads that noise, distances, resampling and compositing are
#: computed on; ``None`` for as many as the process may run, up to 8. Set
#: it with :func:`set_threads`. Results do not depend on it.
THREADS: int | None = None


def set_threads(threads: int | None) -> int | None:
    """Set the most threads that aquarelle computes its layers on, and
    return the limit before.

    ``None``, the default, uses as many threads as the process may run, up
    to 8. A number above 8 is used as it is. Figures are the same with any
    number of threads.

    In a pool of processes that each draw figures, call
    ``set_threads(1)`` in each process, for example in the pool's
    ``initializer``, so that the processes do not compete for cores.

    :param threads: the most threads, 1 or more, or ``None``
    """
    global THREADS
    if threads is not None:
        if isinstance(threads, bool):
            msg = f"threads must be a whole number or None, not {threads!r}"
            raise TypeError(msg)
        try:
            threads = operator.index(threads)
        except TypeError:
            msg = f"threads must be a whole number or None, not {threads!r}"
            raise TypeError(msg) from None
        if not 1 <= threads <= sys.maxsize:
            msg = f"threads must be between 1 and {sys.maxsize}, not {threads}"
            raise ValueError(msg)
    previous, THREADS = THREADS, threads
    return previous
