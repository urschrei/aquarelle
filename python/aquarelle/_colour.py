"""Colours as ggwatercolor handles them (``colour.R``).

R converts between sRGB and CIE L*a*b* with ``grDevices::convertColor()``,
whose D65 white point is x = 0.3137, y = 0.3291. The constants below are
R's own, to 17 significant digits, so greys match R's.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from matplotlib.colors import Colormap, ListedColormap, to_rgba_array

# Linear sRGB to XYZ, and its inverse as R's solve() computes it; row-major,
# so that xyz = rgb @ _M.
_M = np.array(
    [
        [0.41682134188531705, 0.21492350440961661, 0.019538500400874251],
        [0.35657671707797467, 0.71315343415594934, 0.11885890569265833],
        [0.17980765358608541, 0.071923061434434166, 0.94698697555338329],
    ]
)
_M_INV = np.array(
    [
        [3.2065205171444631, -0.97198254620123192, 0.055838338593097898],
        [-1.5210417837736554, 1.8812686516084871, -0.20474057484135894],
        [-0.49331084879145587, 0.041672484599589332, 1.0609284332688589],
    ]
)
_WHITE = (0.95320571254937703, 1.0, 1.0853843816469158)
_EPSILON = 216 / 24389
_KAPPA = 24389 / 27


def r_bytes(x: np.ndarray) -> np.ndarray:
    """Scale values in [0, 1] to bytes, rounding as R's ``rgb()`` does.

    Like ``rgb()``, refuses values outside [0, 1], NaN included.
    """
    x = np.asarray(x, dtype=np.float64)
    if not np.all((x >= 0) & (x <= 1)):
        msg = "colour intensities must lie in [0, 1]"
        raise ValueError(msg)
    return np.floor(255 * x + 0.5).astype(np.uint8)


def colour_bytes(colours: Iterable) -> np.ndarray:
    """Return an ``(n, 3)`` array of the colours' red, green and blue bytes."""
    rgba = to_rgba_array(list(colours) if not isinstance(colours, str) else [colours])
    return np.rint(rgba[:, :3] * 255).astype(np.uint8)


# The C library's pow(), as R's ^ uses; NumPy's vectorised power can differ
# in the last bit.
_pow = np.vectorize(math.pow, otypes=[np.float64])


def _product(a: np.ndarray, m: np.ndarray) -> np.ndarray:
    # Sums in the order reference BLAS uses, as R's %*% does.
    return np.column_stack(
        [a[:, 0] * m[0, j] + a[:, 1] * m[1, j] + a[:, 2] * m[2, j] for j in range(3)]
    )


def grey_bytes(rgb: np.ndarray) -> np.ndarray:
    """Replace ``(n, 3)`` sRGB bytes by greys of the same CIE L* lightness."""
    srgb = np.asarray(rgb, dtype=np.float64).reshape(-1, 3) / 255
    linear = np.where(srgb < 0.04045, srgb / 12.92, _pow((srgb + 0.055) / 1.055, 2.4))
    y = _product(linear, _M)[:, 1] / _WHITE[1]
    with np.errstate(invalid="ignore"):
        fy = np.where(
            y <= _EPSILON, (_KAPPA * y + 16) / 116, _pow(np.maximum(y, 0), 1 / 3)
        )
    lightness = 116 * fy - 16

    # Back from L*a*b* with a = b = 0.
    with np.errstate(invalid="ignore"):
        yr = np.where(
            lightness < _KAPPA * _EPSILON,
            lightness / _KAPPA,
            _cube((lightness + 16) / 116),
        )
    f = (np.where(yr <= _EPSILON, _KAPPA * yr, lightness) + 16) / 116
    f3 = _cube(f)
    r = np.where(f3 <= _EPSILON, (116 * f - 16) / _KAPPA, f3)
    xyz = np.column_stack([r * _WHITE[0], yr * _WHITE[1], r * _WHITE[2]])

    rgb_lin = _product(xyz, _M_INV)
    with np.errstate(invalid="ignore"):
        encoded = np.where(
            rgb_lin <= 0.0031308,
            12.92 * rgb_lin,
            1.055 * (np.sign(rgb_lin) * _pow(np.abs(rgb_lin), 1 / 2.4)) - 0.055,
        )
    encoded = np.clip(np.round(encoded, 5), 0, 1)
    return r_bytes(encoded)


def _cube(x: np.ndarray) -> np.ndarray:
    return x * x * x


def to_grey(colours: Iterable) -> list[str]:
    """Return opaque greys, as hex strings, with the colours' CIE L* lightness."""
    grey = grey_bytes(colour_bytes(colours))
    return [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in grey]


def faded_cmap(
    cmap: Colormap,
    opacity: float,
    *,
    grey: bool = False,
    fade: float = 0.0,
    clear_below: float | None = None,
) -> Colormap:
    """Return the colours of ``cmap``, its extremes included, with their
    opacities multiplied by ``opacity``, in greys of the same lightness if
    ``grey``.

    :param fade: the share of the colormap, from its start, over which the
        colours fade in from clear, as painted densities do; 0 for none.
        The extremes do not fade
    :param clear_below: the share of the colormap below which the colours
        are clear, as painted densities with an edge are; ``None`` for none
    """

    def faded(colours) -> np.ndarray:
        rgba = to_rgba_array(colours)
        if grey:
            rgba[:, :3] = to_rgba_array(to_grey(rgba[:, :3]))[:, :3]
        rgba[:, 3] *= opacity
        return rgba

    under, over, bad = faded([cmap.get_under(), cmap.get_over(), cmap.get_bad()])
    colours = faded(cmap(np.arange(cmap.N)))
    if fade > 0:
        share = np.linspace(0, 1, cmap.N)
        colours[:, 3] *= np.clip(share / fade, 0, 1)
    if clear_below is not None:
        colours[np.linspace(0, 1, cmap.N) <= clear_below, 3] = 0
    out = ListedColormap(colours, name=cmap.name)
    return out.with_extremes(under=under, over=over, bad=bad)
