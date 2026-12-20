"""Text painted in watercolour."""

import io
import itertools
from typing import Any

import matplotlib as mpl
import numpy as np
import pytest
import shapely
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.path import Path
import matplotlib.transforms as mtransforms
from matplotlib.transforms import IdentityTransform

import aquarelle
from aquarelle import Lettering
from aquarelle._text import glyphs

mpl.use("agg")
import matplotlib.pyplot as plt

FONT = FontProperties(family="DejaVu Sans", size=12)
LABEL = "Gravesend (gy)"
DPI = 288
PER_POINT = DPI / 72


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def page(xlim=(0, 1), ylim=(0, 1)):
    """Return a figure whose axes fill it, with no frame."""
    fig = plt.figure(figsize=(3, 3), dpi=DPI)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=xlim, ylim=ylim)
    ax.set_axis_off()
    return fig, ax


def ink(fig, level=0.5) -> tuple[np.ndarray, np.ndarray]:
    """Return the box of the dark pixels, (left, right, top, bottom) in
    pixels, and which pixels are dark."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI)
    buf.seek(0)
    dark = plt.imread(buf)[..., 0] < level
    rows, cols = np.nonzero(dark)
    return np.array([cols.min(), cols.max(), rows.min(), rows.max()]), dark


def draw_shape(fig, ax, shape, at=(0.5, 0.5)):
    """Draw polygons in mm from ``at`` in plain ink."""
    per_mm = DPI / 25.4
    origin = np.asarray(ax.transData.transform(at))
    for polygon in shape.geoms:
        rings = [polygon.exterior, *polygon.interiors]
        xy = [np.asarray(r.coords) * per_mm + origin for r in rings]
        codes = [
            [Path.MOVETO] + [Path.LINETO] * (len(r) - 2) + [Path.CLOSEPOLY] for r in xy
        ]
        path = Path(np.vstack(xy), np.concatenate(codes))
        fig.add_artist(
            PathPatch(path, transform=IdentityTransform(), color="k", linewidth=0)
        )


ALIGNMENTS = list(
    itertools.product(
        ["left", "center", "right"],
        ["bottom", "baseline", "center", "center_baseline", "top"],
        ["default", "anchor"],
    )
)


@pytest.mark.parametrize(("ha", "va", "mode"), ALIGNMENTS)
@pytest.mark.parametrize("rotation", [0, 30, 200])
def test_letters_are_where_matplotlib_sets_them(ha, va, mode, rotation):
    fig, ax = page()
    ax.text(
        0.5,
        0.5,
        LABEL,
        fontproperties=FONT,
        ha=ha,
        va=va,
        rotation=rotation,
        rotation_mode=mode,
        color="k",
    )
    want, _ = ink(fig)
    fig, ax = page()
    draw_shape(fig, ax, glyphs(LABEL, FONT, ha, va, float(rotation), mode))
    got, _ = ink(fig)
    # Matplotlib hints its letters to the pixels, which moves their edges.
    assert np.abs(got - want).max() <= 0.6 * PER_POINT


def test_painted_letters_are_where_matplotlibs_are():
    fig, ax = page()
    ax.text(0.5, 0.5, LABEL, fontsize=24, ha="center", va="center", color="k")
    want, _ = ink(fig)
    fig, ax = page()
    ax.add_artist(
        Lettering(0.5, 0.5, LABEL, fontsize=24, ha="center", va="center", seed=1)
    )
    got, _ = ink(fig, level=0.8)
    # Paint strays from the letters' edges by up to about wobble, 0.4 mm.
    assert np.abs(got - want).max() <= 0.6 * DPI / 25.4


def test_letters_keep_their_size_on_the_page():
    sizes = []
    for xlim in ((0, 1), (0, 10)):
        fig, ax = page(xlim=xlim)
        ax.add_artist(Lettering(xlim[1] / 2, 0.5, "Size", fontsize=20, seed=1))
        box, _ = ink(fig, level=0.8)
        sizes.append(box[1] - box[0])
    assert sizes[0] == pytest.approx(sizes[1], abs=2)


def test_letters_turn_with_their_rotation():
    boxes = []
    for rotation in (0, 90):
        fig, ax = page()
        ax.add_artist(
            Lettering(0.5, 0.5, "Turned", fontsize=24, rotation=rotation, seed=1)
        )
        (left, right, top, bottom), _ = ink(fig, level=0.8)
        boxes.append((right - left, bottom - top))
    np.testing.assert_allclose(boxes[1], boxes[0][::-1], atol=0.5 * DPI / 25.4)


def test_text_leaves_the_limits_alone():
    _, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    limits = ax.dataLim.frozen()
    ax.add_artist(Lettering([5, 9], [5, 9], "far", seed=1))
    aquarelle.relim(ax)
    np.testing.assert_array_equal(ax.dataLim.get_points(), limits.get_points())


def test_each_label_takes_its_own_settings():
    lettering = Lettering(
        [0, 1, 2],
        [0, 0, 0],
        ["a", "b", "c"],
        color=["red", "green", "blue"],
        fontsize=[8, 12, 20],
        rotation=[0, 45, 90],
        seed=1,
    )
    areas = shapely.area(lettering._glyphs)
    assert len(areas) == 3
    assert lettering._colours == ["#ff0000", "#008000", "#0000ff"]


def test_one_string_labels_every_anchor():
    lettering = Lettering([0, 1, 2], [0, 1, 2], "x", seed=1)
    assert len(lettering._glyphs) == 3


def test_labels_at_nan_and_empty_labels_are_not_painted():
    lettering = Lettering([0, np.nan, 2, 3], [0, 1, 2, 3], ["a", "b", "", " "], seed=1)
    assert len(lettering._glyphs) == 1
    assert len(lettering._shapes) == 1


def test_mathtext_is_set():
    plain = glyphs("x2", FONT, "left", "baseline", 0.0, "default")
    math = glyphs("$x^2$", FONT, "left", "baseline", 0.0, "default")
    assert not math.is_empty
    assert not math.equals(plain)


def test_an_escaped_dollar_is_a_dollar():
    shape = glyphs(r"\$5", FONT, "left", "baseline", 0.0, "default")
    assert shape.equals(glyphs("$5", FONT, "left", "baseline", 0.0, "default"))


def test_the_font_is_the_one_asked_for():
    regular = Lettering(0, 0, "Bold", fontsize=20, seed=1)._glyphs[0]
    bold = Lettering(0, 0, "Bold", fontsize=20, fontweight="bold", seed=1)._glyphs[0]
    serif = Lettering(0, 0, "Bold", fontsize=20, fontfamily="serif", seed=1)._glyphs[0]
    pattern = Lettering(0, 0, "Bold", fontsize=20, fontproperties="serif", seed=1)
    assert bold.area > regular.area
    assert not serif.equals(regular)
    assert pattern._glyphs[0].equals(serif)


def test_named_sizes_are_matplotlibs():
    small = Lettering(0, 0, "x", fontsize="small", seed=1)._glyphs[0]
    want = FontProperties(size="small").get_size_in_points()
    sized = Lettering(0, 0, "x", fontsize=want, seed=1)._glyphs[0]
    assert small.equals(sized)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"text": "two\nlines"}, ValueError, "one line"),
        ({"text": 5}, TypeError, "strings"),
        ({"text": ["a", "b"]}, ValueError, "one value per shape"),
        ({"ha": "middle"}, ValueError, "ha"),
        ({"va": "middle"}, ValueError, "va"),
        ({"rotation_mode": "xtick"}, ValueError, "rotation_mode"),
        ({"rotation": "diagonal"}, ValueError, "rotation"),
        ({"rotation": np.inf}, ValueError, "rotation"),
        ({"fontsize": -2}, ValueError, "fontsize"),
        ({"fontsize": "huge-ish"}, ValueError, "fontsize"),
        ({"fontweight": "heavyish"}, ValueError, "heavyish"),
        ({"fontproperties": 3}, TypeError, "fontproperties"),
        ({"y": [0, 1]}, ValueError, "same length"),
    ],
)
def test_bad_arguments_are_refused(kwargs, error, match):
    args: dict[str, Any] = {"x": 0, "y": 0, "text": "a", **kwargs}
    with pytest.raises(error, match=match):
        Lettering(**args)


def test_rotation_takes_matplotlibs_words():
    vertical = Lettering(0, 0, "ab", rotation="vertical", seed=1)._glyphs[0]
    turned = Lettering(0, 0, "ab", rotation=450, seed=1)._glyphs[0]
    assert vertical.equals(turned)


@pytest.mark.parametrize(
    ("fontsize", "wobble", "wobble_size"),
    [
        (9, 0.025, 0.15625),
        (36, 0.1, 0.625),
        (48, 0.1, 0.625),
        ([9, 36], 0.025, 0.15625),
    ],
)
def test_auto_edges_stray_in_proportion_to_small_text(fontsize, wobble, wobble_size):
    lettering = Lettering([0, 1], [0, 1], "ab", fontsize=fontsize, seed=1)
    assert lettering._settings["wobble"] == pytest.approx(wobble)
    assert lettering._settings["wobble_size"] == pytest.approx(wobble_size)
    assert plt.getp(lettering, "wobble") == plt.getp(lettering, "wobble_size") == "auto"


def test_edges_given_are_kept():
    lettering = Lettering(0, 0, "ab", fontsize=9, wobble=0.3, wobble_size=1, seed=1)
    assert lettering._settings["wobble"] == 0.3
    assert lettering._settings["wobble_size"] == 1


def test_auto_edges_take_the_smallest_label_that_is_painted():
    lettering = Lettering([0, np.nan], [0, 0], "ab", fontsize=[18, 9], seed=1)
    assert lettering._settings["wobble"] == pytest.approx(0.05)


@pytest.mark.parametrize("name", ["wobble", "wobble_size"])
def test_an_edge_that_is_not_auto_or_a_number_is_refused(name):
    rough: dict[str, Any] = {name: "rough"}
    with pytest.raises(ValueError, match=name):
        Lettering(0, 0, "ab", **rough)


def overlap(**settings: Any) -> float:
    """Return how much painted 7 pt text and Matplotlib's overlap: the
    share of their dark pixels that both have."""
    fig, ax = page()
    ax.text(0.05, 0.5, LABEL, fontsize=7, color="k")
    _, want = ink(fig, level=0.75)
    fig, ax = page()
    ax.add_artist(Lettering(0.05, 0.5, LABEL, fontsize=7, seed=1, **settings))
    _, got = ink(fig, level=0.75)
    return (want & got).sum() / (want | got).sum()


def test_small_letters_keep_their_shapes():
    # Drawn at 288 dpi, the letters' edges are a large share of their pixels.
    auto = overlap()
    assert auto > 0.45
    assert auto > overlap(wobble=0.4, wobble_size=2.5) + 0.1


def test_text_paints_on_the_axes_and_leaves_their_limits_and_legend():
    _, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    limits = ax.get_xlim(), ax.get_ylim()
    painted = aquarelle.text(ax, [5, 9], [5, 9], "far", label="far", seed=1)
    assert isinstance(painted, Lettering)
    assert painted in ax.get_children()
    assert (ax.get_xlim(), ax.get_ylim()) == limits
    assert ax.get_legend_handles_labels() == ([], [])


def test_text_takes_matplotlibs_text_colour():
    _, ax = plt.subplots()
    with plt.rc_context({"text.color": "#253171"}):
        painted = aquarelle.text(ax, 0, 0, "ink", seed=1)
    assert painted._colours == ["#253171"]
    assert aquarelle.text(ax, 0, 0, "ink", "red", seed=1)._colours == ["#ff0000"]


def test_text_in_axes_coordinates_and_offset_in_points_is_matplotlibs():
    def place(fig, ax, draw):
        offset = mtransforms.offset_copy(ax.transAxes, fig, x=12, y=-6, units="points")
        draw(0.25, 0.75, offset)

    fig, ax = page(xlim=(0, 7), ylim=(-3, 3))
    place(fig, ax, lambda x, y, t: ax.text(x, y, "Placed", transform=t, color="k"))
    want, _ = ink(fig)
    fig, ax = page(xlim=(0, 7), ylim=(-3, 3))
    place(
        fig,
        ax,
        lambda x, y, t: aquarelle.text(ax, x, y, "Placed", "k", transform=t, seed=1),
    )
    got, _ = ink(fig, level=0.8)
    assert np.abs(got - want).max() <= 0.6 * DPI / 25.4


def test_each_label_takes_its_own_alignment():
    left, right = Lettering(
        [0, 0], [0, 0], "ab", ha=["left", "right"], va=["bottom", "top"], seed=1
    )._glyphs
    x0, y0, _, _ = left.bounds
    _, _, x1, y1 = right.bounds
    assert x0 >= 0 and y0 >= 0
    assert x1 <= 0 and y1 <= 0
