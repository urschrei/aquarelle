"""Setters and getters: changing a layer after it is made."""

import inspect
import io
import pickle

import matplotlib as mpl
import numpy as np
import pytest
import shapely
from matplotlib.animation import AbstractMovieWriter, FuncAnimation
from matplotlib.font_manager import FontProperties

import aquarelle
from aquarelle import (
    Brush,
    ContourPaint,
    DensityPaint,
    Dots,
    Elevation,
    Hachure,
    Lettering,
    MeshPaint,
    Paint,
    Paper,
    Smooth,
    Wash,
)
from aquarelle._properties import same

mpl.use("agg")
import matplotlib.pyplot as plt

SHAPES = [shapely.box(0, 0, 1, 1), shapely.Point(2, 2).buffer(0.7)]
OTHER_SHAPES = np.array(
    [shapely.box(0.5, 0.5, 2, 1.5), shapely.Point(1, 2.2).buffer(0.5)], dtype=object
)
LINES = [
    np.array([[0, 0], [1, 1], [2, 0.5]]),
    np.array([[0, 2], [1.5, 2.5], [2.7, 2.7]]),
]
X, Y = np.array([0.2, 1, 1.8, 2.5]), np.array([0.5, 2, 1, 2.6])
DX = np.array([0.5, 1.0, 1.2, 2.0, 2.5, 1.5])
DY = np.array([0.5, 1.0, 0.8, 2.0, 2.6, 1.5])
LINE = np.column_stack([np.linspace(0, 3, 20), 0.5 + 0.6 * np.linspace(0, 3, 20)])
UP = np.array([0, 0.4])
BAND = shapely.Polygon(np.r_[LINE + UP, LINE[::-1] - UP])


def hills(n=40, height=300.0):
    """Return a hill on a slope, on a grid 3 km wide."""
    x = np.linspace(0, 3000, n)
    xx, yy = np.meshgrid(x, x[::-1])
    z = height * np.exp(-((xx - 1200) ** 2 + (yy - 1600) ** 2) / 5e5) + 0.02 * xx
    return Elevation(z, (0, 0, 3000, 3000))


HILLS, OTHER_HILLS = hills(), hills(height=600)


def grid(rows=2, cols=2, size=1.5):
    """Return the corners of a grid of square cells from the origin."""
    x, y = np.meshgrid(np.arange(cols + 1) * size, np.arange(rows + 1) * size)
    return np.dstack([x, y])


#: Each artist, made with its defaults but a fixed seed and a coarse grid,
#: or with the arguments given.
MAKERS = {
    "paint": lambda **kw: Paint(**{"shapes": SHAPES, "seed": 1, "dpi": 40, **kw}),
    "wash": lambda **kw: Wash(**{"shapes": SHAPES, "seed": 1, "dpi": 40, **kw}),
    "brush": lambda **kw: Brush(**{"lines": LINES, "seed": 1, "dpi": 40, **kw}),
    "dots": lambda **kw: Dots(**{"x": X, "y": Y, "seed": 1, "dpi": 40, **kw}),
    "lettering": lambda **kw: Lettering(
        **{
            "x": X,
            "y": Y,
            "text": ["Ab", "cd", "Ef", "gh"],
            "fontsize": 24,
            "rotation": 30,
            "seed": 1,
            "dpi": 40,
            **kw,
        }
    ),
    "smooth": lambda **kw: Smooth(
        **{"line": LINE, "band": BAND, "seed": 1, "dpi": 40, **kw}
    ),
    "contours": lambda **kw: ContourPaint(
        **{
            "bands": SHAPES,
            "color": ["#B9794F", "#4E9DB5"],
            "levels": [0, 1, 2],
            "seed": 1,
            "dpi": 40,
            **kw,
        }
    ),
    "mesh": lambda **kw: MeshPaint(
        **{"coordinates": grid(), "seed": 1, "dpi": 40, **kw}
    ),
    "density": lambda **kw: DensityPaint(
        **{"x": DX, "y": DY, "seed": 1, "dpi": 40, **kw}
    ),
    "hachure": lambda **kw: Hachure(**{"elevation": HILLS, "seed": 1, **kw}),
    "paper": lambda **kw: Paper(**{"dpi": 40, **kw}),
}
LIMITS = {"hachure": (0, 3000), "paper": None}

PAINT_CASES = [
    ("color", "#253171"),
    ("color", ["red", "blue"]),
    ("opacity", 0.8),
    ("opacity", [0.2, 0.9]),
    ("merge", True),
    ("blend", "multiply"),
    ("monochrome", True),
    ("pooling", 0.6),
    ("pooling_size", 4),
    ("rim", 0.6),
    ("rim_width", 1),
    ("wobble", 0.9),
    ("wobble_size", 1),
    ("granulation", 0),
    ("grain_size", 2),
    ("dpi", 60),
    ("dpi", "figure"),
    ("max_cells", 2e5),
    ("seed", 9),
    ("antialiased", False),
]
STROKE_CASES = [
    ("rim", 0.6),
    ("rim_width", 1),
    ("wobble", 0.5),
    ("wobble_size", 1),
    ("granulation", 0),
    ("grain_size", 2),
    ("monochrome", True),
    ("dpi", 60),
    ("max_cells", 2e5),
    ("seed", 9),
    ("antialiased", False),
]
CASES = {
    "paint": [("shapes", OTHER_SHAPES), *PAINT_CASES, ("shared_edges", False)],
    "wash": [
        ("shapes", OTHER_SHAPES),
        ("color", "#253171"),
        ("opacity", [0.3, 0.9]),
        ("width", 2),
        ("direction", "both"),
        ("tuck", 2),
        ("mask", np.array([shapely.box(1, 1, 3, 3)], dtype=object)),
        ("mask_tolerance", 1),
        ("monochrome", True),
        ("fade", 1),
        ("roughness", 0.2),
        ("reach_size", 3),
        ("granulation", 0.1),
        ("grain_size", 2),
        ("dpi", 50),
        ("max_cells", 2e5),
        ("seed", 9),
        ("antialiased", False),
    ],
    "brush": [
        ("lines", [LINES[1], LINES[0] + 0.3]),
        ("color", ["#253171", "#B9794F"]),
        ("opacity", 0.4),
        ("width", [1, 2.5]),
        ("width_variation", 0),
        ("variation_size", 5),
        ("taper", 1),
        ("pigment_variation", 0.5),
        ("dry_brush", 0.5),
        *STROKE_CASES,
    ],
    "dots": [
        ("color", ["red", "blue", "#253171", "#28706B"]),
        ("opacity", 0.9),
        ("size", [1, 2, 3, 4]),
        *PAINT_CASES[4:],
    ],
    "lettering": [
        ("text", ["Xy", "Zw", "Q", "R"]),
        ("color", ["red", "blue", "#253171", "#28706B"]),
        ("opacity", 0.4),
        ("fontsize", [12, 16, 20, 30]),
        ("fontfamily", "serif"),
        ("fontweight", "bold"),
        ("fontstyle", "italic"),
        ("fontproperties", FontProperties(family="serif", weight="bold")),
        ("ha", "right"),
        ("va", "top"),
        ("rotation", [0, 45, 90, 180]),
        ("rotation_mode", "anchor"),
        *PAINT_CASES[4:],
    ],
    "smooth": [
        ("line", LINE[::2] + UP),
        ("band", None),
        ("color", "#B9794F"),
        ("opacity", 0.6),
        ("band_opacity", 0.5),
        ("width", 2.5),
        ("band_color", "#D9B25A"),
        ("key_band", False),
        *[case for case in PAINT_CASES if case[0] not in ("color", "opacity", "merge")],
    ],
    "contours": [
        ("color", ["#253171", "#D9B25A"]),
        ("opacity", [0.9, 0.2]),
        ("wobble", 0.9),
        ("monochrome", True),
        ("seed", 9),
    ],
    "mesh": [
        ("coordinates", grid(1, 3, 1.0)),
        ("color", ["#253171", "#D9B25A", "#B9794F", "#28706B"]),
        ("opacity", np.array([[0.9, 0.2], [0.4, 0.6]])),
        ("wobble", 0.9),
        ("monochrome", True),
        ("seed", 9),
    ],
    "density": [
        ("x", DX + 0.4),
        ("y", DY[::-1]),
        ("weights", [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]),
        ("radius", 3),
        ("vmax", 0.5),
        ("opacity", 0.4),
        ("fade", 0.5),
        ("edge", 0.2),
        ("rim", 0.8),
        ("rim_width", 2),
        ("pooling", 0.6),
        ("pooling_size", 4),
        ("wobble", 1.5),
        ("wobble_size", 2),
        ("granulation", 0),
        ("grain_size", 2),
        ("monochrome", True),
        ("dpi", 60),
        ("max_cells", 2e5),
        ("seed", 9),
        ("antialiased", False),
    ],
    "hachure": [
        ("elevation", OTHER_HILLS),
        ("color", "#253171"),
        ("opacity", 0.4),
        ("crs", "EPSG:2157"),
        ("linewidth", (0.3, 1.2)),
        ("separation", 0.8),
        ("min_slope", 1),
        ("steep_slope", 20),
        ("exaggeration", "auto"),
        ("light", 315),
        ("light_strength", 1),
        ("mask", np.array([shapely.box(0, 0, 1500, 1500)], dtype=object)),
        ("clip", np.array([shapely.Point(1500, 1500).buffer(1200)], dtype=object)),
        ("smoothing", 1),
        ("min_length", 3),
        ("monochrome", True),
        ("seed", 9),
    ],
    "paper": [
        ("color", "warm"),
        ("texture", 0.5),
        ("grain_size", 1),
        ("dpi", 30),
        ("seed", 4),
        ("antialiased", False),
    ],
}

#: The constructor's arguments a property sets, where they differ from it.
ARGUMENTS = {
    "offsets": lambda value: {"x": value[:, 0], "y": value[:, 1]},
}


def constructor_args(kind, name, value) -> dict:
    return ARGUMENTS.get(name, lambda value: {name: value})(value)


ALL_CASES = [
    pytest.param(kind, name, value, id=f"{kind}-{name}-{i}")
    for kind, cases in CASES.items()
    for i, (name, value) in enumerate(cases)
]


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def on_axes(kind, artist):
    """Return a figure with ``artist`` on it, its limits fixed."""
    fig = plt.figure(figsize=(3, 2.5), dpi=40)
    if kind == "paper":
        fig.add_artist(artist)
        return fig
    ax = fig.add_subplot()
    ax.add_artist(artist)
    lo, hi = LIMITS.get(kind, (-0.5, 3.5))
    ax.set(xlim=(lo, hi), ylim=(lo, hi))
    return fig


def render(fig) -> np.ndarray:
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)
    return plt.imread(buf)


def test_every_setter_is_tested():
    for kind, cases in CASES.items():
        names = set(type(MAKERS[kind]()).set.__signature__.parameters) - {"self"}
        # Matplotlib's own, and those of colours mapped from values, which
        # test_mapping.py tests.
        own = {
            name
            for name in names
            if not hasattr(mpl.artist.Artist, f"set_{name}")
            and not hasattr(mpl.cm.ScalarMappable, f"set_{name}")
        }
        tested = {name for name, _ in cases}
        if kind in ("contours", "mesh"):
            # Paint's own, tested as Paint's.
            assert tested < own
        else:
            assert own - {"offsets"} == tested, kind


@pytest.mark.parametrize(("kind", "name", "value"), ALL_CASES)
def test_a_setting_reads_back_as_set(kind, name, value):
    if name == "crs":
        pytest.importorskip("pyproj")
    artist = MAKERS[kind]()
    artist.set(**{name: value})
    assert same(getattr(artist, f"get_{name}")(), value)


@pytest.mark.parametrize(("kind", "name", "value"), ALL_CASES)
def test_setting_paints_as_making_with_it(kind, name, value):
    if name == "crs":
        pytest.importorskip("pyproj")
    changed = MAKERS[kind]()
    fig = on_axes(kind, changed)
    before = render(fig)
    getattr(changed, f"set_{name}")(value)
    assert changed.stale
    want = render(on_axes(kind, MAKERS[kind](**constructor_args(kind, name, value))))
    np.testing.assert_array_equal(render(fig), want)
    unseen = (kind, name) in UNSEEN or name in UNSEEN_ANYWHERE
    if not unseen and not same(value, "figure"):
        assert not np.array_equal(before, want)


#: Settings that change nothing drawn here: shared edges of shapes that are
#: apart, a mask's tolerance with no mask, a dry brush with no pigment
#: variation, blending the band and line, which are painted apart, the
#: strength of a light that is not set, and the rim of a density with no
#: edge (test_density.py sets them with one).
UNSEEN = {
    ("paint", "shared_edges"),
    ("wash", "mask_tolerance"),
    ("brush", "dry_brush"),
    ("smooth", "blend"),
    ("hachure", "light_strength"),
    ("density", "rim"),
    ("density", "rim_width"),
}

#: Settings that change nothing drawn here in any layer: a legend's band, a
#: coordinate reference system the heights are already in, a cap on cells
#: the grid stays within, and averaging cells into pixels of their own size.
UNSEEN_ANYWHERE = ("key_band", "crs", "max_cells", "antialiased")


def test_dots_take_offsets():
    dots = MAKERS["dots"](color=["red", "blue", "#253171", "#28706B"])
    fig = on_axes("dots", dots)
    render(fig)
    xy = np.column_stack([Y, X])
    dots.set_offsets(xy)
    np.testing.assert_array_equal(dots.get_offsets(), xy)
    want = MAKERS["dots"](x=Y, y=X, color=["red", "blue", "#253171", "#28706B"])
    np.testing.assert_array_equal(render(fig), render(on_axes("dots", want)))
    dots.set(offsets=[1, 1], color="red")
    assert dots.get_offsets().shape == (1, 2)
    with pytest.raises(ValueError, match="offsets"):
        dots.set_offsets(np.zeros((3, 3)))


#: A bad value of a property, as the constructor's argument and as set.
BAD = [
    ("paint", "wobble", -1),
    ("paint", "merge", "colour"),
    ("paint", "shared_edges", "yes"),
    ("paint", "antialiased", "yes"),
    ("paper", "antialiased", None),
    ("paint", "blend", "screen"),
    ("paint", "color", ["red"] * 3),
    ("paint", "color", "not a colour"),
    ("paint", "opacity", 2),
    ("paint", "opacity", [0.5] * 3),
    ("paint", "dpi", "screen"),
    ("paint", "dpi", 0),
    ("paint", "max_cells", 0),
    ("paint", "seed", 0.5),
    ("paint", "seed", 2**31),
    ("wash", "direction", "up"),
    ("wash", "width", 0),
    ("wash", "roughness", 1.5),
    ("wash", "mask_tolerance", -1),
    ("wash", "tuck", -1),
    ("brush", "width", [1, 2, 3]),
    ("brush", "dry_brush", -0.1),
    ("brush", "lines", [SHAPES[0]]),
    ("dots", "size", -1),
    ("dots", "color", ["red"] * 3),
    ("smooth", "line", np.zeros((3, 3))),
    ("smooth", "band_opacity", 2),
    ("contours", "color", ["red"] * 3),
    ("mesh", "coordinates", np.zeros((3, 3))),
    ("mesh", "color", ["red"] * 3),
    ("mesh", "opacity", np.full((3, 2), 0.5)),
    ("density", "radius", 0),
    ("density", "edge", 1.5),
    ("density", "rim_width", 0),
    ("density", "vmax", "most"),
    ("density", "weights", [-1.0] * 6),
    ("density", "x", [1.0, 2.0]),
    ("hachure", "elevation", np.zeros((3, 3))),
    ("hachure", "linewidth", (1, -1)),
    ("hachure", "exaggeration", "high"),
    ("hachure", "steep_slope", 95),
    ("paper", "texture", 2),
    ("paper", "seed", 0.5),
    ("paper", "seed", 2**40),
    ("paper", "color", "not a colour"),
]


@pytest.mark.parametrize(("kind", "name", "value"), BAD)
def test_a_refused_setting_is_refused_as_the_constructor_refuses_it(kind, name, value):
    with pytest.raises((ValueError, TypeError)) as made:
        MAKERS[kind](**constructor_args(kind, name, value))
    artist = MAKERS[kind]()
    fig = on_axes(kind, artist)
    before, args, cache = render(fig), dict(artist._args), artist._cache
    for change in (
        lambda: getattr(artist, f"set_{name}")(value),
        lambda: artist.set(**{name: value}),
    ):
        with pytest.raises(type(made.value)) as refused:
            change()
        assert str(refused.value) == str(made.value)
        assert same(artist._args, args)
        assert artist._cache is cache
    np.testing.assert_array_equal(render(fig), before)


def test_settings_given_together_are_checked_together():
    dots = MAKERS["dots"](color=["red", "blue", "#253171", "#28706B"])
    fig = on_axes("dots", dots)
    before = render(fig)
    xy = np.array([[0, 0], [1, 1], [2, 2]])
    # One colour per point: three points need three colours.
    with pytest.raises(ValueError, match="color"):
        dots.set_offsets(xy)
    with pytest.raises(ValueError, match="wobble"):
        dots.set(offsets=xy, color=["red"] * 3, wobble=-1)
    np.testing.assert_array_equal(render(fig), before)
    dots.set(offsets=xy, color=["red", "blue", "#253171"])
    assert len(dots._shapes) == 3
    paint = MAKERS["paint"]()
    paint.update({"shapes": [*SHAPES, SHAPES[0]], "color": ["red", "blue", "red"]})
    assert len(paint.get_shapes()) == 3


def _count(monkeypatch, cls, method="_images") -> list:
    calls = []
    original = getattr(cls, method)

    def counting(self, *args):
        calls.append(args)
        return original(self, *args)

    monkeypatch.setattr(cls, method, counting)
    return calls


def test_only_a_change_paints_anew(monkeypatch):
    painted = MAKERS["paint"](color="red")
    fig = on_axes("paint", painted)
    calls = _count(monkeypatch, Paint)
    render(fig)
    painted.axes.set_xlim(-1, 4)
    render(fig)
    painted.axes.set_xlim(-0.5, 3.5)
    assert len(calls) == 2
    # The same values, however written, keep both cached images.
    cache, spare = painted._cache, painted._spare
    painted.set(color="#ff0000", wobble=painted.get_wobble(), seed=1)
    painted.set_opacity(0.5)
    assert painted._cache is cache and painted._spare is spare
    render(fig)
    assert len(calls) == 2
    # Changing the layer's own alpha only composites differently.
    painted.set_alpha(0.5)
    render(fig)
    assert len(calls) == 2
    painted.set_wobble(0.1)
    assert painted._cache == painted._spare == (None, [])
    render(fig)
    render(fig)
    assert len(calls) == 3


def test_a_legend_setting_paints_nothing_anew(monkeypatch):
    smoothed = MAKERS["smooth"]()
    fig = on_axes("smooth", smoothed)
    render(fig)
    calls = _count(monkeypatch, Smooth)
    smoothed.set_key_band(False)
    render(fig)
    assert calls == []


def test_hachures_change_colour_without_tracing_anew(monkeypatch):
    lines = MAKERS["hachure"]()
    fig = on_axes("hachure", lines)
    render(fig)
    calls = _count(monkeypatch, Hachure, "_strokes")
    lines.set(color="#253171", opacity=0.3, monochrome=True)
    render(fig)
    assert calls == []
    lines.set_separation(1)
    render(fig)
    assert len(calls) == 1


def test_a_change_makes_the_figure_stale():
    painted = MAKERS["paint"]()
    fig = on_axes("paint", painted)
    fig.canvas.draw()
    assert not painted.stale and not fig.stale
    painted.set_wobble(painted.get_wobble())
    assert not painted.stale and not fig.stale
    painted.set_wobble(0.1)
    assert painted.stale and fig.stale


def test_matplotlibs_set_update_setp_and_getp(capsys):
    painted, washed = MAKERS["paint"](), MAKERS["wash"]()
    assert painted.set(wobble=0.2, zorder=3) == [None, None]
    painted.update({"rim": 0.1})
    plt.setp([painted, washed], color="red")
    plt.setp(painted, "granulation", 0)
    assert plt.getp(painted, "wobble") == 0.2
    assert plt.getp(painted, "rim") == 0.1
    assert plt.getp(washed, "color") == "red"
    assert painted.properties()["granulation"] == 0
    assert painted.get_zorder() == 3
    plt.getp(painted)
    assert "wobble = 0.2" in capsys.readouterr().out
    plt.setp(washed)
    assert "mask_tolerance:" in capsys.readouterr().out
    parameters = inspect.signature(Paint.set).parameters
    assert {"shapes", "color", "opacity", "wobble", "seed", "alpha"} <= set(parameters)
    with pytest.raises(AttributeError, match="lines"):
        painted.set(lines=LINES)


def test_what_cannot_be_set_is_refused():
    with pytest.raises(AttributeError, match="shapes"):
        MAKERS["dots"]().set(shapes=SHAPES)
    with pytest.raises(AttributeError, match="shapes"):
        MAKERS["contours"]().set(shapes=SHAPES)
    for name in ("shapes", "merge", "shared_edges"):
        with pytest.raises(AttributeError, match=name):
            MAKERS["mesh"]().set(**{name: False})
    assert "shapes" not in inspect.signature(Dots.set).parameters
    assert "shapes" not in MAKERS["dots"]().properties()


def test_what_is_set_is_copied():
    x, colours = X.copy(), ["red"] * 4
    dots = MAKERS["dots"](x=x, color=colours)
    x[0], colours[0] = 9, "blue"
    dots.get_color()[1] = "blue"
    dots.set_wobble(0.1)
    assert dots.get_color() == ["red"] * 4
    np.testing.assert_array_equal(dots.get_offsets()[:, 0], X)


def test_a_random_seed_is_kept():
    painted = MAKERS["paint"](seed=None)
    seed = painted.get_seed()
    painted.set_wobble(0.1)
    assert painted.get_seed() == seed == painted.seed
    painted.set_seed(None)
    assert isinstance(painted.get_seed(), int)


def test_changing_the_paint_leaves_the_limits_alone():
    fig, ax = plt.subplots(figsize=(3, 2.5), dpi=40)
    painted = aquarelle.fill(ax, SHAPES, seed=1, dpi=40)
    render(fig)
    limits = ax.get_xlim(), ax.get_ylim()
    painted.set_shapes([shapely.box(10, 10, 12, 12)])
    render(fig)
    assert (ax.get_xlim(), ax.get_ylim()) == limits
    # Matplotlib's relim() counts only its own artists, and forgets paint.
    ax.relim()
    assert not np.isfinite(ax.dataLim.bounds).all()
    aquarelle.relim(ax)
    ax.autoscale_view()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    assert x0 < 10 and x1 > 12 and y0 < 10 and y1 > 12
    assert ax.dataLim.bounds == (10, 10, 2, 2)


def test_relim_counts_every_layer():
    _, ax = plt.subplots(figsize=(3, 2.5), dpi=40)
    ax.plot([-5, -4], [0, 1])
    aquarelle.fill(ax, SHAPES, seed=1)
    aquarelle.hachure(ax, HILLS, seed=1)
    hidden = aquarelle.brush(ax, [[5000, 5000], [5001, 5001]], seed=1)
    hidden.set_visible(False)
    aquarelle.relim(ax, visible_only=True)
    assert ax.dataLim.bounds == (-5, 0, 3005, 3000)
    aquarelle.relim(ax)
    assert ax.dataLim.bounds == (-5, 0, 5006, 5001)


REACH = 4 * (1 + 0.6)


def gaps(artist) -> np.ndarray:
    """Return the gaps on the page, in mm, between an artist's shapes and
    the edges of its axes: left, right, bottom, top."""
    ax = artist.axes
    _, xy = artist._placed(artist._shapes)
    per_mm = ax.get_figure(root=True).dpi / 25.4
    size = np.array([ax.bbox.width, ax.bbox.height]) / per_mm
    low, high = xy.min(axis=0) * size, (1 - xy.max(axis=0)) * size
    return np.array([low[0], high[0], low[1], high[1]])


@pytest.mark.parametrize(
    ("before", "after", "reach"),
    [
        ({}, {"width": 6}, 6 * 1.6),
        ({}, {"roughness": 1}, 8),
        ({"direction": "in"}, {"direction": "out"}, REACH),
        ({"direction": "in"}, {"direction": "both"}, REACH),
    ],
)
def test_a_wash_gets_room_for_its_new_reach(before, after, reach):
    fig, ax = plt.subplots(figsize=(4, 3), dpi=60)
    washed = aquarelle.wash(ax, shapely.box(0, 0, 4, 1), seed=1, dpi=20, **before)
    ax.margins(0)
    render(fig)
    assert gaps(washed).min() < reach
    washed.set(**after)
    render(fig)
    assert gaps(washed).min() == pytest.approx(reach)


def test_a_wash_gets_room_for_new_shapes_once_refitted():
    fig, ax = plt.subplots(figsize=(4, 3), dpi=60)
    washed = aquarelle.wash(ax, shapely.box(0, 0, 4, 1), seed=1, dpi=20)
    render(fig)
    washed.set_shapes([shapely.box(10, 0, 11, 3)])
    aquarelle.relim(ax)
    ax.autoscale_view()
    render(fig)
    assert gaps(washed).min() >= REACH
    # An inward wash keeps the room it had, as data limits only grow.
    washed.set_direction("in")
    render(fig)
    assert gaps(washed).min() >= REACH


def test_user_limits_win_over_a_new_reach():
    fig, ax = plt.subplots(figsize=(4, 3), dpi=60)
    washed = aquarelle.wash(ax, shapely.box(0, 0, 4, 1), seed=1, dpi=20)
    ax.set(xlim=(-1, 5), ylim=(-1, 2))
    washed.set_width(10)
    render(fig)
    assert ax.get_xlim() == (-1, 5) and ax.get_ylim() == (-1, 2)


def test_legend_keys_are_made_from_the_layer_as_it_is_then():
    fig, ax = plt.subplots(figsize=(3, 2.5), dpi=40)
    painted = aquarelle.fill(ax, SHAPES, color="red", label="fill", seed=1)
    stacked = aquarelle.stackplot(
        ax, [0, 1, 2], [1, 2, 1], [2, 1, 2], labels=["a", "b"], seed=1
    )
    before = ax.legend().legend_handles
    painted.set_color("blue")
    stacked.set(color=["#253171", "#28706B"], opacity=[0.9, 0.8])
    # Keys already in a legend stay as they were, as Matplotlib's do.
    assert [k._colours[0] for k in before] == ["#ff0000", "#1f77b4", "#ff7f0e"]
    after = ax.legend().legend_handles
    assert [k._colours[0] for k in after] == ["#0000ff", "#253171", "#28706b"]
    assert [k._alphas[0] for k in after] == [0.5, 0.9, 0.8]
    render(fig)


def test_a_colorbar_follows_the_colours_of_contours():
    fig, ax = plt.subplots(figsize=(3, 2.5), dpi=40)
    xx, yy = np.meshgrid(np.linspace(-2, 2, 20), np.linspace(-2, 2, 20))
    cs = aquarelle.contourf(ax, xx, yy, np.exp(-(xx**2) - yy**2), levels=3, seed=1)
    bar = fig.colorbar(cs)
    n = len(cs.get_shapes())
    colours = [mpl.colors.to_hex(c) for c in plt.cm.viridis(np.linspace(0, 1, n))]
    cs.set(color=colours, opacity=0.8)
    want = [mpl.colors.to_rgba(c, 0.8) for c in colours]
    np.testing.assert_allclose(bar.cmap(np.arange(len(colours))), want)
    keys, _ = cs.legend_elements()
    assert [k.key_style["color"] for k in keys] == colours
    render(fig)


def test_an_unpickled_layer_can_be_changed():
    fig = on_axes("wash", MAKERS["wash"]())
    render(fig)
    copy = pickle.loads(pickle.dumps(fig))  # noqa: S301 (our own figure)
    (washed,) = copy.axes[0].artists
    washed.set(width=2, color="#253171")
    want = on_axes("wash", MAKERS["wash"](width=2, color="#253171"))
    np.testing.assert_array_equal(render(copy), render(want))


class _Frames(AbstractMovieWriter):
    """Keeps each frame of an animation as an array."""

    def setup(self, fig, outfile, dpi=None):
        super().setup(fig, outfile, dpi)
        self.frames = []

    def grab_frame(self, **savefig_kwargs):
        self.frames.append(render(self.fig))

    def finish(self):
        pass


def test_an_animation_changes_a_layer_each_frame():
    fig, ax = plt.subplots(figsize=(3, 2.5), dpi=40)
    ax.set(xlim=(-0.5, 3.5), ylim=(-0.5, 3.5))
    painted = aquarelle.fill(ax, SHAPES, seed=1, dpi=40)
    frames = [
        {"seed": 1, "color": "#B9794F", "shapes": SHAPES},
        {"seed": 2, "color": "#B9794F", "shapes": SHAPES},
        {"seed": 2, "color": "#4E9DB5", "shapes": SHAPES},
        {"seed": 2, "color": "#4E9DB5", "shapes": OTHER_SHAPES},
        {"seed": 1, "color": "#B9794F", "shapes": SHAPES},
    ]

    def update(frame):
        painted.set(**frame)
        return [painted]

    writer = _Frames()
    FuncAnimation(fig, update, frames=frames, repeat=False).save(
        "frames", writer=writer
    )
    images = writer.frames
    assert len(images) == len(frames)
    for i in range(len(frames) - 1):
        for j in range(i):
            assert not np.array_equal(images[i], images[j])
    np.testing.assert_array_equal(images[-1], images[0])
