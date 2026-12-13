"""Behaviour of painted meshes: grids of cells, as heat maps paint them."""

import io
import pickle

import matplotlib as mpl
import numpy as np
import pytest
import shapely

import aquarelle as aq

mpl.use("agg")
import matplotlib.pyplot as plt


def corners(rows: int, cols: int, size: float = 1.0) -> np.ndarray:
    """Return the corners of a grid of square cells from the origin."""
    x, y = np.meshgrid(np.arange(cols + 1) * size, np.arange(rows + 1) * size)
    return np.dstack([x, y])


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def render(fig) -> np.ndarray:
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)
    return plt.imread(buf)


def test_cells_are_quadrilaterals_row_by_row():
    mesh = aq.MeshPaint(corners(2, 3), seed=1)
    boxes = [shapely.box(j, i, j + 1, i + 1) for i in range(2) for j in range(3)]
    cells = mesh.get_shapes()
    assert len(cells) == 6
    assert all(cell.equals(box) for cell, box in zip(cells, boxes, strict=True))


def test_cells_with_missing_corners_or_no_area_are_not_painted():
    missing = corners(2, 2)
    missing[0, 0] = np.nan
    masked = np.ma.masked_array(corners(2, 2), np.zeros((3, 3, 2), dtype=bool))
    masked[2, 2] = np.ma.masked
    # The first column of cells has no width.
    flat = corners(2, 2)
    flat[:, 1, 0] = flat[:, 0, 0]
    for coordinates, empty in ((missing, [0]), (masked, [3]), (flat, [0, 2])):
        mesh = aq.MeshPaint(coordinates, seed=1)
        cells = shapely.is_empty(mesh.get_shapes())
        np.testing.assert_array_equal(np.flatnonzero(cells), empty)
        assert len(mesh._shapes) == 4 - len(empty)


def test_cells_take_checkerboard_parities_of_those_painted():
    # A cell left out shifts those after it in the painted shapes; each
    # keeps the parity of its square.
    values = np.arange(6.0).reshape(2, 3)
    values[0, 1] = np.nan
    mesh = aq.MeshPaint(corners(2, 3), array=values, seed=1)
    assert mesh._edges == "alternate"
    np.testing.assert_array_equal(mesh._parity, [0, 2, 1, 2, 3])


def test_cells_meet_without_paper():
    # Black paint at full opacity, with no pooling, rim or grain, over
    # white: no pixel inside the grid is paper. Where the soft edges of two
    # cells meet, each covers half, and paint laid over paint lets a quarter
    # of the light through.
    fig, ax = plt.subplots(figsize=(3, 3), dpi=100)
    fig.subplots_adjust(0, 0, 1, 1)
    flat = {"pooling": 0, "rim": 0, "granulation": 0, "wobble": 0.8}
    mesh = aq.MeshPaint(corners(6, 6), "black", 1, seed=3, dpi=200, **flat)
    ax.add_artist(mesh)
    ax.set(xlim=(0, 6), ylim=(0, 6))
    ax.set_axis_off()
    image = render(fig)[..., :3]
    margin = 8
    assert image[margin:-margin, margin:-margin].max() < 0.3


def test_values_and_opacities_may_be_grids():
    values = np.arange(6.0).reshape(2, 3)
    opacity = np.linspace(0.2, 0.7, 6).reshape(2, 3)
    grid = aq.MeshPaint(corners(2, 3), opacity=opacity, array=values, seed=1)
    flat = aq.MeshPaint(corners(2, 3), opacity=opacity.ravel(), array=values.ravel())
    assert grid._colours == flat._colours
    assert grid._alphas == flat._alphas
    np.testing.assert_array_equal(grid.get_array(), values.ravel())


@pytest.mark.parametrize("name", ["array", "opacity"])
def test_grids_of_the_wrong_shape_are_refused(name):
    with pytest.raises(
        ValueError,
        match=rf"{name} must have one value per cell, of shape \(2, 3\), not \(3, 2\)",
    ):
        aq.MeshPaint(corners(2, 3), **{name: np.full((3, 2), 0.5)})


@pytest.mark.parametrize(
    "coordinates", [np.zeros((3, 3)), np.zeros((1, 3, 2)), np.zeros((3, 3, 3))]
)
def test_coordinates_of_the_wrong_shape_are_refused(coordinates):
    with pytest.raises(ValueError, match=r"\(M \+ 1, N \+ 1, 2\)"):
        aq.MeshPaint(coordinates)


@pytest.mark.parametrize("name", ["merge", "shared_edges"])
def test_cells_are_painted_on_their_own(name):
    with pytest.raises(TypeError, match=f"MeshPaint takes no {name}"):
        aq.MeshPaint(corners(2, 2), **{name: False})
    with pytest.raises(AttributeError, match=name):
        aq.MeshPaint(corners(2, 2)).set(**{name: False})


def test_cells_bend_where_straight_lines_do():
    ax = plt.figure().add_subplot(projection="polar")
    mesh = aq.MeshPaint(corners(2, 2), seed=1)
    ax.add_artist(mesh)
    shapes, _ = mesh._placed(mesh._shapes)
    assert all(len(shapely.get_coordinates(s)) == 4 * 16 + 1 for s in shapes)
    flat = aq.MeshPaint(corners(2, 2), seed=1)
    plt.figure().add_subplot().add_artist(flat)
    shapes, _ = flat._placed(flat._shapes)
    assert all(len(shapely.get_coordinates(s)) == 5 for s in shapes)


def colorbar_colours(cbar) -> np.ndarray:
    """Return the RGBA colours a colorbar draws, from the lowest."""
    return cbar.cmap(cbar.norm(cbar._values))


def test_a_colorbar_shows_the_colours_at_the_typical_opacity():
    fig, ax = plt.subplots()
    values = np.arange(6.0).reshape(2, 3)
    mesh = aq.MeshPaint(corners(2, 3), opacity=0.6, array=values, cmap="viridis")
    ax.add_artist(mesh)
    cbar = fig.colorbar(mesh)
    want = mpl.colormaps["viridis"](cbar.norm(cbar._values))
    want[:, 3] = 0.6
    np.testing.assert_allclose(colorbar_colours(cbar), want)
    # The cells' colours are mapped from the colormap given.
    assert mesh.get_cmap().name == mesh.cmap.name == "viridis"
    assert mesh._colours == [mpl.colors.to_hex(c) for c in mesh.to_rgba(values.ravel())]


def test_the_typical_opacity_is_the_median():
    opacity = [0.1, 0.2, 0.9, 0.3, 0.4, 0.5]
    mesh = aq.MeshPaint(corners(2, 3), opacity=opacity)
    assert mesh._typical == pytest.approx(0.35)
    mesh.set_opacity(np.reshape(opacity, (2, 3))[:, ::-1])
    assert mesh._typical == pytest.approx(0.35)
    mesh.set_opacity(0.7)
    assert mesh._typical == 0.7


def test_the_colormaps_extremes_and_own_opacity_are_faded():
    cmap = mpl.colormaps["viridis"].with_extremes(
        under=(1, 0, 0, 1), over=(0, 0, 1, 0.5), bad=(0, 1, 0, 1)
    )
    mesh = aq.MeshPaint(corners(1, 2), opacity=0.4, array=[0, 1], cmap=cmap)
    faded = mesh.cmap
    np.testing.assert_allclose(faded.get_under(), (1, 0, 0, 0.4))
    np.testing.assert_allclose(faded.get_over(), (0, 0, 1, 0.2))
    np.testing.assert_allclose(faded.get_bad(), (0, 1, 0, 0.4))


def test_a_colorbar_follows_new_colours_and_opacities():
    fig, ax = plt.subplots()
    mesh = aq.MeshPaint(corners(1, 3), opacity=0.5, array=[0, 1, 2])
    ax.add_artist(mesh)
    cbar = fig.colorbar(mesh)
    mesh.set_cmap("magma")
    assert cbar.cmap.name == "magma"
    mesh.set_opacity(0.8)
    np.testing.assert_allclose(colorbar_colours(cbar)[:, 3], 0.8)
    mesh.set_monochrome(True)
    rgb = colorbar_colours(cbar)[:, :3]
    np.testing.assert_allclose(rgb, rgb[:, :1].repeat(3, axis=1))
    render(fig)


GX = np.array([0.0, 1.0, 2.5, 3.0])
GY = np.array([0.0, 2.0, 3.0])
GC = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


@pytest.fixture
def ax():
    return plt.subplots(figsize=(3, 2.5), dpi=60)[1]


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        ((GC,), {}),
        ((GX, GY, GC), {}),
        ((GX, GY, GC), {"shading": "flat"}),
        ((GX[:-1], GY[:-1], GC), {"shading": "nearest"}),
        ((GX[:-1], GY[:-1], GC), {}),
        ((*np.meshgrid(GX, GY), GC), {}),
        ((GC,), {"cmap": "magma", "vmin": 0, "vmax": 10}),
        ((GC,), {"norm": "log"}),
    ],
)
def test_pcolormesh_is_matplotlibs(ax, args, kwargs):
    mesh = aq.pcolormesh(ax, *args, seed=1, **kwargs)
    theirs = plt.subplots()[1].pcolormesh(*args, **kwargs)
    np.testing.assert_array_equal(mesh._coordinates, theirs.get_coordinates())
    colours = [mpl.colors.to_hex(c) for c in theirs.to_rgba(theirs.get_array().ravel())]
    assert mesh._colours == colours
    assert mesh.norm.vmin == theirs.norm.vmin
    assert mesh.norm.vmax == theirs.norm.vmax


def test_pcolormesh_fits_the_limits_to_the_grid(ax):
    aq.pcolormesh(ax, GX, GY, GC, seed=1)
    assert ax.get_xlim() == (0, 3)
    assert ax.get_ylim() == (0, 3)


def test_pcolormesh_leaves_missing_values_unpainted(ax):
    values = np.ma.masked_array(GC, [[True, False, False], [False, False, False]])
    values[1, 2] = np.nan
    mesh = aq.pcolormesh(ax, GX, GY, values, seed=1)
    assert len(mesh._shapes) == 4
    # The limits fit every cell, as Matplotlib's do.
    assert ax.get_xlim() == (0, 3)


def test_pcolormesh_takes_categories(ax):
    months, sites = ["Jan", "Feb", "Mar"], ["Cork", "Sligo"]
    mesh = aq.pcolormesh(ax, months, sites, GC, seed=1)
    assert mesh.get_shapes()[0].equals(shapely.box(-0.5, -0.5, 0.5, 0.5))
    assert ax.get_xlim() == (-0.5, 2.5)
    assert [t.get_text() for t in ax.xaxis.get_majorticklabels()] == months


def test_pcolormesh_takes_items_of_data(ax):
    mesh = aq.pcolormesh(ax, "x", "y", "c", data={"x": GX, "y": GY, "c": GC}, seed=1)
    np.testing.assert_array_equal(mesh.get_array(), GC.ravel())
    with pytest.raises(KeyError, match="no column 'z'"):
        aq.pcolormesh(ax, "x", "y", "z", data={"x": GX, "y": GY, "c": GC})


def test_pcolormesh_paints_on_polar_axes():
    ax = plt.figure().add_subplot(projection="polar")
    theta = np.linspace(0, 2 * np.pi, 9)
    mesh = aq.pcolormesh(ax, theta, [1, 2, 3], np.ones((2, 8)), seed=1, dpi=40)
    shapes, _ = mesh._placed(mesh._shapes)
    assert len(shapely.get_coordinates(shapes[0])) == 4 * 16 + 1
    render(ax.figure)


def test_pcolormesh_refuses_gouraud_shading(ax):
    with pytest.raises(ValueError, match="gouraud"):
        aq.pcolormesh(ax, GX[:-1], GY[:-1], GC, shading="gouraud")
    with (
        mpl.rc_context({"pcolor.shading": "gouraud"}),
        pytest.raises(ValueError, match="gouraud"),
    ):
        aq.pcolormesh(ax, GX[:-1], GY[:-1], GC)


@pytest.mark.parametrize("args", [(), (GX, GC), (GX, GY, GC, GC)])
def test_pcolormesh_takes_one_or_three_arrays(ax, args):
    with pytest.raises(TypeError, match=f"not {len(args)} arguments"):
        aq.pcolormesh(ax, *args)


def test_pcolormesh_refuses_what_paint_has_no_use_for(ax):
    with pytest.raises(AttributeError, match="edgecolors"):
        aq.pcolormesh(ax, GC, edgecolors="black")
    with pytest.raises(TypeError, match="MeshPaint takes no merge"):
        aq.pcolormesh(ax, GC, merge=True)


def test_figures_with_painted_meshes_pickle(ax):
    mesh = aq.pcolormesh(ax, GX, GY, GC, seed=1, dpi=40)
    ax.figure.colorbar(mesh)
    copy = pickle.loads(pickle.dumps(ax.figure))  # noqa: S301 (our own figure)
    np.testing.assert_array_equal(render(copy), render(ax.figure))
