"""Artists: the images drawn for a panel are close to ggwatercolor's grobs'.

The fixtures come from R's ``makeContent()`` for an 80 x 60 mm panel. Images
are compared as they show over white, since the colour of a nearly clear
cell means little.
"""

import numpy as np
import pytest
import shapely

from aquarelle._artist import Brush, Paint, Wash
from aquarelle._paper import paper_raster

FILLS = ["#B9794F", "#4E9DB5", "#B9794F"]


@pytest.fixture
def page(meta):
    """Return the panel size and the fixture shapes in its mm, as R has them."""
    panel = np.array(meta["panel_mm"])
    shapes = shapely.from_wkt(meta["npc_wkt"])
    return tuple(panel), shapely.transform(shapes, lambda xy: xy * panel)


def rgba(r, name):
    a = r(name)
    return a.reshape(a.shape[0], -1, 4).astype(np.uint8)


def over_white(image):
    image = np.asarray(image, dtype=np.float64) / 255
    image[..., :3] = 1 - image[..., 3:] * (1 - image[..., :3])
    return image


@pytest.fixture
def assert_images_match(opacity_close):
    return lambda images, name, r, meta: _images_match(
        images, name, r, meta, opacity_close
    )


def _images_match(images, name, r, meta, opacity_close):
    frames = meta[name]["frames"]
    assert len(images) == meta[name]["children"]
    for k, (image, frame) in enumerate(images, start=1):
        opacity_close(over_white(image), over_white(rgba(r, f"{name}_{k}")))
        want = frames[k - 1]
        assert (frame.xmin, frame.ymin) == (want["x"], want["y"])
        assert frame.xmax - frame.xmin == want["width"]
        assert frame.ymax - frame.ymin == want["height"]


@pytest.mark.parametrize("case", ["paint_over", "paint_multiply", "paint_grey"])
def test_paint_images_match_r(case, page, r, meta, assert_images_match):
    k = meta[case]["settings"]
    panel, shapes = page
    artist = Paint(
        shapes,
        FILLS,
        [0.5, 0.6, 0.5],
        merge=k["by"] == "fill",
        # ggwatercolor gives each shape's edge its own noise.
        shared_edges=False,
        blend=k["blend"],
        monochrome=k["monochrome"],
        dpi=k["dpi"],
        seed=k["seed"],
    )
    assert_images_match(artist._images(panel, shapes, None), case, r, meta)


def test_wash_images_match_r(page, r, meta, assert_images_match):
    k = dict(meta["wash_grob"]["settings"])
    panel, shapes = page
    artist = Wash(
        shapes[:2],
        ["#4E9DB5", "#D9B25A"],
        [0.75, 0.6],
        mask=shapes[2:],
        # ggwatercolor stops the wash at the shapes' edges.
        tuck=0,
        **k,
    )
    images = artist._images(panel, shapes[:2], shapes[2:])
    assert_images_match(images, "wash_grob", r, meta)


def test_paper_raster_matches_r(r):
    got = paper_raster((37, 52), "#F4F3ED", texture=0.3, grain_size=2.5, seed=4)
    np.testing.assert_array_equal(got, rgba(r, "paper_raster"))


@pytest.mark.parametrize("case", ["brush_grob", "brush_grob_dry"])
def test_brush_images_match_r(case, r, meta, opacity_close):
    settings = dict(meta[case]["settings"])
    panel = np.array(meta["panel_mm"])
    paths = [
        np.array([[np.nan if v == "NA" else v for v in row] for row in p]) * panel
        for p in meta["brush_paths"]
    ]
    artist = Brush(
        paths,
        ["#4E9DB5", "#B9794F", "#333333", "#D9B25A"],
        [0.7, 0.5, 0.7, 0.9],
        width=[1.2, 2.5, 1, 0.8],
        **settings,
    )
    images = artist._images(tuple(panel), artist._shapes, None)
    frames = meta[case]["frames"]
    assert len(images) == meta[case]["children"]
    for k, (image, frame) in enumerate(images, start=1):
        opacity_close(over_white(image), over_white(rgba(r, f"{case}_{k}")))
        want = frames[k - 1]
        assert (frame.xmin, frame.ymin) == (want["x"], want["y"])
        assert (frame.cols * frame.cell, frame.rows * frame.cell) == (
            want["width"],
            want["height"],
        )
