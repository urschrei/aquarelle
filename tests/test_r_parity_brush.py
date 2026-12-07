"""Brush strokes: opacities close to R's ``brush_alpha()``, on the same grid."""

import numpy as np
import pytest

from aquarelle._brush import brush_alpha

CASES = [
    "defaults",
    "flat",
    "white_grain",
    "gappy",
    "short",
    "loop",
    "vertical",
    "big",
    "tiny_step",
]


def path(values) -> np.ndarray:
    """Return a path from the manifest, where R's NA is a string."""
    return np.array(
        [[np.nan if v == "NA" else v for v in row] for row in values], dtype=np.float64
    )


def test_dry_brush_stroke_matches_r(meta, r, opacity_close):
    stroke = brush_alpha(
        np.array(meta["brush_path"]),
        9,
        alpha=0.7,
        pigment_variation=0.6,
        dry_brush=0.5,
        seed=31,
    )
    opacity_close(stroke.alpha, r("brush_alpha"))
    assert (stroke.xmin, stroke.ymin) == (
        meta["brush_alpha"]["xmin"],
        meta["brush_alpha"]["ymin"],
    )


@pytest.mark.parametrize("case", CASES)
def test_stroke_matches_r(case, meta, r, opacity_close):
    k = meta[f"brush_{case}"]
    args = dict(k["args"])
    width = args.pop("width")
    stroke = brush_alpha(path(k["path"]), width, **args)
    opacity_close(stroke.alpha, r(f"brush_{case}"))
    assert (stroke.xmin, stroke.ymin) == (k["xmin"], k["ymin"])


def test_paths_without_length_give_no_stroke(meta):
    assert meta["brush_none"] == {"point": True, "repeated": True}
    assert brush_alpha(np.array([[3.0, 4.0]]), 2, seed=1) is None
    assert (
        brush_alpha(np.array([[3.0, 4.0], [3.0, 4.0], [np.nan, 1.0]]), 2, seed=1)
        is None
    )
