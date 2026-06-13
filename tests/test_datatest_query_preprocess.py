import math
from types import SimpleNamespace

import pytest
from PIL import Image

from vns.datatest.query_preprocess import QueryImagePreprocessor, QueryPreprocessOptions


def test_query_preprocess_pads_rotates_and_keeps_canvas_size():
    img = Image.new("RGB", (400, 200), color=(80, 100, 120))
    pre = QueryImagePreprocessor(
        options=QueryPreprocessOptions(enabled=True, canvas_px=256),
        tile_gsd_m=4.0,
        fov_deg=60.0,
    )

    out = pre(img, SimpleNamespace(alt_m=466.0, heading_deg=30.0))

    assert out.size == (256, 256)
    assert img.size == (400, 200)
    assert pre.last_debug["original_size"] == (400, 200)
    assert pre.last_debug["output_size"] == (256, 256)


def test_query_preprocess_disabled_returns_original_image():
    img = Image.new("RGB", (64, 32), color=(80, 100, 120))
    pre = QueryImagePreprocessor(
        options=QueryPreprocessOptions(enabled=False),
        tile_gsd_m=4.0,
        fov_deg=60.0,
    )

    assert pre(img, SimpleNamespace(alt_m=100.0, heading_deg=0.0)) is img


def test_query_preprocess_scales_camera_footprint_to_tile_gsd():
    img = Image.new("RGB", (400, 200), color=(80, 100, 120))
    pre = QueryImagePreprocessor(
        options=QueryPreprocessOptions(enabled=True, north_up=False, canvas_px=256),
        tile_gsd_m=1.0,
        fov_deg=60.0,
    )

    pre(img, SimpleNamespace(alt_m=100.0, heading_deg=0.0))

    expected = round((2.0 * 100.0 * math.tan(math.radians(30.0))) / 1.0)
    assert pre.last_debug["scaled_size"][0] == pytest.approx(float(expected), abs=1.0)
