"""Unit tests for the dynamic-GSD crop scale used by LightGlue matching."""

from __future__ import annotations

import math

import pytest

from vns.matching.lightglue_matcher import gsd_crop_scale

pytestmark = pytest.mark.unit

MOSAIC_GSD = 3.69   # ~ z15 at lat 39.5
QUERY_W = 224
FOV = 60.0


def _camera_gsd(alt_m: float) -> float:
    return (2.0 * alt_m * math.tan(math.radians(FOV) / 2.0)) / QUERY_W


def test_in_band_scale_is_unity() -> None:
    # Altitude whose camera GSD equals the mosaic GSD.
    alt = MOSAIC_GSD * QUERY_W / (2.0 * math.tan(math.radians(FOV) / 2.0))
    scale, clamped = gsd_crop_scale(alt, FOV, QUERY_W, MOSAIC_GSD)
    assert clamped is False
    assert scale == pytest.approx(1.0, abs=1e-6)


def test_low_altitude_upsamples_crop() -> None:
    # Finer camera (camera_gsd < mosaic_gsd) -> scale > 1.
    alt = 300.0
    scale, clamped = gsd_crop_scale(alt, FOV, QUERY_W, MOSAIC_GSD)
    assert clamped is False
    assert scale > 1.0
    assert scale == pytest.approx(MOSAIC_GSD / _camera_gsd(alt), rel=1e-6)


def test_high_altitude_downsamples_crop() -> None:
    # Coarser camera (camera_gsd > mosaic_gsd) -> scale < 1.
    alt = 1800.0
    scale, clamped = gsd_crop_scale(alt, FOV, QUERY_W, MOSAIC_GSD)
    assert clamped is False
    assert scale < 1.0
    assert scale == pytest.approx(MOSAIC_GSD / _camera_gsd(alt), rel=1e-6)


def test_extreme_altitude_is_clamped() -> None:
    scale, clamped = gsd_crop_scale(5000.0, FOV, QUERY_W, MOSAIC_GSD, min_scale=0.25)
    assert clamped is True
    assert scale == pytest.approx(0.25)


def test_degenerate_inputs_are_noop() -> None:
    assert gsd_crop_scale(None, FOV, QUERY_W, MOSAIC_GSD) == (1.0, False)
    assert gsd_crop_scale(0.0, FOV, QUERY_W, MOSAIC_GSD) == (1.0, False)
    assert gsd_crop_scale(700.0, FOV, 0, MOSAIC_GSD) == (1.0, False)
    assert gsd_crop_scale(700.0, FOV, QUERY_W, 0.0) == (1.0, False)


def test_back_conversion_round_trip() -> None:
    # A crop-pixel offset scaled by s then divided by s returns the original.
    scale, _ = gsd_crop_scale(1800.0, FOV, QUERY_W, MOSAIC_GSD)
    for d in (1.0, 12.5, 80.0):
        assert (d * scale) / scale == pytest.approx(d)
