"""Unit tests for M6 image effects (motion blur + vignetting)."""

from __future__ import annotations

import numpy as np
import pytest

from vns.simulation.image_effects import MotionBlurEffect, VignettingEffect

pytestmark = pytest.mark.unit


# --------------------------------------------------------------------------
# Motion blur — kernel properties


def test_motion_blur_kernel_sums_to_one() -> None:
    eff = MotionBlurEffect(vel_east_ms=20.0, vel_north_ms=0.0, dt=0.5, gsd_m=1.0)
    n = int(round(eff._blur_length_px()))
    kernel = eff._line_kernel(n, angle_rad=0.0)
    assert kernel.sum() == pytest.approx(1.0)


def test_motion_blur_kernel_extent_matches_speed() -> None:
    # 20 m/s * 0.5 s / 1 m/px = 10 px -> kernel forced odd -> 11.
    eff = MotionBlurEffect(vel_east_ms=20.0, vel_north_ms=0.0, dt=0.5, gsd_m=1.0)
    assert eff._blur_length_px() == pytest.approx(10.0)
    kernel = eff._line_kernel(int(round(eff._blur_length_px())), 0.0)
    assert kernel.shape == (11, 11)


def test_motion_blur_kernel_clamped_to_image() -> None:
    # Huge blur length but a small image -> kernel must not exceed min(H, W).
    img = np.random.default_rng(0).integers(
        0, 256, size=(16, 24, 3), dtype=np.uint8
    )
    eff = MotionBlurEffect(vel_east_ms=1000.0, vel_north_ms=0.0, dt=1.0, gsd_m=1.0)
    out = eff.apply(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_motion_blur_horizontal_direction() -> None:
    # An eastward (+x) motion should spread a vertical bright line horizontally
    # but leave a horizontal line essentially unchanged.
    img = np.zeros((41, 41, 3), dtype=np.uint8)
    img[:, 20, :] = 255  # vertical bright column
    eff = MotionBlurEffect(vel_east_ms=10.0, vel_north_ms=0.0, dt=1.0, gsd_m=1.0)
    out = eff.apply(img)
    row = out[20, :, 0].astype(np.float64)
    # The single column should now spread across multiple horizontal pixels.
    nonzero = np.count_nonzero(row > 5)
    assert nonzero > 5


def test_motion_blur_vertical_direction() -> None:
    # A northward motion (vel_north>0) spreads vertically.
    img = np.zeros((41, 41, 3), dtype=np.uint8)
    img[20, :, :] = 255  # horizontal bright row
    eff = MotionBlurEffect(vel_east_ms=0.0, vel_north_ms=10.0, dt=1.0, gsd_m=1.0)
    out = eff.apply(img)
    col = out[:, 20, 0].astype(np.float64)
    nonzero = np.count_nonzero(col > 5)
    assert nonzero > 5


def test_motion_blur_zero_velocity_is_identity() -> None:
    img = np.random.default_rng(1).integers(
        0, 256, size=(32, 32, 3), dtype=np.uint8
    )
    eff = MotionBlurEffect(vel_east_ms=0.0, vel_north_ms=0.0, dt=0.5, gsd_m=1.0)
    out = eff.apply(img)
    assert np.array_equal(out, img)


def test_motion_blur_subpixel_is_identity() -> None:
    # Blur length < ~1.5 px -> no perceptible blur, returns a copy.
    img = np.random.default_rng(2).integers(
        0, 256, size=(32, 32, 3), dtype=np.uint8
    )
    eff = MotionBlurEffect(vel_east_ms=1.0, vel_north_ms=0.0, dt=0.5, gsd_m=1.0)
    out = eff.apply(img)
    assert np.array_equal(out, img)


def test_motion_blur_edge_safe_preserves_size() -> None:
    img = np.random.default_rng(3).integers(
        0, 256, size=(50, 60, 3), dtype=np.uint8
    )
    eff = MotionBlurEffect(vel_east_ms=15.0, vel_north_ms=15.0, dt=1.0, gsd_m=1.0)
    out = eff.apply(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert out.min() >= 0 and out.max() <= 255


def test_motion_blur_gsd_scaling() -> None:
    # Doubling gsd halves the pixel blur length.
    eff_fine = MotionBlurEffect(vel_east_ms=20.0, vel_north_ms=0.0, dt=0.5, gsd_m=1.0)
    eff_coarse = MotionBlurEffect(vel_east_ms=20.0, vel_north_ms=0.0, dt=0.5, gsd_m=2.0)
    assert eff_coarse._blur_length_px() == pytest.approx(
        eff_fine._blur_length_px() / 2.0
    )


def test_motion_blur_does_not_mutate_input() -> None:
    img = np.random.default_rng(4).integers(
        0, 256, size=(40, 40, 3), dtype=np.uint8
    )
    original = img.copy()
    MotionBlurEffect(vel_east_ms=10.0, vel_north_ms=0.0, dt=1.0, gsd_m=1.0).apply(img)
    assert np.array_equal(img, original)


def test_motion_blur_invalid_params_rejected() -> None:
    with pytest.raises(ValueError):
        MotionBlurEffect(gsd_m=0.0)
    with pytest.raises(ValueError):
        MotionBlurEffect(dt=-1.0)


# --------------------------------------------------------------------------
# Vignetting


def test_vignetting_preserves_shape_dtype_range() -> None:
    img = np.full((64, 64, 3), 200, dtype=np.uint8)
    out = VignettingEffect(strength=0.5).apply(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert out.min() >= 0 and out.max() <= 255


def test_vignetting_center_brighter_than_corner() -> None:
    img = np.full((101, 101, 3), 200, dtype=np.uint8)
    out = VignettingEffect(strength=0.8).apply(img)
    center = int(out[50, 50, 0])
    corner = int(out[0, 0, 0])
    assert center > corner
    # Centre is at full radius 0 -> gain 1 -> unchanged.
    assert center == 200


def test_vignetting_smooth_radial_falloff() -> None:
    # Brightness must decrease monotonically from centre to corner along the
    # diagonal of a uniform image.
    img = np.full((101, 101, 3), 255, dtype=np.uint8)
    out = VignettingEffect(strength=0.9).apply(img).astype(np.float64)
    diag = np.array([out[i, i, 0] for i in range(51)])  # centre -> corner
    # centre to corner: 51 -> 0 index direction is corner; reverse to go out.
    profile = diag[::-1]  # index 0 = centre, last = corner
    diffs = np.diff(profile)
    assert np.all(diffs <= 1e-6)  # non-increasing outward


def test_vignetting_zero_strength_is_identity() -> None:
    img = np.full((32, 32, 3), 123, dtype=np.uint8)
    out = VignettingEffect(strength=0.0).apply(img)
    assert np.array_equal(out, img)


def test_vignetting_gain_map_in_unit_range() -> None:
    eff = VignettingEffect(strength=1.0)
    gain = eff._gain_map(40, 60)
    assert gain.shape == (40, 60)
    assert gain.max() <= 1.0 + 1e-9
    assert gain.min() >= 0.0
    # Centre region close to 1.
    assert gain[20, 30] == pytest.approx(1.0, abs=0.05)


def test_vignetting_does_not_mutate_input() -> None:
    img = np.full((32, 32, 3), 200, dtype=np.uint8)
    original = img.copy()
    VignettingEffect(strength=0.7).apply(img)
    assert np.array_equal(img, original)


def test_vignetting_strength_out_of_range_rejected() -> None:
    with pytest.raises(ValueError):
        VignettingEffect(strength=-0.1)
    with pytest.raises(ValueError):
        VignettingEffect(strength=1.5)
