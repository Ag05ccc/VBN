"""Integration tests for the M6 camera-synthesis composition helper.

These avoid heavy model/GPU dependencies: a tiny synthetic ``TileMosaic`` and
the real lightweight ``CameraModel`` are enough to exercise the
render -> noise -> effects -> PIL pipeline and prove geometry is preserved.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from vns.simulation.camera_synthesis import (
    CameraSynthesis,
    make_synthesis_for_state,
    synthesize_from_pil,
)
from vns.simulation.sensor_models import GaussianNoiseModel, PoissonNoiseModel
from vns.simulation.image_effects import MotionBlurEffect, VignettingEffect
from vns.simulation.camera_model import CameraModel
from vns.simulation.mosaic import TileMosaic

pytestmark = pytest.mark.integration


# --------------------------------------------------------------------------
# Fixtures


def _synthetic_mosaic(side_px: int = 1024) -> TileMosaic:
    """Build a small in-memory TileMosaic with structured texture.

    Uses a real zoom so latlon_to_pixel works; tile origin is chosen so the
    centre lat/lon lands roughly mid-mosaic.
    """
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(side_px, side_px, 3), dtype=np.uint8)
    # Add a few bright stripes for structure (helps blur direction tests).
    img[:, ::64, :] = 255
    img[::64, :, :] = 255
    return TileMosaic(image=img, zoom=15, tx_min=0, ty_min=0, gsd_m=4.0)


def _center_latlon(mosaic: TileMosaic) -> tuple[float, float]:
    return mosaic.pixel_to_latlon(mosaic.width / 2.0, mosaic.height / 2.0)


class _FakeState:
    """Minimal UAVState-like object for make_synthesis_for_state tests."""

    def __init__(self, vel_east_ms: float, vel_north_ms: float) -> None:
        self.vel_east_ms = vel_east_ms
        self.vel_north_ms = vel_north_ms


# --------------------------------------------------------------------------
# synthesize_from_pil — basic contract


def test_passthrough_preserves_size_and_mode() -> None:
    img = Image.fromarray(
        np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8),
        mode="RGB",
    )
    out = synthesize_from_pil(img)  # no noise, no effects
    assert isinstance(out, Image.Image)
    assert out.size == img.size
    assert out.mode == "RGB"
    assert np.array_equal(np.asarray(out), np.asarray(img))


def test_noise_then_effects_returns_valid_pil() -> None:
    img = Image.fromarray(
        np.full((48, 48, 3), 120, dtype=np.uint8), mode="RGB"
    )
    out = synthesize_from_pil(
        img,
        noise_models=[GaussianNoiseModel(sigma=8.0)],
        effects=[VignettingEffect(strength=0.6)],
        seed=42,
    )
    assert isinstance(out, Image.Image)
    assert out.size == img.size
    assert out.mode == "RGB"
    arr = np.asarray(out)
    assert arr.dtype == np.uint8
    assert arr.min() >= 0 and arr.max() <= 255


def test_synthesis_is_deterministic_with_seed() -> None:
    img = Image.fromarray(
        np.full((40, 40, 3), 130, dtype=np.uint8), mode="RGB"
    )
    models = [GaussianNoiseModel(sigma=10.0)]
    a = synthesize_from_pil(img, noise_models=models, seed=7)
    b = synthesize_from_pil(img, noise_models=models, seed=7)
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_synthesis_different_seed_differs() -> None:
    img = Image.fromarray(
        np.full((40, 40, 3), 130, dtype=np.uint8), mode="RGB"
    )
    models = [GaussianNoiseModel(sigma=10.0)]
    a = np.asarray(synthesize_from_pil(img, noise_models=models, seed=1))
    b = np.asarray(synthesize_from_pil(img, noise_models=models, seed=2))
    assert not np.array_equal(a, b)


def test_multiple_noise_models_are_decorrelated() -> None:
    # Two Gaussian models with the same base seed must use different draws
    # (per-model seed offset), so the result differs from a single model.
    img = Image.fromarray(
        np.full((64, 64, 3), 128, dtype=np.uint8), mode="RGB"
    )
    one = np.asarray(
        synthesize_from_pil(img, noise_models=[GaussianNoiseModel(5.0)], seed=3)
    )
    two = np.asarray(
        synthesize_from_pil(
            img,
            noise_models=[GaussianNoiseModel(5.0), GaussianNoiseModel(5.0)],
            seed=3,
        )
    )
    assert not np.array_equal(one, two)


def test_synthesis_passes_none_through() -> None:
    cs = CameraSynthesis(noise_models=[GaussianNoiseModel(5.0)])
    assert cs.apply(None) is None


# --------------------------------------------------------------------------
# CameraSynthesis wrapping a real CameraModel


def test_render_wraps_camera_model_and_preserves_geometry() -> None:
    mosaic = _synthetic_mosaic()
    lat, lon = _center_latlon(mosaic)
    cam = CameraModel(fov_deg=60.0, output_size=128, apply_attitude_warp=False)

    # Geometry-only reference render.
    ref = cam.render(mosaic, lat, lon, alt_m=500.0, heading_deg=0.0)
    assert ref is not None
    assert ref.size == (128, 128)

    cs = CameraSynthesis(
        noise_models=[GaussianNoiseModel(sigma=6.0)],
        effects=[MotionBlurEffect(vel_east_ms=15.0, vel_north_ms=0.0,
                                  dt=0.4, gsd_m=mosaic.gsd_m)],
        seed=11,
    )
    out = cs.render(cam, mosaic, lat, lon, alt_m=500.0, heading_deg=0.0)
    assert isinstance(out, Image.Image)
    # Footprint / size unchanged by noise + effects.
    assert out.size == ref.size
    assert out.mode == "RGB"
    # Output is altered relative to the clean render (noise/blur applied).
    assert not np.array_equal(np.asarray(out), np.asarray(ref))


def test_render_propagates_none_outside_mosaic() -> None:
    mosaic = _synthetic_mosaic()
    cam = CameraModel(fov_deg=60.0, output_size=64)
    cs = CameraSynthesis(noise_models=[GaussianNoiseModel(5.0)])
    # NaN lat -> CameraModel.render returns None -> synthesis returns None.
    out = cs.render(cam, mosaic, float("nan"), 0.0, alt_m=500.0, heading_deg=0.0)
    assert out is None


def test_noise_does_not_change_footprint_size_across_altitudes() -> None:
    mosaic = _synthetic_mosaic()
    lat, lon = _center_latlon(mosaic)
    cam = CameraModel(fov_deg=60.0, output_size=96, apply_attitude_warp=False)
    cs = CameraSynthesis(noise_models=[GaussianNoiseModel(sigma=10.0)], seed=1)
    for alt in (300.0, 600.0, 900.0):
        ref = cam.render(mosaic, lat, lon, alt_m=alt, heading_deg=30.0)
        out = cs.render(cam, mosaic, lat, lon, alt_m=alt, heading_deg=30.0)
        assert ref is not None and out is not None
        assert out.size == ref.size == (96, 96)


# --------------------------------------------------------------------------
# make_synthesis_for_state


def test_make_synthesis_adds_blur_and_noise_from_state() -> None:
    state = _FakeState(vel_east_ms=25.0, vel_north_ms=0.0)
    cs = make_synthesis_for_state(
        state, gsd_m=2.0, dt=0.5, gaussian_sigma=5.0, motion_blur=True, seed=0
    )
    assert len(cs.noise_models) == 1
    assert isinstance(cs.noise_models[0], GaussianNoiseModel)
    assert len(cs.effects) == 1
    blur = cs.effects[0]
    assert isinstance(blur, MotionBlurEffect)
    assert blur.vel_east_ms == 25.0
    assert blur.gsd_m == 2.0


def test_make_synthesis_no_blur_when_dt_none() -> None:
    state = _FakeState(vel_east_ms=25.0, vel_north_ms=0.0)
    cs = make_synthesis_for_state(state, dt=None, gaussian_sigma=5.0)
    assert cs.effects == []
    assert len(cs.noise_models) == 1


def test_make_synthesis_no_noise_when_sigma_none() -> None:
    state = _FakeState(vel_east_ms=10.0, vel_north_ms=5.0)
    cs = make_synthesis_for_state(state, dt=0.5, gaussian_sigma=None, gsd_m=1.0)
    assert cs.noise_models == []
    assert len(cs.effects) == 1


def test_make_synthesis_minimal_runs_on_render() -> None:
    mosaic = _synthetic_mosaic()
    lat, lon = _center_latlon(mosaic)
    cam = CameraModel(fov_deg=60.0, output_size=80, apply_attitude_warp=False)
    state = _FakeState(vel_east_ms=20.0, vel_north_ms=10.0)
    cs = make_synthesis_for_state(
        state, gsd_m=mosaic.gsd_m, dt=0.4, gaussian_sigma=5.0, seed=9
    )
    out = cs.render(cam, mosaic, lat, lon, alt_m=500.0, heading_deg=45.0)
    assert isinstance(out, Image.Image)
    assert out.size == (80, 80)


# --------------------------------------------------------------------------
# Opt-in Poisson path through the helper


def test_poisson_noise_path_through_helper() -> None:
    img = Image.fromarray(np.full((48, 48, 3), 100, dtype=np.uint8), mode="RGB")
    out = synthesize_from_pil(
        img, noise_models=[PoissonNoiseModel(scale=1.0)], seed=4
    )
    assert isinstance(out, Image.Image)
    assert out.size == (48, 48)
