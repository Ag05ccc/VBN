"""Unit tests for M6 sensor noise models (Gaussian + Poisson)."""

from __future__ import annotations

import numpy as np
import pytest

from vns.simulation.sensor_models import GaussianNoiseModel, PoissonNoiseModel

pytestmark = pytest.mark.unit


def _mid_gray(h: int = 32, w: int = 32, value: int = 128) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


# --------------------------------------------------------------------------
# Gaussian noise


def test_gaussian_preserves_shape_dtype_range() -> None:
    img = _mid_gray()
    out = GaussianNoiseModel(sigma=10.0).apply(img, seed=0)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert out.min() >= 0 and out.max() <= 255


def test_gaussian_is_unbiased() -> None:
    # Over a large mid-gray image (far from clipping bounds) the mean shift
    # introduced by zero-mean noise should be ~0.
    img = _mid_gray(h=256, w=256, value=128)
    out = GaussianNoiseModel(sigma=8.0).apply(img, seed=123)
    mean_shift = out.astype(np.float64).mean() - 128.0
    assert abs(mean_shift) < 0.2


def test_gaussian_has_correct_variance() -> None:
    sigma = 12.0
    img = _mid_gray(h=256, w=256, value=128)  # far from 0/255 -> minimal clip
    out = GaussianNoiseModel(sigma=sigma).apply(img, seed=7)
    measured = out.astype(np.float64).std()
    # Within ~5% of the requested sigma (quantisation to uint8 nudges it).
    assert measured == pytest.approx(sigma, rel=0.05)


def test_gaussian_clips_at_bounds() -> None:
    # White image + large positive-only excursions must clip at 255.
    white = np.full((64, 64, 3), 255, dtype=np.uint8)
    out = GaussianNoiseModel(sigma=50.0).apply(white, seed=1)
    assert out.max() == 255
    assert out.min() >= 0
    # Black image clips at 0.
    black = np.zeros((64, 64, 3), dtype=np.uint8)
    out2 = GaussianNoiseModel(sigma=50.0).apply(black, seed=1)
    assert out2.min() == 0


def test_gaussian_is_seed_reproducible() -> None:
    img = _mid_gray()
    a = GaussianNoiseModel(sigma=15.0).apply(img, seed=42)
    b = GaussianNoiseModel(sigma=15.0).apply(img, seed=42)
    assert np.array_equal(a, b)


def test_gaussian_different_seeds_differ() -> None:
    img = _mid_gray()
    a = GaussianNoiseModel(sigma=15.0).apply(img, seed=1)
    b = GaussianNoiseModel(sigma=15.0).apply(img, seed=2)
    assert not np.array_equal(a, b)


def test_gaussian_zero_sigma_is_identity() -> None:
    img = _mid_gray()
    out = GaussianNoiseModel(sigma=0.0).apply(img, seed=0)
    assert np.array_equal(out, img)


def test_gaussian_does_not_mutate_input() -> None:
    img = _mid_gray()
    original = img.copy()
    GaussianNoiseModel(sigma=20.0).apply(img, seed=3)
    assert np.array_equal(img, original)


def test_gaussian_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        GaussianNoiseModel().apply(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        GaussianNoiseModel().apply(np.zeros((10, 10, 4), dtype=np.uint8))


def test_gaussian_rejects_bad_dtype() -> None:
    with pytest.raises(ValueError):
        GaussianNoiseModel().apply(np.zeros((10, 10, 3), dtype=np.float32))


def test_gaussian_negative_sigma_rejected() -> None:
    with pytest.raises(ValueError):
        GaussianNoiseModel(sigma=-1.0)


# --------------------------------------------------------------------------
# Poisson noise


def test_poisson_preserves_shape_dtype_range() -> None:
    img = _mid_gray()
    out = PoissonNoiseModel(scale=1.0).apply(img, seed=0)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert out.min() >= 0 and out.max() <= 255


def test_poisson_variance_matches_mean_at_unit_scale() -> None:
    # With scale=1, Poisson variance == mean intensity. Use a mid value far
    # from the clip bounds and a large image for statistics.
    value = 100
    img = _mid_gray(h=400, w=400, value=value)
    out = PoissonNoiseModel(scale=1.0).apply(img, seed=11)
    var = out.astype(np.float64).var()
    assert var == pytest.approx(float(value), rel=0.08)
    mean = out.astype(np.float64).mean()
    assert mean == pytest.approx(float(value), rel=0.02)


def test_poisson_higher_scale_reduces_relative_noise() -> None:
    value = 100
    img = _mid_gray(h=400, w=400, value=value)
    low = PoissonNoiseModel(scale=1.0).apply(img, seed=5).astype(np.float64).var()
    high = PoissonNoiseModel(scale=8.0).apply(img, seed=5).astype(np.float64).var()
    # variance ~ mean/scale -> higher scale gives lower variance.
    assert high < low
    assert high == pytest.approx(value / 8.0, rel=0.15)


def test_poisson_is_seed_reproducible() -> None:
    img = _mid_gray()
    a = PoissonNoiseModel(scale=2.0).apply(img, seed=99)
    b = PoissonNoiseModel(scale=2.0).apply(img, seed=99)
    assert np.array_equal(a, b)


def test_poisson_clips_at_255() -> None:
    bright = np.full((64, 64, 3), 250, dtype=np.uint8)
    out = PoissonNoiseModel(scale=1.0).apply(bright, seed=2)
    assert out.max() <= 255 and out.min() >= 0


def test_poisson_does_not_mutate_input() -> None:
    img = _mid_gray()
    original = img.copy()
    PoissonNoiseModel(scale=1.0).apply(img, seed=3)
    assert np.array_equal(img, original)


def test_poisson_invalid_scale_rejected() -> None:
    with pytest.raises(ValueError):
        PoissonNoiseModel(scale=0.0)
    with pytest.raises(ValueError):
        PoissonNoiseModel(scale=-1.0)
