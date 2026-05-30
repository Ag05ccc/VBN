"""Unit tests for per-fix uncertainty and its calibration metrics."""

from __future__ import annotations

import pytest

from vns.evaluation.calibration import calibration_metrics
from vns.localization.low_rate.uncertainty import predict_position_uncertainty

pytestmark = pytest.mark.unit


def test_uncertainty_monotonic_in_inliers():
    base = {"n_inliers": 10, "mosaic_gsd_m": 3.69, "gsd_scale": 1.0, "search_radius_m": 500.0}
    sigma_low, _ = predict_position_uncertainty(base)
    sigma_high, _ = predict_position_uncertainty(dict(base, n_inliers=200))
    assert sigma_high < sigma_low  # more inliers -> tighter
    assert sigma_low > 0 and sigma_high > 0


def test_uncertainty_clamped_floor_and_isotropic_covariance():
    sigma, cov = predict_position_uncertainty(
        {"n_inliers": 100000, "mosaic_gsd_m": 3.69, "gsd_scale": 1.0}, ceiling_m=200.0
    )
    assert sigma >= 1.0  # floor
    assert cov == ((sigma * sigma, 0.0), (0.0, sigma * sigma))


def test_uncertainty_no_gsd_falls_back_to_ceiling():
    sigma, _ = predict_position_uncertainty({"n_inliers": 50}, ceiling_m=200.0)
    assert sigma == 200.0


def test_calibration_metrics_math():
    c = calibration_metrics([(2.0, 2.0), (2.0, 3.0), (2.0, 1.0)])
    assert c["n"] == 3
    # mean((e/s)^2) = (1 + 2.25 + 0.25)/3
    assert c["mean_z2"] == pytest.approx((1.0 + 2.25 + 0.25) / 3.0)
    assert 0.0 <= c["coverage_90"] <= 1.0
    assert c["spearman"] is None  # sigma constant -> rank correlation undefined


def test_calibration_spearman_positive_when_sigma_tracks_error():
    c = calibration_metrics([(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)])
    assert c["spearman"] == pytest.approx(1.0)  # perfectly rank-correlated


def test_calibration_empty():
    c = calibration_metrics([])
    assert c["n"] == 0 and c["mean_z2"] is None
