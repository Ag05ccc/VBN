"""Per-fix position uncertainty from geometric match evidence.

A LightGlue/RANSAC homography built from ``N`` inliers localizes the camera to
roughly ``base_px / sqrt(N)`` pixels (keypoint-localization noise averaged over N
independent inliers). Converting that to metres through the mosaic GSD (and undoing
the crop-resample factor) gives an isotropic position sigma. More inliers -> smaller
sigma. The model is deliberately residual-free for now (inliers only); the constants
are starting values to be **calibrated later** against actual error via
``vns/evaluation/calibration.py``.
"""

from __future__ import annotations

import math
from typing import Any

Covariance = tuple[tuple[float, float], tuple[float, float]]

# Starting constants — tune against the calibration harness, do not hand-fit yet.
BASE_PX = 10.0     # keypoint-localization scale (pixels) before the 1/sqrt(N) falloff
FLOOR_M = 1.0      # never claim sub-metre certainty on synthetic data
DEFAULT_CEILING_M = 200.0


def predict_position_uncertainty(
    match: dict[str, Any],
    *,
    ceiling_m: float | None = None,
) -> tuple[float, Covariance]:
    """Return (sigma_m, 2x2 covariance) for one accepted LightGlue match.

    sigma_m = clamp( BASE_PX / sqrt(max(n_inliers,1)) * mosaic_gsd_m / gsd_scale,
                     FLOOR_M, ceiling_m ).
    Isotropic: covariance = ((s^2, 0), (0, s^2)) in metres^2.
    """
    ceiling = float(ceiling_m if ceiling_m is not None else match.get("search_radius_m", DEFAULT_CEILING_M))
    ceiling = ceiling if ceiling > FLOOR_M else DEFAULT_CEILING_M

    n_inliers = max(int(match.get("n_inliers", 0) or 0), 1)
    mosaic_gsd_m = float(match.get("mosaic_gsd_m", 0.0) or 0.0)
    gsd_scale = float(match.get("gsd_scale", 1.0) or 1.0)
    if gsd_scale <= 0.0:
        gsd_scale = 1.0

    if mosaic_gsd_m <= 0.0:
        sigma_m = ceiling  # no GSD info -> conservative
    else:
        sigma_px = BASE_PX / math.sqrt(n_inliers)
        sigma_m = sigma_px * mosaic_gsd_m / gsd_scale

    sigma_m = min(max(sigma_m, FLOOR_M), ceiling)
    var = sigma_m * sigma_m
    return sigma_m, ((var, 0.0), (0.0, var))
