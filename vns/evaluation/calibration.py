"""Calibration metrics: predicted position uncertainty vs actual error.

For a well-calibrated 2-D isotropic Gaussian fix, the radial error ``r`` and the
predicted sigma satisfy ``E[(r/sigma)^2] = 2`` (each axis contributes
``E[(x/sigma)^2] = 1``). We also report empirical coverage at the nominal Rayleigh
radial bounds, and the Spearman rank correlation between predicted sigma and actual
error (does a bigger predicted sigma actually mean a bigger error?).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

# Rayleigh (2-D radial) quantile r/sigma at coverage p is sqrt(-2 ln(1-p)).
_RAYLEIGH = {
    "coverage_50": math.sqrt(-2.0 * math.log(1.0 - 0.50)),  # ~1.177
    "coverage_90": math.sqrt(-2.0 * math.log(1.0 - 0.90)),  # ~2.146
    "coverage_95": math.sqrt(-2.0 * math.log(1.0 - 0.95)),  # ~2.448
}


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None

    def ranks(values: Sequence[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: values[i])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg_rank = (i + j) / 2.0 + 1.0  # average rank for ties (1-based)
            for k in range(i, j + 1):
                out[order[k]] = avg_rank
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(sum((ry[i] - my) ** 2 for i in range(n)))
    if dx == 0.0 or dy == 0.0:
        return None
    return num / (dx * dy)


def calibration_metrics(pairs: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Compute calibration metrics from ``[(sigma_pred_m, error_m), ...]``.

    Returns mean_z2 (target ~2.0, band [1.5, 2.5]), Spearman(sigma, error)
    (target > ~0.3), and empirical coverage at the 50/90/95% Rayleigh bounds
    (targets 0.50/0.90/0.95). ``n == 0`` yields None metrics.
    """
    pts = [(float(s), float(e)) for s, e in pairs if s and float(s) > 0 and e is not None]
    n = len(pts)
    if n == 0:
        return {
            "n": 0, "mean_z2": None, "spearman": None,
            "coverage_50": None, "coverage_90": None, "coverage_95": None,
            "mean_sigma_m": None, "mean_error_m": None,
        }
    sigmas = [s for s, _ in pts]
    errs = [e for _, e in pts]
    out: dict[str, Any] = {
        "n": n,
        "mean_z2": sum((e / s) ** 2 for s, e in pts) / n,
        "spearman": _spearman(sigmas, errs),
        "mean_sigma_m": sum(sigmas) / n,
        "mean_error_m": sum(errs) / n,
    }
    for key, q in _RAYLEIGH.items():
        out[key] = sum(1 for s, e in pts if e <= q * s) / n
    return out
