"""Metrics helpers for localization runs and benchmarks."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from vns.core.types import MetricsSummary


def summarize_errors(
    errors_m: Iterable[float],
    *,
    total_frames: int,
    skipped_frames: int = 0,
    held_frames: int = 0,
    elapsed_s: float | None = None,
) -> MetricsSummary:
    """Summarize localization error values using common VNS metrics."""
    errors = np.asarray(list(errors_m), dtype=np.float64)
    valid_frames = int(errors.size)
    fps = None
    if elapsed_s is not None and elapsed_s > 0:
        fps = valid_frames / elapsed_s

    if valid_frames == 0:
        nan = math.nan
        return MetricsSummary(
            total_frames=total_frames,
            valid_frames=0,
            skipped_frames=skipped_frames,
            held_frames=held_frames,
            mean_error_m=nan,
            cep50_m=nan,
            cep90_m=nan,
            cep95_m=nan,
            max_error_m=nan,
            under_100m_pct=0.0,
            under_300m_pct=0.0,
            fps=fps,
        )

    return MetricsSummary(
        total_frames=total_frames,
        valid_frames=valid_frames,
        skipped_frames=skipped_frames,
        held_frames=held_frames,
        mean_error_m=float(errors.mean()),
        cep50_m=float(np.percentile(errors, 50)),
        cep90_m=float(np.percentile(errors, 90)),
        cep95_m=float(np.percentile(errors, 95)),
        max_error_m=float(errors.max()),
        under_100m_pct=float((errors < 100).mean() * 100.0),
        under_300m_pct=float((errors < 300).mean() * 100.0),
        fps=fps,
    )
