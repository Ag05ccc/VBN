"""Fusion/state-estimation interfaces and baseline implementations."""

from vns.localization.fusion.measurements import (
    AbsolutePositionCandidate,
    FusedNavigationState,
    HighRateMeasurement,
    LocalizerDebugInfo,
    LowRateMeasurement,
)
from vns.localization.fusion.simple_fusion import SimpleFusionEstimator
from vns.localization.fusion.state_estimator import FusionEstimatorProtocol

__all__ = [
    "AbsolutePositionCandidate",
    "FusedNavigationState",
    "FusionEstimatorProtocol",
    "HighRateMeasurement",
    "LocalizerDebugInfo",
    "LowRateMeasurement",
    "SimpleFusionEstimator",
]
