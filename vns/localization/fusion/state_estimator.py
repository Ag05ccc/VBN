"""Interfaces for localization fusion/state estimators."""

from __future__ import annotations

from typing import Protocol

from vns.localization.fusion.measurements import (
    FusedNavigationState,
    HighRateMeasurement,
    LowRateMeasurement,
)


class FusionEstimatorProtocol(Protocol):
    """Backend contract for final-state estimators."""

    name: str

    @property
    def state(self) -> FusedNavigationState:
        """Return the current fused navigation state."""
        ...

    def reset(self, state: FusedNavigationState | None = None) -> None:
        """Reset estimator state."""
        ...

    def predict(self, measurement: HighRateMeasurement) -> FusedNavigationState:
        """Apply a high-frequency relative measurement."""
        ...

    def correct(self, measurement: LowRateMeasurement) -> FusedNavigationState:
        """Apply a low-frequency absolute correction."""
        ...
