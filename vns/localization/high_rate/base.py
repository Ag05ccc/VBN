"""Interfaces for high-frequency relative visual trackers."""

from __future__ import annotations

from typing import Any, Protocol

from vns.localization.fusion.measurements import FusedNavigationState, HighRateMeasurement


class HighRateTrackerProtocol(Protocol):
    """Backend contract for frame-to-frame relative motion trackers."""

    name: str

    def reset(self, state: FusedNavigationState | None = None) -> None:
        """Reset tracker state, optionally seeding it with a fused state."""
        ...

    def update(
        self,
        frame: Any,
        *,
        timestamp_s: float,
        prior_state: FusedNavigationState | None = None,
    ) -> HighRateMeasurement:
        """Return a relative-motion measurement for one frame."""
        ...
