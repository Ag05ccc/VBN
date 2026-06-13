"""Simple baseline fusion estimator for early architecture tests."""

from __future__ import annotations

import math
from dataclasses import replace

from vns.core.geo import EARTH_RADIUS_M, haversine_m
from vns.localization.fusion.measurements import (
    FusedNavigationState,
    HighRateMeasurement,
    LowRateMeasurement,
)


class SimpleFusionEstimator:
    """
    Minimal fusion baseline.

    It exists to exercise the architecture contract, not to be the final
    navigation filter.
    """

    name = "simple_fusion"

    def __init__(
        self,
        initial_state: FusedNavigationState | None = None,
        *,
        reacquire_after: int | None = None,
    ) -> None:
        self._state = initial_state or FusedNavigationState(timestamp_s=0.0)
        # Innovation-gate reacquisition: after N CONSECUTIVE rejected fixes,
        # accept the next one unconditionally. Without this the gate deadlocks
        # once the coasted estimate drifts >k*sigma from truth -- every good
        # fix then looks like an outlier forever (F1c: P09 motion-only went
        # 682m -> 1792m exactly this way). None = off (pre-F1c behavior).
        self.reacquire_after = reacquire_after
        self._consecutive_rejects = 0

    @property
    def state(self) -> FusedNavigationState:
        return self._state

    def reset(self, state: FusedNavigationState | None = None) -> None:
        self._state = state or FusedNavigationState(timestamp_s=0.0)
        self._consecutive_rejects = 0

    def predict(self, measurement: HighRateMeasurement) -> FusedNavigationState:
        if not measurement.accepted or not self._state.has_position:
            self._state = replace(
                self._state,
                timestamp_s=measurement.timestamp_s,
                status="held_high_rate",
            )
            return self._state

        lat, lon = _offset_latlon(
            self._state.lat,
            self._state.lon,
            north_m=measurement.delta_north_m,
            east_m=measurement.delta_east_m,
        )
        heading = self._state.heading_deg
        if heading is not None:
            heading = (heading + measurement.delta_heading_deg) % 360.0

        self._state = replace(
            self._state,
            timestamp_s=measurement.timestamp_s,
            lat=lat,
            lon=lon,
            velocity_north_ms=measurement.velocity_north_ms,
            velocity_east_ms=measurement.velocity_east_ms,
            velocity_down_ms=measurement.velocity_down_ms,
            heading_deg=heading,
            status="predicted",
            source="high_rate",
        )
        return self._state

    def correct(
        self, measurement: LowRateMeasurement, *, gate_k: float | None = None
    ) -> FusedNavigationState:
        candidate = measurement.best
        if not measurement.accepted or candidate is None:
            self._state = replace(
                self._state,
                timestamp_s=measurement.timestamp_s,
                status="held_low_rate",
            )
            return self._state

        uncertainty = measurement.uncertainty_m
        if uncertainty is None:
            uncertainty = candidate.uncertainty_m

        # Innovation gate: reject a fix that disagrees with the predicted prior by
        # more than gate_k * sigma — an outlier the filter should not snap to.
        # gate_k=None disables it (back-compat: hard-snap as before).
        if (
            gate_k is not None
            and self._state.has_position
            and uncertainty
            and uncertainty > 0
        ):
            innovation_m = haversine_m(self._state.lat, self._state.lon, candidate.lat, candidate.lon)
            reacquiring = (
                self.reacquire_after is not None
                and self._consecutive_rejects >= self.reacquire_after
            )
            if innovation_m > gate_k * uncertainty and not reacquiring:
                self._consecutive_rejects += 1
                self._state = replace(
                    self._state,
                    timestamp_s=measurement.timestamp_s,
                    status="rejected_outlier",
                )
                return self._state

        self._consecutive_rejects = 0

        self._state = replace(
            self._state,
            timestamp_s=measurement.timestamp_s,
            lat=candidate.lat,
            lon=candidate.lon,
            alt_m=candidate.alt_m if candidate.alt_m is not None else self._state.alt_m,
            uncertainty_m=uncertainty,
            covariance=measurement.covariance,
            status="corrected",
            source="low_rate",
        )
        return self._state


def _offset_latlon(
    lat: float | None,
    lon: float | None,
    *,
    north_m: float,
    east_m: float,
) -> tuple[float | None, float | None]:
    if lat is None or lon is None:
        return lat, lon
    dlat = north_m / EARTH_RADIUS_M
    dlon = east_m / (EARTH_RADIUS_M * max(1e-9, math.cos(math.radians(lat))))
    return lat + math.degrees(dlat), lon + math.degrees(dlon)
