"""Shared measurement contracts for the experimental localization stack."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


Covariance = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class LocalizerDebugInfo:
    """Small serializable debug payload emitted by a localization backend."""

    backend: str
    latency_ms: float = 0.0
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HighRateMeasurement:
    """Relative motion measurement from a high-frequency tracker."""

    timestamp_s: float
    delta_north_m: float = 0.0
    delta_east_m: float = 0.0
    delta_down_m: float = 0.0
    delta_heading_deg: float = 0.0
    velocity_north_ms: float | None = None
    velocity_east_ms: float | None = None
    velocity_down_ms: float | None = None
    confidence: float = 0.0
    covariance: Covariance | None = None
    status: str = "unavailable"
    debug: LocalizerDebugInfo | None = None

    @property
    def accepted(self) -> bool:
        return self.status == "accepted" and self.confidence > 0.0


@dataclass(frozen=True)
class AbsolutePositionCandidate:
    """One absolute position hypothesis from a low-frequency relocalizer."""

    lat: float
    lon: float
    alt_m: float | None = None
    confidence: float = 0.0
    uncertainty_m: float | None = None
    source_id: str | int | None = None
    debug: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LowRateMeasurement:
    """Absolute position measurement from a low-frequency relocalizer."""

    timestamp_s: float
    candidates: tuple[AbsolutePositionCandidate, ...] = ()
    confidence: float = 0.0
    uncertainty_m: float | None = None
    covariance: Covariance | None = None
    status: str = "unavailable"
    debug: LocalizerDebugInfo | None = None

    @property
    def best(self) -> AbsolutePositionCandidate | None:
        if not self.candidates:
            return None
        return max(self.candidates, key=lambda candidate: candidate.confidence)

    @property
    def accepted(self) -> bool:
        return self.status == "accepted" and self.best is not None


@dataclass(frozen=True)
class FusedNavigationState:
    """Final navigation state owned by the fusion layer."""

    timestamp_s: float
    lat: float | None = None
    lon: float | None = None
    alt_m: float | None = None
    velocity_north_ms: float | None = None
    velocity_east_ms: float | None = None
    velocity_down_ms: float | None = None
    heading_deg: float | None = None
    uncertainty_m: float | None = None
    covariance: Covariance | None = None
    status: str = "uninitialized"
    source: str = "fusion"
    debug: Mapping[str, Any] = field(default_factory=dict)

    @property
    def has_position(self) -> bool:
        return self.lat is not None and self.lon is not None
