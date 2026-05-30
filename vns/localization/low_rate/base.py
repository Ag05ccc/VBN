"""Interfaces for low-frequency map/reference relocalizers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from vns.localization.fusion.measurements import (
    AbsolutePositionCandidate,
    FusedNavigationState,
    LowRateMeasurement,
)


class LowRateRelocalizerProtocol(Protocol):
    """Backend contract for absolute visual relocalization candidates."""

    name: str

    def reset(self) -> None:
        """Reset relocalizer caches or per-run state."""
        ...

    def localize(
        self,
        frame: Any,
        *,
        timestamp_s: float,
        prior_state: FusedNavigationState | None = None,
    ) -> LowRateMeasurement:
        """Return absolute position candidates for one frame."""
        ...


@dataclass(frozen=True)
class CandidateVerificationResult:
    """Result of validating low-rate retrieval candidates."""

    candidates: tuple[AbsolutePositionCandidate, ...]
    status: str = "accepted"
    debug: dict[str, Any] | None = None


class CandidateVerifierProtocol(Protocol):
    """Optional second-stage validator for retrieved map candidates."""

    name: str

    def verify(
        self,
        frame: Any,
        candidates: tuple[AbsolutePositionCandidate, ...],
        *,
        timestamp_s: float,
        prior_state: FusedNavigationState | None = None,
    ) -> CandidateVerificationResult:
        """Validate or rerank absolute candidates."""
        ...


class PassThroughVerifier:
    """Verifier used before geometric validation is enabled."""

    name = "passthrough"

    def verify(
        self,
        frame: Any,
        candidates: tuple[AbsolutePositionCandidate, ...],
        *,
        timestamp_s: float,
        prior_state: FusedNavigationState | None = None,
    ) -> CandidateVerificationResult:
        status = "accepted" if candidates else "held_no_candidates"
        return CandidateVerificationResult(candidates=candidates, status=status)
