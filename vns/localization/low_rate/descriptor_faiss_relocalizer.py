"""Low-rate relocalizer adapter for descriptor + FAISS retrieval."""

from __future__ import annotations

import time
from typing import Any

from vns.localization.fusion.measurements import (
    AbsolutePositionCandidate,
    FusedNavigationState,
    LocalizerDebugInfo,
    LowRateMeasurement,
)
from vns.localization.low_rate.base import CandidateVerifierProtocol, PassThroughVerifier


class DescriptorFaissRelocalizer:
    """Convert descriptor retrieval results into low-rate localization measurements."""

    name = "descriptor_faiss"

    def __init__(
        self,
        descriptor_extractor: Any,
        index: Any,
        *,
        verifier: CandidateVerifierProtocol | None = None,
        top_k: int = 10,
        name: str | None = None,
    ) -> None:
        self.descriptor_extractor = descriptor_extractor
        self.index = index
        self.verifier = verifier or PassThroughVerifier()
        self.top_k = top_k
        if name is not None:
            self.name = name

    def reset(self) -> None:
        """No persistent state yet."""

    def localize(
        self,
        frame: Any,
        *,
        timestamp_s: float,
        prior_state: FusedNavigationState | None = None,
    ) -> LowRateMeasurement:
        started = time.perf_counter()
        descriptor = self.descriptor_extractor.extract_one(frame)
        matches = self.index.query(descriptor, top_k=self.top_k)
        candidates = tuple(_candidate_from_match(match) for match in matches)
        verification = self.verifier.verify(
            frame,
            candidates,
            timestamp_s=timestamp_s,
            prior_state=prior_state,
        )
        latency_ms = 1000.0 * (time.perf_counter() - started)
        best = verification.candidates[0] if verification.candidates else None
        confidence = best.confidence if best is not None else 0.0
        uncertainty_m = best.uncertainty_m if best is not None else None
        covariance = None
        if best is not None and isinstance(best.debug, dict):
            covariance = best.debug.get("covariance")
        return LowRateMeasurement(
            timestamp_s=timestamp_s,
            candidates=verification.candidates,
            confidence=confidence,
            uncertainty_m=uncertainty_m,
            covariance=covariance,
            status=verification.status,
            debug=LocalizerDebugInfo(
                backend=self.name,
                latency_ms=latency_ms,
                details={
                    "retrieval_count": len(matches),
                    "verifier": self.verifier.name,
                    "verification_debug": verification.debug or {},
                    # Raw FAISS match dicts kept for the pipeline adapter to rebuild
                    # the GUI candidate markers (raw top-K). In-memory only — the
                    # adapter consumes these and never serializes them as-is.
                    "retrieval_matches": list(matches),
                },
            ),
        )


def _candidate_from_match(match: dict) -> AbsolutePositionCandidate:
    distance = float(match.get("distance", 0.0))
    confidence = 1.0 / (1.0 + max(0.0, distance))
    return AbsolutePositionCandidate(
        lat=float(match["lat_center"]),
        lon=float(match["lon_center"]),
        confidence=confidence,
        uncertainty_m=None,
        source_id=match.get("tile_id"),
        debug={
            "rank": int(match.get("rank", 0)),
            "distance": distance,
        },
    )
