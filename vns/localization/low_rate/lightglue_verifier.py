"""LightGlue-based geometric verification for low-rate retrieval candidates."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from vns.localization.fusion.measurements import (
    AbsolutePositionCandidate,
    FusedNavigationState,
)
from vns.localization.low_rate.base import CandidateVerificationResult


class LightGlueVerifier:
    """Verify top-K map candidates by matching the camera frame to local map crops."""

    name = "lightglue"

    def __init__(
        self,
        lightglue_matcher: Any,
        *,
        search_radius_m: float = 300.0,
        max_candidates: int = 5,
        min_inliers: int = 10,
        min_score: float = 0.02,
        alt_m: float = 150.0,
        fov_deg: float = 60.0,
    ) -> None:
        self.lightglue_matcher = lightglue_matcher
        self.search_radius_m = search_radius_m
        self.max_candidates = max_candidates
        self.min_inliers = min_inliers
        self.min_score = min_score
        self.alt_m = alt_m
        self.fov_deg = fov_deg

    def verify(
        self,
        frame: Any,
        candidates: tuple[AbsolutePositionCandidate, ...],
        *,
        timestamp_s: float,
        prior_state: FusedNavigationState | None = None,
    ) -> CandidateVerificationResult:
        if not candidates:
            return CandidateVerificationResult(
                candidates=(),
                status="held_no_candidates",
                debug={"checked": 0, "accepted": 0},
            )

        frame_arr = _as_numpy_frame(frame)
        verified: list[AbsolutePositionCandidate] = []
        rejected: list[dict[str, Any]] = []
        # One entry per checked candidate (accepted AND rejected), in check order,
        # so the GUI can show a comparative accept/reject table for the frame.
        checks: list[dict[str, Any]] = []
        heading_deg = prior_state.heading_deg if prior_state and prior_state.heading_deg is not None else 0.0
        prior_alt = prior_state.alt_m if (prior_state and prior_state.alt_m is not None) else None

        for candidate in candidates[: max(1, self.max_candidates)]:
            rank = int((candidate.debug or {}).get("rank", -1))
            if candidate.alt_m is not None:
                alt_m = candidate.alt_m
            elif prior_alt is not None:
                alt_m = prior_alt
            else:
                alt_m = self.alt_m
            match = self.lightglue_matcher.match(
                frame_arr,
                ref_lat=candidate.lat,
                ref_lon=candidate.lon,
                alt_m=alt_m,
                fov_deg=self.fov_deg,
                heading_deg=heading_deg,
                search_radius_m=self.search_radius_m,
            )
            if match is None:
                rejected.append({
                    "source_id": candidate.source_id,
                    "reason": "no_match",
                })
                checks.append({
                    "source_id": candidate.source_id, "rank": rank,
                    "n_inliers": 0, "score": 0.0, "accepted": False, "reason": "no_match",
                })
                continue

            n_inliers = int(match.get("n_inliers", 0))
            score = float(match.get("score", 0.0))
            if n_inliers < self.min_inliers or score < self.min_score:
                rejected.append({
                    "source_id": candidate.source_id,
                    "reason": "weak_geometry",
                    "n_inliers": n_inliers,
                    "score": score,
                })
                checks.append({
                    "source_id": candidate.source_id, "rank": rank,
                    "n_inliers": n_inliers, "score": score,
                    "accepted": False, "reason": "weak_geometry",
                })
                continue

            verified.append(_verified_candidate(candidate, match, score, n_inliers))
            checks.append({
                "source_id": candidate.source_id, "rank": rank,
                "n_inliers": n_inliers, "score": score,
                "accepted": True, "reason": "accepted",
            })

        verified.sort(key=lambda item: item.confidence, reverse=True)
        status = "accepted" if verified else "held_verifier"
        return CandidateVerificationResult(
            candidates=tuple(verified),
            status=status,
            debug={
                "checked": min(len(candidates), max(1, self.max_candidates)),
                "accepted": len(verified),
                "rejected": rejected,
                "checks": checks,
                "timestamp_s": timestamp_s,
            },
        )


def _verified_candidate(
    candidate: AbsolutePositionCandidate,
    match: dict,
    score: float,
    n_inliers: int,
) -> AbsolutePositionCandidate:
    from vns.localization.low_rate.uncertainty import predict_position_uncertainty

    retrieval_confidence = float(candidate.confidence)
    geometric_confidence = min(1.0, max(0.0, score))
    confidence = retrieval_confidence * (0.5 + 0.5 * geometric_confidence)
    sigma_m, covariance = predict_position_uncertainty(match)
    debug = dict(candidate.debug)
    debug.update({
        "uncertainty_m": sigma_m,
        "covariance": covariance,
        "verified_by": "lightglue",
        "retrieval_lat": candidate.lat,
        "retrieval_lon": candidate.lon,
        "verified_lat": float(match["lat_center"]),
        "verified_lon": float(match["lon_center"]),
        "n_matches": int(match.get("n_matches", 0)),
        "n_inliers": n_inliers,
        "score": score,
        "search_radius_m": float(match.get("search_radius_m", 0.0)),
        "mosaic_crop_origin": match.get("mosaic_crop_origin"),
        "mosaic_crop_size": match.get("mosaic_crop_size"),
        # In-memory only: the full geometric match dict (incl. refined lat/lon,
        # keypoints, crop bounds) so runtime callers can reuse the rich result
        # without re-running the matcher. Not meant for JSON serialization.
        "lightglue_match": match,
    })
    return replace(
        candidate,
        lat=float(match["lat_center"]),
        lon=float(match["lon_center"]),
        confidence=confidence,
        uncertainty_m=sigma_m,
        debug=debug,
    )


def _as_numpy_frame(frame: Any) -> np.ndarray:
    if isinstance(frame, np.ndarray):
        return frame
    return np.array(frame)
